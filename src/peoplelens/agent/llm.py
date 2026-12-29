"""One small LLM interface. Provider, model, limits and cache come from `.env`.

Every real provider goes through `CachedLLM`, which adds:
- a disk cache of responses (so re-running or resuming never pays twice for the same prompt),
- a rate limiter (requests per minute, input tokens per minute, requests per day),
- retries with back-off on rate-limit and server errors.

`namespace` is part of the cache key. The evaluation sets it to e.g. "test/agent/run2", so the
three runs are three real calls, while a resumed run reuses what it already paid for.
"""

import hashlib
import json
import os
import re
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol
from zoneinfo import ZoneInfo

# Paid-tier USD per million tokens (input, output incl. thinking). LLM_PRICE_IN/OUT override.
PRICES = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
PACIFIC = ZoneInfo("America/Los_Angeles")  # Gemini daily quotas reset at midnight Pacific


class QuotaExhausted(RuntimeError):
    """The daily request budget is used up (or rate limiting did not clear). Resume later."""


@dataclass
class Usage:
    calls: int = 0  # answers produced (fresh + cached)
    fresh_calls: int = 0  # requests actually sent to the provider
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0  # provider time of the original calls (also for cache hits)
    wall_seconds: float = 0.0  # time spent inside complete(), incl. waiting and cache reads
    waited_seconds: float = 0.0  # time slept by the rate limiter
    cost_usd: float | None = 0.0  # paid-tier equivalent cost of the original calls


class LLM(Protocol):
    name: str
    usage: Usage
    namespace: str

    def complete(self, system: str, user: str) -> str:
        """Return the model's text reply to one system + user message."""
        ...


def parse_json(text: str) -> dict:
    """Parse the first JSON object in a reply (models sometimes wrap it in prose/fences)."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError("no JSON object in reply")
    return json.loads(m.group())


JSON_RETRY_NOTE = (
    "\n\nYour previous reply was not valid JSON. Reply with one valid JSON object only."
)


def complete_json(llm: "LLM", system: str, user: str) -> dict:
    """Ask for a JSON reply; if it does not parse, ask once more with a short reminder.

    The retry prompt differs from the first, so the cache stores both replies and a
    resumed run replays the same pair. Raises if the second reply does not parse either.
    """
    try:
        return parse_json(llm.complete(system, user))
    except (ValueError, json.JSONDecodeError):
        return parse_json(llm.complete(system, user + JSON_RETRY_NOTE))


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token) for rate limiting and estimates."""
    return len(text) // 4 + 1


@dataclass
class ScriptedLLM:
    """Returns replies in order; used by tests so the graph runs without a network."""

    replies: list[str]
    name: str = "scripted"
    namespace: str = ""
    usage: Usage = field(default_factory=Usage)
    prompts: list[tuple[str, str]] = field(default_factory=list)

    def complete(self, system: str, user: str) -> str:
        self.prompts.append((system, user))
        self.usage.calls += 1
        self.usage.fresh_calls += 1
        return self.replies.pop(0) if self.replies else "{}"


class RateLimiter:
    """Client-side limits: requests/minute, input tokens/minute and requests/day (persisted)."""

    def __init__(
        self, rpm: int, rpd: int, tpm: int, state_file: Path, clock=time.time, sleep=time.sleep
    ) -> None:
        self.rpm, self.rpd, self.tpm = rpm, rpd, tpm
        self.state_file = state_file
        self.clock, self.sleep = clock, sleep
        self.recent: deque[tuple[float, int]] = deque()  # (time, input tokens) in last 60 s

    def _today(self) -> str:
        return datetime.fromtimestamp(self.clock(), PACIFIC).date().isoformat()

    def used_today(self) -> int:
        if not self.state_file.exists():
            return 0
        state = json.loads(self.state_file.read_text())
        return state["requests"] if state.get("date") == self._today() else 0

    def _record_day(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(
            json.dumps({"date": self._today(), "requests": self.used_today() + 1})
        )

    def acquire(self, tokens: int) -> float:
        """Block until a request may be sent; return seconds waited. Raises at the daily cap."""
        if self.rpd and self.used_today() >= self.rpd:
            raise QuotaExhausted(
                f"daily limit of {self.rpd} requests reached; resets at "
                "midnight Pacific time. Re-run the same command to resume."
            )
        waited = 0.0
        while True:
            now = self.clock()
            while self.recent and now - self.recent[0][0] >= 60:
                self.recent.popleft()
            over_rpm = self.rpm and len(self.recent) >= self.rpm
            over_tpm = self.tpm and sum(t for _, t in self.recent) + tokens > self.tpm
            if not (over_rpm or over_tpm) or not self.recent:
                break
            pause = 60 - (now - self.recent[0][0]) + 0.05
            self.sleep(pause)
            waited += pause
        self.recent.append((self.clock(), tokens))
        self._record_day()
        return waited


class ResponseCache:
    """One JSON file per (provider, model, namespace, system, user)."""

    def __init__(self, directory: Path, enabled: bool = True) -> None:
        self.dir, self.enabled = directory, enabled

    def _path(self, *parts: str) -> Path:
        key = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
        return self.dir / key[:2] / f"{key}.json"

    def get(self, *parts: str) -> dict | None:
        p = self._path(*parts)
        return json.loads(p.read_text()) if self.enabled and p.exists() else None

    def put(self, entry: dict, *parts: str) -> None:
        if not self.enabled:
            return
        p = self._path(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(entry))
        tmp.replace(p)  # atomic: a crash never leaves a half-written cache file


class CachedLLM:
    """Shared cache, rate limiting, retries and cost accounting. Subclasses implement _call."""

    provider = "base"
    max_retries = 6

    def __init__(
        self,
        model: str,
        cache: ResponseCache,
        limiter: RateLimiter,
        price: tuple[float, float] | None,
        sleep=time.sleep,
    ) -> None:
        self.model, self.cache, self.limiter, self.price = model, cache, limiter, price
        self.name = f"{self.provider}/{model}"
        self.namespace = ""
        self.usage = Usage()
        self._sleep = sleep

    def _call(self, system: str, user: str) -> tuple[str, int, int]:
        """Send one request; return (text, input_tokens, output_tokens)."""
        raise NotImplementedError

    def _retry_kind(self, error: Exception) -> str | None:
        """'daily', 'rate', 'server' or None (not retryable)."""
        return None

    def _cost(self, tin: int, tout: int) -> float | None:
        return None if self.price is None else (tin * self.price[0] + tout * self.price[1]) / 1e6

    def complete(self, system: str, user: str) -> str:
        start = time.time()
        key = (self.provider, self.model, self.namespace, system, user)
        entry = self.cache.get(*key)
        if entry is None:
            entry = self._fresh(system, user)
            self.cache.put(entry, *key)
        else:
            self.usage.cache_hits += 1
        u = self.usage
        u.calls += 1
        u.input_tokens += entry["input_tokens"]
        u.output_tokens += entry["output_tokens"]
        u.seconds += entry["seconds"]
        u.cost_usd = (
            None
            if u.cost_usd is None or entry["cost_usd"] is None
            else (u.cost_usd + entry["cost_usd"])
        )
        u.wall_seconds += time.time() - start
        return entry["text"]

    def _fresh(self, system: str, user: str) -> dict:
        for attempt in range(self.max_retries + 1):
            self.usage.waited_seconds += self.limiter.acquire(estimate_tokens(system + user))
            t0 = time.time()
            try:
                text, tin, tout = self._call(system, user)
            except Exception as e:  # classify provider errors; re-raise anything else
                kind = self._retry_kind(e)
                if kind == "daily":
                    raise QuotaExhausted(f"provider reports the daily quota is used up: {e}") from e
                if kind is None or attempt == self.max_retries:
                    if kind is not None:
                        raise QuotaExhausted(f"still rate limited after retries: {e}") from e
                    raise
                pause = min(120.0, 5.0 * 2**attempt)
                self._sleep(pause)
                self.usage.waited_seconds += pause
                continue
            self.usage.fresh_calls += 1
            return {
                "text": text,
                "input_tokens": tin,
                "output_tokens": tout,
                "seconds": round(time.time() - t0, 3),
                "cost_usd": self._cost(tin, tout),
                "created": datetime.now(PACIFIC).isoformat(timespec="seconds"),
            }
        raise AssertionError("unreachable")


class GeminiLLM(CachedLLM):
    """Google Gemini via the google-genai SDK (models.generate_content)."""

    provider = "gemini"

    def __init__(self, model: str, api_key: str, max_output_tokens: int, **kw) -> None:
        from google import genai

        super().__init__(model, **kw)
        self.client = genai.Client(api_key=api_key)
        self.max_output_tokens = max_output_tokens

    def _call(self, system: str, user: str) -> tuple[str, int, int]:
        from google.genai import types

        resp = self.client.models.generate_content(
            model=self.model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=self.max_output_tokens,
                response_mime_type="application/json",  # every prompt here asks for JSON
            ),
        )
        um = resp.usage_metadata
        tin = (um.prompt_token_count or 0) if um else 0
        tout = ((um.candidates_token_count or 0) + (um.thoughts_token_count or 0)) if um else 0
        return resp.text or "", tin, tout

    def _retry_kind(self, error: Exception) -> str | None:
        from google.genai import errors

        if isinstance(error, errors.ClientError) and error.code == 429:
            return "daily" if re.search(r"per ?day|PerDay", str(error), re.I) else "rate"
        if isinstance(error, errors.ServerError):
            return "server"
        return None


class AnthropicLLM(CachedLLM):
    """Claude via the official SDK (kept as an alternative provider)."""

    provider = "anthropic"

    def __init__(self, model: str, api_key: str | None, **kw) -> None:
        import anthropic

        super().__init__(model, **kw)
        self.effort = os.getenv("LLM_EFFORT", "medium")
        # Explicit base URL so a shell-level ANTHROPIC_BASE_URL is never picked up by accident.
        self.client = anthropic.Anthropic(
            api_key=api_key, base_url=os.getenv("LLM_BASE_URL") or "https://api.anthropic.com"
        )

    def _call(self, system: str, user: str) -> tuple[str, int, int]:
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        text = (
            json.dumps({"refused": True})
            if resp.stop_reason == "refusal"
            else "".join(b.text for b in resp.content if b.type == "text")
        )
        return text, resp.usage.input_tokens, resp.usage.output_tokens

    def _retry_kind(self, error: Exception) -> str | None:
        import anthropic

        if isinstance(error, anthropic.RateLimitError):
            return "rate"
        if isinstance(error, anthropic.InternalServerError):
            return "server"
        return None


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    return int(value) if value else default


def from_env() -> LLM | None:
    """Build the configured LLM, or None when no provider is configured (demo mode)."""
    from dotenv import load_dotenv

    from peoplelens.config import ROOT

    load_dotenv(ROOT / ".env")
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    if not provider:
        return None
    defaults = {"gemini": "gemini-3.5-flash-lite", "anthropic": "claude-opus-5-5"}
    if provider not in defaults:
        raise ValueError(f"unsupported LLM_PROVIDER '{provider}' (use gemini or anthropic)")
    model = os.getenv("LLM_MODEL", "").strip() or defaults[provider]
    cache_dir = Path(os.getenv("LLM_CACHE_DIR", "").strip() or ROOT / ".cache" / "llm")
    p_in, p_out = os.getenv("LLM_PRICE_IN", "").strip(), os.getenv("LLM_PRICE_OUT", "").strip()
    common = {
        "cache": ResponseCache(
            cache_dir / "responses", enabled=os.getenv("LLM_CACHE", "1").strip() != "0"
        ),
        "limiter": RateLimiter(
            _int_env("LLM_RPM", 10),
            _int_env("LLM_RPD", 1000),
            _int_env("LLM_TPM", 0),
            cache_dir / f"quota_{model}.json",
        ),
        "price": (float(p_in), float(p_out)) if p_in and p_out else PRICES.get(model),
    }
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if provider == "gemini":
        if not api_key:
            raise ValueError("set LLM_API_KEY in .env to your Gemini API key")
        return GeminiLLM(model, api_key, _int_env("LLM_MAX_OUTPUT_TOKENS", 8192), **common)
    return AnthropicLLM(model, api_key or None, **common)
