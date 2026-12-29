"""One small LLM interface. Provider and model come from `.env`.

Only an Anthropic provider is implemented; another provider can be added by writing one class
with the same `complete()` method. `ScriptedLLM` replays fixed replies for tests and demos.
"""

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Protocol

# USD per million tokens (input, output). Override with LLM_PRICE_IN / LLM_PRICE_OUT.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    cost_usd: float | None = 0.0

    def add(self, other: "Usage") -> None:
        self.calls += other.calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.seconds += other.seconds
        self.cost_usd = (
            None if None in (self.cost_usd, other.cost_usd) else (self.cost_usd + other.cost_usd)
        )


class LLM(Protocol):
    name: str
    usage: Usage

    def complete(self, system: str, user: str) -> str:
        """Return the model's text reply to one system + user message."""
        ...


def parse_json(text: str) -> dict:
    """Parse the first JSON object in a reply (models sometimes wrap it in prose/fences)."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError("no JSON object in reply")
    return json.loads(m.group())


@dataclass
class ScriptedLLM:
    """Returns replies in order; used by tests so the graph runs without a network."""

    replies: list[str]
    name: str = "scripted"
    usage: Usage = field(default_factory=Usage)
    prompts: list[tuple[str, str]] = field(default_factory=list)

    def complete(self, system: str, user: str) -> str:
        self.prompts.append((system, user))
        self.usage.calls += 1
        return self.replies.pop(0) if self.replies else "{}"


class AnthropicLLM:
    """Claude via the official SDK. Reads LLM_MODEL, LLM_API_KEY, LLM_BASE_URL, LLM_EFFORT."""

    def __init__(self) -> None:
        import anthropic

        self.model = os.getenv("LLM_MODEL") or "claude-opus-5-5"
        self.name = f"anthropic/{self.model}"
        self.effort = os.getenv("LLM_EFFORT", "medium")
        # Explicit base URL so a shell-level ANTHROPIC_BASE_URL is never picked up by accident.
        self.client = anthropic.Anthropic(
            api_key=os.getenv("LLM_API_KEY") or None,
            base_url=os.getenv("LLM_BASE_URL") or "https://api.anthropic.com",
        )
        price = PRICES.get(self.model)
        p_in, p_out = os.getenv("LLM_PRICE_IN"), os.getenv("LLM_PRICE_OUT")
        self.price = (float(p_in), float(p_out)) if p_in and p_out else price
        self.usage = Usage()

    def complete(self, system: str, user: str) -> str:
        t0 = time.time()
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        u = Usage(
            calls=1,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            seconds=time.time() - t0,
        )
        u.cost_usd = (
            None
            if self.price is None
            else (u.input_tokens * self.price[0] + u.output_tokens * self.price[1]) / 1e6
        )
        self.usage.add(u)
        if resp.stop_reason == "refusal":
            return json.dumps({"refused": True})
        return "".join(b.text for b in resp.content if b.type == "text")


def from_env() -> LLM | None:
    """Build the configured LLM, or None when no provider is configured (demo mode)."""
    from dotenv import load_dotenv

    from peoplelens.config import ROOT

    load_dotenv(ROOT / ".env")
    provider = os.getenv("LLM_PROVIDER", "").lower()
    if provider == "anthropic":
        return AnthropicLLM()
    if provider:
        raise ValueError(f"unsupported LLM_PROVIDER '{provider}' (supported: anthropic)")
    return None
