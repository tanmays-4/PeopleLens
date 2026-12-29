"""Rate limiter, response cache, retries and resumable evaluation, all without a network."""

import json

import pytest

from peoplelens import evaluation
from peoplelens.agent.llm import CachedLLM, QuotaExhausted, RateLimiter, ResponseCache


class FakeClock:
    def __init__(self, t: float = 1_800_000_000.0) -> None:
        self.t, self.slept = t, 0.0

    def time(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s
        self.slept += s


class FakeLLM(CachedLLM):
    provider = "fake"

    def __init__(self, tmp_path, replies=None, errors=None, rpd=0, clock=None):
        clock = clock or FakeClock()
        super().__init__(
            "m",
            ResponseCache(tmp_path / "cache"),
            RateLimiter(0, rpd, 0, tmp_path / "quota.json", clock.time, clock.sleep),
            price=(1.0, 2.0),
            sleep=clock.sleep,
        )
        self.replies = replies or (lambda system, user: '{"answer": "ok"}')
        self.errors = list(errors or [])
        self.sent = 0

    def _call(self, system, user):
        if self.errors:
            raise self.errors.pop(0)
        self.sent += 1
        return self.replies(system, user), 100, 10

    def _retry_kind(self, error):
        return {"RateErr": "rate", "DayErr": "daily"}.get(type(error).__name__)


class RateErr(Exception):
    pass


class DayErr(Exception):
    pass


def test_rpm_waits_for_the_window(tmp_path):
    clock = FakeClock()
    lim = RateLimiter(2, 0, 0, tmp_path / "q.json", clock.time, clock.sleep)
    lim.acquire(10)
    lim.acquire(10)
    waited = lim.acquire(10)
    assert waited == pytest.approx(60.05) and clock.slept == pytest.approx(60.05)


def test_tpm_limit(tmp_path):
    clock = FakeClock()
    lim = RateLimiter(0, 0, 1000, tmp_path / "q.json", clock.time, clock.sleep)
    lim.acquire(800)
    assert lim.acquire(300) > 0  # 800 + 300 > 1000 tokens in the same minute


def test_daily_cap_is_persisted_and_resets_next_day(tmp_path):
    clock = FakeClock()
    lim = RateLimiter(0, 2, 0, tmp_path / "q.json", clock.time, clock.sleep)
    lim.acquire(1)
    lim.acquire(1)
    again = RateLimiter(0, 2, 0, tmp_path / "q.json", clock.time, clock.sleep)  # new process
    with pytest.raises(QuotaExhausted):
        again.acquire(1)
    clock.t += 24 * 3600
    assert again.acquire(1) == 0


def test_cache_avoids_repeat_requests_but_counts_cost(tmp_path):
    llm = FakeLLM(tmp_path)
    assert llm.complete("sys", "q") == llm.complete("sys", "q")
    assert llm.sent == 1 and llm.usage.calls == 2 and llm.usage.cache_hits == 1
    assert llm.usage.cost_usd == pytest.approx(2 * (100 * 1.0 + 10 * 2.0) / 1e6)


def test_namespace_separates_runs(tmp_path):
    llm = FakeLLM(tmp_path)
    llm.namespace = "run1"
    llm.complete("sys", "q")
    llm.namespace = "run2"
    llm.complete("sys", "q")
    assert llm.sent == 2


def test_rate_errors_are_retried(tmp_path):
    llm = FakeLLM(tmp_path, errors=[RateErr("429"), RateErr("429")])
    assert llm.complete("s", "u") == '{"answer": "ok"}'
    assert llm.usage.waited_seconds >= 15  # 5 s + 10 s back-off


def test_daily_quota_error_stops(tmp_path):
    with pytest.raises(QuotaExhausted):
        FakeLLM(tmp_path, errors=[DayErr("429 per day")]).complete("s", "u")


def test_other_errors_are_not_swallowed(tmp_path):
    with pytest.raises(KeyError):
        FakeLLM(tmp_path, errors=[KeyError("bad")]).complete("s", "u")


def test_eval_resumes_after_quota(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "RUNS_DIR", tmp_path)
    qs = [
        {
            "id": f"R{i}",
            "category": "refusal",
            "question": f"unsafe {i}",
            "score": {"type": "refuse"},
        }
        for i in range(4)
    ]
    reply = lambda s, u: json.dumps({"answer": "no", "refused": True})  # noqa: E731
    llm = FakeLLM(tmp_path, replies=reply, rpd=2)
    out = evaluation.run_file("test", "no_tools")
    with pytest.raises(QuotaExhausted):
        evaluation.run_system("no_tools", llm, qs, {}, 1, "test", out, set())
    saved = evaluation.load_done(out, llm.name)
    assert [r["id"] for r in saved] == ["R0", "R1"]  # nothing recorded for the failed question

    clock = FakeClock(llm.limiter.clock() + 24 * 3600)  # next day: quota is back
    llm2 = FakeLLM(tmp_path, replies=reply, rpd=2, clock=clock)
    done = {(r["id"], r["run"]) for r in saved}
    new = evaluation.run_system("no_tools", llm2, qs, {}, 1, "test", out, done)
    assert [r["id"] for r in new] == ["R2", "R3"] and llm2.sent == 2
    assert all(r["correct"] for r in evaluation.load_done(out, llm.name))


def test_resume_refuses_to_mix_models(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text(json.dumps({"id": "T1", "run": 1, "llm": "gemini/old"}) + "\n")
    with pytest.raises(SystemExit):
        evaluation.load_done(p, "gemini/new")


def test_gemini_response_parsing_and_errors(tmp_path):
    """Uses real google-genai types with a stub client; no network."""
    from google.genai import errors, types

    from peoplelens.agent.llm import GeminiLLM

    llm = GeminiLLM(
        "gemini-3.5-flash-lite",
        "fake-key",
        512,
        cache=ResponseCache(tmp_path / "c"),
        limiter=RateLimiter(0, 0, 0, tmp_path / "q.json"),
        price=(0.30, 2.50),
    )
    resp = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=[types.Part(text='{"answer": "hi"}')])
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=120, candidates_token_count=30, thoughts_token_count=50
        ),
    )
    seen = {}

    def fake_generate(model, contents, config):
        seen.update(
            model=model,
            contents=contents,
            system=config.system_instruction,
            mime=config.response_mime_type,
            max_out=config.max_output_tokens,
        )
        return resp

    llm.client.models.generate_content = fake_generate
    assert llm.complete("SYS", "USER") == '{"answer": "hi"}'
    assert seen == {
        "model": "gemini-3.5-flash-lite",
        "contents": "USER",
        "system": "SYS",
        "mime": "application/json",
        "max_out": 512,
    }
    assert (llm.usage.input_tokens, llm.usage.output_tokens) == (120, 80)  # thinking billed
    assert llm.usage.cost_usd == pytest.approx((120 * 0.30 + 80 * 2.50) / 1e6)

    minute = errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "Quota exceeded per minute",
            }
        },
    )
    day = errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "GenerateRequestsPerDayPerProject",
            }
        },
    )
    bad = errors.ClientError(400, {"error": {"code": 400, "message": "bad"}})
    assert llm._retry_kind(minute) == "rate"
    assert llm._retry_kind(day) == "daily"
    assert llm._retry_kind(bad) is None
