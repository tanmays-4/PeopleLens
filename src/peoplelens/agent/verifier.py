"""Every number in the final answer must appear in a tool result (allowing for rounding)."""

import re
from collections.abc import Iterable

NUMBER = re.compile(
    r"(?<![A-Za-z_\d.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![A-Za-z_\d.])-?\d+(?:\.\d+)?"
)
ITEM_CODE = re.compile(r"\bQ\d+(?:_\d+)?\b", re.IGNORECASE)
ALWAYS_OK = {2024.0, 95.0}  # survey year; "95% CI"
# describing the 0-100 index scale is not a data claim ("81.3 out of 100", "a 0 to 100 scale")
SCALE = re.compile(
    r"\bout of 100\b|\b0\s*(?:to|-|–)\s*100\b(?=\s*(?:scale|points|range))", re.IGNORECASE
)


def numbers_in_text(text: str) -> list[float]:
    """Numbers written in the text, ignoring survey item codes like Q13."""
    text = ITEM_CODE.sub(" ", text)
    return [float(m.group().replace(",", "")) for m in NUMBER.finditer(text)]


def numbers_in_results(results: Iterable[dict]) -> list[float]:
    out: list[float] = []

    def walk(v):
        if isinstance(v, bool):
            return
        if isinstance(v, int | float):
            out.append(float(v))
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list | tuple):
            for x in v:
                walk(x)
        elif isinstance(v, str):
            out.extend(numbers_in_text(v) if len(v) < 200 else [])

    for r in results:
        walk(r.get("rows", []))
    return out


def _decimals(x: float, raw: str | None = None) -> int:
    s = raw if raw is not None else repr(x)
    return len(s.split(".")[1]) if "." in s else 0


def matches(value: float, source: list[float], decimals: int) -> bool:
    """True if value equals some source number rounded to the answer's precision."""
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    return any(abs(value - s) <= tol or abs(abs(value) - abs(s)) <= tol for s in source)


def verify(answer_texts: list[str], results: list[dict], question: str = "") -> dict:
    """Return {ok, checked, unsupported} for all numbers in the answer texts."""
    source = numbers_in_results(results) + numbers_in_text(question)
    unsupported, checked = [], 0
    for text in answer_texts:
        clean = SCALE.sub(" ", ITEM_CODE.sub(" ", text))
        for m in NUMBER.finditer(clean):
            raw = m.group().replace(",", "")
            value = float(raw)
            if value in ALWAYS_OK:
                continue
            checked += 1
            if not matches(value, source, _decimals(value, raw)):
                unsupported.append(raw)
    return {"ok": not unsupported, "checked": checked, "unsupported": unsupported}
