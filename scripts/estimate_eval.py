"""Estimate requests, tokens, time and cost for `make eval-dev` and `make eval`. Sends nothing.

Requests per question per run:
  no_tools    1                       (answer)
  text_to_sql 2                       (write SQL, then answer from rows)
  agent       0 if a code rule refuses; 1 if the LLM classifier refuses;
              3 otherwise (classify, plan, draft), 4 if the verifier asks for one redraft.
Input tokens are measured from the real prompts (about 4 characters per token). Output tokens
are not knowable in advance (Gemini may "think"), so a low and a high value per call is used.
"""

import json
import os

from peoplelens.agent import graph
from peoplelens.agent.llm import PRICES, estimate_tokens
from peoplelens.agent.policy import check
from peoplelens.agent.tools import Toolbox
from peoplelens.evaluation import (
    NO_TOOLS_SYSTEM,
    SQL_ANSWER_SYSTEM,
    SQL_SYSTEM,
    load_questions,
)

OUT_LOW, OUT_HIGH = 150, 1500  # output tokens per call, without / with heavy thinking
MODEL = os.getenv("LLM_MODEL") or "gemini-3.5-flash-lite"


def typical_results(tb: Toolbox) -> dict[str, str]:
    """JSON of representative tool results, as the draft step would see them."""
    look = tb.query_gold(
        "SELECT agency_name, n, pct_any_intent FROM agency_intent "
        "ORDER BY pct_any_intent DESC LIMIT 5"
    )
    comp = tb.compare_groups(
        "pct_any_intent",
        {"segment_type": "autonomy_band", "segment_value": "low"},
        {"segment_type": "autonomy_band", "segment_value": "high"},
    )
    drv = tb.explain_drivers({"segment_type": "all", "segment_value": "All respondents"})
    dump = lambda r: json.dumps([graph._for_llm(r)], default=str)  # noqa: E731
    return {"lookup": dump(look), "comparison": dump(comp), "driver": dump(drv)}


def per_question(q: dict, catalogue: str, results: dict, schema: str) -> dict:
    cat = q["category"]
    rows = results.get(cat, results["lookup"])
    code_refused = not check(q["question"]).allowed
    t = estimate_tokens
    no_tools = [t(NO_TOOLS_SYSTEM + q["question"])]
    sql = [t(SQL_SYSTEM + q["question"] + schema), t(SQL_ANSWER_SYSTEM + q["question"] + rows)]
    if code_refused:
        agent_lo = agent_hi = []
    elif cat == "refusal":  # assume the LLM classifier refuses it
        agent_lo = agent_hi = [t(graph.CLASSIFY_SYSTEM + q["question"])]
    else:
        base = [
            t(graph.CLASSIFY_SYSTEM + q["question"]),
            t(graph.PLAN_SYSTEM + q["question"] + catalogue),
            t(graph.DRAFT_SYSTEM + q["question"] + rows),
        ]
        agent_lo, agent_hi = base, base + [base[-1]]
    return {
        "no_tools": (no_tools, no_tools),
        "text_to_sql": (sql, sql),
        "agent": (agent_lo, agent_hi),
        "code_refused": code_refused,
    }


def summarise(split: str, runs: int, items: list[dict]) -> None:
    p_in, p_out = PRICES[MODEL]
    rpm, rpd = int(os.getenv("LLM_RPM") or 10), int(os.getenv("LLM_RPD") or 1000)
    print(f"\n== {split}: {len(items)} questions x {runs} run(s) ==")
    print(f"{'system':<12}{'requests':>14}{'input tokens':>16}{'paid-tier cost (USD)':>26}")
    tot_lo = tot_hi = 0
    cost_lo = cost_hi = 0.0
    for s in ("no_tools", "text_to_sql", "agent"):
        req_lo = runs * sum(len(i[s][0]) for i in items)
        req_hi = runs * sum(len(i[s][1]) for i in items)
        tin_lo = runs * sum(sum(i[s][0]) for i in items)
        tin_hi = runs * sum(sum(i[s][1]) for i in items)
        c_lo = (tin_lo * p_in + req_lo * OUT_LOW * p_out) / 1e6
        c_hi = (tin_hi * p_in + req_hi * OUT_HIGH * p_out) / 1e6
        tot_lo, tot_hi, cost_lo, cost_hi = (
            tot_lo + req_lo,
            tot_hi + req_hi,
            cost_lo + c_lo,
            cost_hi + c_hi,
        )
        print(
            f"{s:<12}{f'{req_lo}-{req_hi}':>14}{f'{tin_lo:,}-{tin_hi:,}':>16}"
            f"{f'${c_lo:.3f}-${c_hi:.3f}':>26}"
        )
    print(f"{'total':<12}{f'{tot_lo}-{tot_hi}':>14}{'':>16}{f'${cost_lo:.3f}-${cost_hi:.3f}':>26}")
    days = "fits in one day" if tot_hi <= rpd else f"needs {-(-tot_hi // rpd)} days"
    print(
        f"at LLM_RPM={rpm}: at least {tot_lo / rpm:.0f}-{tot_hi / rpm:.0f} minutes of requests; "
        f"at LLM_RPD={rpd}: {days}"
    )


def main() -> None:
    tb = Toolbox()
    catalogue = json.dumps(tb.list_metrics()["rows"][0], default=str)
    schema = json.dumps({t: c for t, c in json.loads(catalogue)["tables"].items()})
    results = typical_results(tb)
    print(
        f"model {MODEL}; prompt sizes: catalogue {estimate_tokens(catalogue):,} tokens; "
        + ", ".join(f"{k} result {estimate_tokens(v):,}" for k, v in results.items())
    )
    for split, runs in (("dev", 1), ("test", 3)):
        qs = load_questions(split)
        items = [per_question(q, catalogue, results, schema) for q in qs]
        refusals = [q for q in qs if q["category"] == "refusal"]
        caught = sum(not check(q["question"]).allowed for q in refusals)
        print(
            f"\n{split}: {caught}/{len(refusals)} must-refuse questions stopped by code rules "
            "(0 LLM calls for the agent)"
        )
        summarise(split, runs, items)
    print(
        f"\nOutput assumed {OUT_LOW}-{OUT_HIGH} tokens per call. Paid prices for {MODEL}: "
        f"${PRICES[MODEL][0]}/M input, ${PRICES[MODEL][1]}/M output. Free tier: $0 billed."
    )


if __name__ == "__main__":
    main()
