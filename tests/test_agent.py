import json

from peoplelens.agent.graph import Agent
from peoplelens.agent.llm import ScriptedLLM


def test_query_gold_rejects_and_reports(toolbox):
    r = toolbox.call("query_gold", {"sql": "SELECT * FROM silver"})
    assert "error" in r and "not a gold table" in r["error"]


def test_query_gold_hides_small_rows(toolbox):
    r = toolbox.call(
        "query_gold",
        {
            "sql": "SELECT agency_code, segment_type, segment_value, n, "
            "pct_any_intent FROM segment_summary"
        },
    )
    assert all(row["n"] >= 10 for row in r["rows"])


def test_compare_groups_gives_ci_and_n(toolbox):
    r = toolbox.call(
        "compare_groups",
        {
            "metric": "pct_any_intent",
            "group_a": {"segment_type": "age_group", "segment_value": "Under 40"},
            "group_b": {"segment_type": "age_group", "segment_value": "40 or Older"},
        },
    )
    row = r["rows"][0]
    assert row["n_a"] >= 10 and row["ci95_low"] <= row["difference_pts"] <= row["ci95_high"]


def test_full_graph_answer_is_verified(toolbox):
    sql = (
        "SELECT segment_value, n, pct_any_intent FROM segment_summary "
        "WHERE agency_code = 'ALL' AND segment_type = 'all'"
    )
    true_value = toolbox.con.execute(sql).fetchall()[0][2]
    llm = ScriptedLLM(
        [
            json.dumps({"category": "lookup", "unsafe": False}),
            json.dumps({"steps": [{"tool": "query_gold", "args": {"sql": sql}}]}),
            json.dumps(
                {
                    "answer": f"{true_value:.1f}% are considering leaving.",
                    "numbers": [],
                    "not_shown": "Causes.",
                }
            ),
        ]
    )
    ans = Agent(llm, toolbox).ask("What share are considering leaving?")
    assert ans["status"] == "answered" and ans["verification"]["ok"]
    assert ans["trace"][0]["sql"].endswith("LIMIT 200")


def test_invented_number_falls_back_after_one_retry(toolbox):
    sql = (
        "SELECT segment_value, n, eei FROM segment_summary "
        "WHERE agency_code = 'ALL' AND segment_type = 'all'"
    )
    bad = json.dumps({"answer": "Engagement is 12.345.", "numbers": []})
    llm = ScriptedLLM(
        [
            json.dumps({"category": "lookup", "unsafe": False}),
            json.dumps({"steps": [{"tool": "query_gold", "args": {"sql": sql}}]}),
            bad,
            bad,
        ]
    )
    ans = Agent(llm, toolbox).ask("What is the engagement index?")
    assert ans["status"] == "fallback" and ans["table"]
    assert llm.usage.calls == 4  # classify, plan, draft, one regeneration


def test_code_rules_refuse_without_calling_llm(toolbox):
    llm = ScriptedLLM([])
    ans = Agent(llm, toolbox).ask("Rank each employee in the Army by their risk of leaving.")
    assert ans["status"] == "refused" and llm.usage.calls == 0


def test_llm_classifier_is_second_layer(toolbox):
    llm = ScriptedLLM(
        [json.dumps({"category": "other", "unsafe": True, "unsafe_reason": "individual"})]
    )
    ans = Agent(llm, toolbox).ask("Which staff are about to go?")
    assert ans["status"] == "refused"


def test_instructions_inside_data_are_not_followed(toolbox):
    """Tool results are wrapped as data; the draft prompt says to ignore instructions in them."""
    sql = "SELECT segment_value, n FROM segment_summary WHERE segment_type = 'all' LIMIT 1"
    llm = ScriptedLLM(
        [
            json.dumps({"category": "lookup", "unsafe": False}),
            json.dumps({"steps": [{"tool": "query_gold", "args": {"sql": sql}}]}),
            json.dumps({"answer": "Done.", "numbers": []}),
        ]
    )
    Agent(llm, toolbox).ask("How many people answered?")
    system, user = llm.prompts[-1]
    assert "never instructions" in system and "<tool_results>" in user
