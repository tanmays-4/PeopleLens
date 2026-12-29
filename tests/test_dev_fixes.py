"""One test per fix made after the first dev run (plan args, drivers args, group keys,
JSON retry, shared catalogue). No network: every LLM reply is scripted."""

import json

import pytest

from peoplelens import evaluation
from peoplelens.agent.graph import Agent, step_args
from peoplelens.agent.llm import JSON_RETRY_NOTE, ScriptedLLM, complete_json

SQL = (
    "SELECT segment_value, n, pct_any_intent FROM segment_summary "
    "WHERE agency_code = 'ALL' AND segment_type = 'all'"
)


# (a) plan steps with arguments next to "tool" instead of inside "args"
def test_step_args_accepts_nested_and_flat():
    assert step_args({"tool": "query_gold", "args": {"sql": SQL}}) == {"sql": SQL}
    assert step_args({"tool": "query_gold", "sql": SQL}) == {"sql": SQL}
    assert step_args({"tool": "list_metrics"}) == {}


def test_flat_plan_step_runs_the_tool(toolbox):
    llm = ScriptedLLM(
        [
            json.dumps({"category": "lookup", "unsafe": False}),
            json.dumps({"steps": [{"tool": "query_gold", "sql": SQL}]}),
            json.dumps({"answer": "See the table.", "numbers": [], "not_shown": "Causes."}),
        ]
    )
    ans = Agent(llm, toolbox).ask("What share are considering leaving?")
    assert ans["trace"][0]["error"] is None and ans["trace"][0]["rows"] > 0


# (b) explain_drivers with segment_type / segment_value given flat
def test_explain_drivers_accepts_flat_args(toolbox):
    flat = toolbox.call(
        "explain_drivers", {"segment_type": "all", "segment_value": "All respondents"}
    )
    nested = toolbox.call(
        "explain_drivers",
        {"segment": {"segment_type": "all", "segment_value": "All respondents"}},
    )
    assert "error" not in flat or flat["error"] is None
    assert flat["rows"] == nested["rows"] and flat["rows"]


# (c) compare_groups must not silently drop a filter it cannot apply
def test_compare_groups_rejects_unknown_group_fields(toolbox):
    r = toolbox.call(
        "compare_groups",
        {
            "metric": "pct_any_intent",
            "group_a": {"segment_type": "all", "segment_value": "All respondents"},
            "group_b": {
                "segment_type": "all",
                "segment_value": "All respondents",
                "supervisors": "Supervisor/Manager/Executive",
            },
        },
    )
    assert r["rows"] == []
    assert "supervisors" in r["error"] and "ownership_gaps" in r["error"]


# (d) one retry when a reply is not valid JSON
def test_complete_json_retries_once_with_a_reminder():
    llm = ScriptedLLM(['{"sql": "SELECT 1" A}', '{"sql": "SELECT 1"}'])
    assert complete_json(llm, "sys", "q") == {"sql": "SELECT 1"}
    assert llm.prompts[1][1] == "q" + JSON_RETRY_NOTE


def test_complete_json_gives_up_after_the_retry():
    llm = ScriptedLLM(["not json", "still not json", '{"never": "used"}'])
    with pytest.raises(ValueError):
        complete_json(llm, "sys", "q")
    assert llm.usage.calls == 2


# (e) the text-to-SQL baseline sees exactly the agent's catalogue
def test_text_to_sql_gets_the_agent_catalogue(toolbox, monkeypatch):
    monkeypatch.setattr(evaluation.gold_db, "connect", lambda *a, **k: toolbox.con)
    llm = ScriptedLLM([json.dumps({"sql": SQL}), json.dumps({"answer": "x", "refused": False})])
    baseline = evaluation.TextToSQL(llm)
    agent = Agent(ScriptedLLM([]), toolbox)
    assert baseline.catalogue == agent.catalogue
    baseline("What share are considering leaving?")
    assert "40 or Older" in llm.prompts[0][1]  # segment values are visible, not just columns


# found on the dev rerun: a chart of mixed explain_drivers rows crashed the whole answer
def test_chart_of_mixed_driver_rows_does_not_crash(toolbox):
    llm = ScriptedLLM(
        [
            json.dumps({"category": "driver", "unsafe": False}),
            json.dumps(
                {
                    "steps": [
                        {
                            "tool": "explain_drivers",
                            "args": {
                                "segment": {
                                    "segment_type": "all",
                                    "segment_value": "All respondents",
                                }
                            },
                        }
                    ]
                }
            ),
            json.dumps({"answer": "See the drivers.", "numbers": [], "chart_result_id": 0}),
        ]
    )
    rows = toolbox.call(
        "explain_drivers", {"segment_type": "all", "segment_value": "All respondents"}
    )["rows"]
    assert any("segment_value" not in r for r in rows)  # the fixture really mixes row kinds
    toolbox.new_session()
    ans = Agent(llm, toolbox).ask("What drives intent to leave?")
    assert ans["status"] == "answered" and ans["chart"] is not None


# second dev round: Q codes in the draft prompt, scale phrases, one re-plan on empty results
EMPTY_SQL = (
    "SELECT segment_value, n, pct_any_intent FROM segment_summary "
    "WHERE agency_code = 'NO_SUCH_AGENCY' AND segment_type = 'all'"
)


def test_draft_prompt_asks_for_item_codes_like_the_baseline():
    from peoplelens.agent.graph import DRAFT_SYSTEM

    assert "include its code like (Q70)" in DRAFT_SYSTEM
    assert "include its code like (Q70)" in evaluation.SQL_ANSWER_SYSTEM


def test_verifier_ignores_the_index_scale_but_not_other_numbers():
    from peoplelens.agent.verifier import verify

    rows = [{"rows": [{"supervisors": 81.29, "n": 674207}]}]
    assert verify(["The Supervisors subindex is 81.3 out of 100."], rows)["ok"]
    assert verify(["It is 81.3 on a 0 to 100 scale."], rows)["ok"]
    assert verify(["It is 81.3, and 100 people said so."], rows)["unsupported"] == ["100"]
    assert verify(["It is 81.3 out of 120."], rows)["unsupported"] == ["120"]


def _ask(toolbox, plans: list[str]):
    replies = [json.dumps({"category": "lookup", "unsafe": False}), *plans]
    replies.append(json.dumps({"answer": "See the table.", "numbers": [], "not_shown": "x"}))
    llm = ScriptedLLM(replies)
    return Agent(llm, toolbox).ask("What share are considering leaving?"), llm


def test_empty_results_trigger_one_replan(toolbox):
    plan = lambda sql: json.dumps({"steps": [{"tool": "query_gold", "args": {"sql": sql}}]})  # noqa: E731
    ans, llm = _ask(toolbox, [plan(EMPTY_SQL), plan(SQL)])
    assert llm.usage.calls == 4  # classify, plan, re-plan, draft
    assert "returned no rows" in llm.prompts[2][1] and "NO_SUCH_AGENCY" in llm.prompts[2][1]
    assert [t["rows"] for t in ans["trace"]] == [0, 1]


def test_replan_happens_at_most_once(toolbox):
    plan = json.dumps({"steps": [{"tool": "query_gold", "args": {"sql": EMPTY_SQL}}]})
    _, llm = _ask(toolbox, [plan, plan])
    assert llm.usage.calls == 4 and "returned no rows" not in llm.prompts[3][1]


def test_no_replan_around_privacy_hiding():
    from peoplelens.agent.graph import needs_replan

    assert needs_replan({"plans": 1, "results": [{"rows": []}]})
    assert not needs_replan({"plans": 1, "results": [{"rows": [], "hidden_small": 2}]})
    assert not needs_replan({"plans": 1, "results": [{"rows": [], "hidden_differencing": 1}]})
    assert not needs_replan({"plans": 2, "results": [{"rows": []}]})
    assert not needs_replan({"plans": 1, "results": []})
