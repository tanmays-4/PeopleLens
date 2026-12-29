"""The five agent tools. Every result passes the privacy layer before the LLM sees it."""

import math
from dataclasses import dataclass, field
from typing import Any

import duckdb
import pandas as pd

from peoplelens.agent import gold_db
from peoplelens.agent.privacy import DisclosureLedger, hide_small_groups, parent_totals
from peoplelens.agent.sql_guard import guard
from peoplelens.constants import CONSTRUCTS

PROPORTION_METRICS = {
    "pct_any_intent": "share considering leaving within a year (any reason)",
    "pct_leave_government": "share considering leaving for a job outside federal government",
    "pct_leave_other_federal": "share considering another federal job",
    "pct_leave_other_reason": "share considering leaving for another reason (may include "
    "retirement)",
}
INDEX_METRICS = {
    "eei": "Employee Engagement Index (OPM definition, 0-100)",
    "leaders_lead": "EEI subindex: Leaders Lead",
    "supervisors": "EEI subindex: Supervisors",
    "intrinsic_work_experience": "EEI subindex: Intrinsic Work Experience",
    **{f"pct_positive_{c}": f"average percent positive on the {c} items" for c in CONSTRUCTS},
}
TABLE_NOTES = {
    "agency_engagement": "one row per agency: n, eei, subindices, pct_positive_autonomy/voice/"
    "coaching",
    "agency_intent": "one row per agency: n (answered leaving question), pct_any_intent, "
    "pct_leave_government, pct_leave_other_federal, pct_leave_other_reason",
    "unit_summary": "one row per level1 work unit: engagement and intent metrics",
    "segment_summary": "one row per (agency_code or 'ALL', segment_type, segment_value): "
    "engagement and intent. segment_type 'all' = everyone",
    "item_scores": "percent positive/neutral/negative per survey item, per agency or 'ALL'",
    "driver_scores": "descriptive: pct positive among those considering leaving vs staying, "
    "gap_pts = stayers minus leavers",
    "item_dictionary": "survey item code, wording, index, dimension",
    "model_drivers": "LightGBM SHAP top-10 drivers of intent to leave by segment",
    "ownership_gaps": "low-vs-high autonomy/voice/coaching gaps in intent to leave, raw and "
    "adjusted, with 95% CIs; group_var 'all' = everyone, otherwise a segment type with its "
    "group_value (for example group_var 'supervisor_status')",
}


GROUP_KEYS = {"agency_code", "segment_type", "segment_value"}


def catalogue(con: duckdb.DuckDBPyConnection) -> dict:
    """Tables, metrics, segment values and agency codes: what a planner needs to write SQL."""
    segs = con.execute(
        "SELECT segment_type, list(DISTINCT segment_value ORDER BY segment_value) "
        "FROM segment_summary WHERE agency_code = 'ALL' GROUP BY 1 ORDER BY 1"
    ).fetchall()
    agencies = con.execute(
        "SELECT agency_code, agency_name FROM agency_engagement ORDER BY 1"
    ).fetchall()
    return {
        "tables": {
            t: {"about": TABLE_NOTES.get(t, ""), "columns": cols}
            for t, cols in gold_db.schema(con).items()
        },
        "proportion_metrics": PROPORTION_METRICS,
        "index_metrics": INDEX_METRICS,
        "segments": {t: v for t, v in segs},
        "agencies": dict(agencies),
        "rules": "Groups under 10 respondents are hidden. All percentages are weighted.",
    }


@dataclass
class ToolResult:
    tool: str
    args: dict
    rows: list[dict] = field(default_factory=list)
    sql: str | None = None
    hidden_small: int = 0
    hidden_differencing: int = 0
    note: str = ""
    error: str | None = None
    chart: dict | None = None

    def to_dict(self) -> dict:
        return {
            k: v
            for k, v in self.__dict__.items()
            if v not in (None, "", 0, []) or k in ("tool", "rows")
        }


def _records(df: pd.DataFrame) -> list[dict]:
    out = []
    for r in df.to_dict("records"):
        row = {}
        for k, v in r.items():
            if isinstance(v, float):
                v = None if math.isnan(v) else round(v, 2)
            row[k] = v
        out.append(row)
    return out


class Toolbox:
    """Holds the read-only gold connection, the disclosure ledger and the call history."""

    def __init__(self, con: duckdb.DuckDBPyConnection | None = None) -> None:
        self.con = con or gold_db.connect()
        self._parents = parent_totals(self.con)
        self.history: list[ToolResult] = []
        self.new_session()

    def new_session(self) -> None:
        """Forget what was shown (a new user session); parents stay known."""
        self.ledger = DisclosureLedger()
        self.ledger.set_parents(self._parents)

    # -- helpers ---------------------------------------------------------------------
    def _safe(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
        df, small = hide_small_groups(df)
        df, diff = self.ledger.filter(df)
        return df, small, diff

    def _record(self, result: ToolResult) -> dict:
        self.history.append(result)
        return {"result_id": len(self.history) - 1, **result.to_dict()}

    def call(self, name: str, args: dict[str, Any]) -> dict:
        """Dispatch a tool call by name; errors come back as data, never raise."""
        fn = {
            "list_metrics": self.list_metrics,
            "query_gold": self.query_gold,
            "compare_groups": self.compare_groups,
            "explain_drivers": self.explain_drivers,
            "make_chart": self.make_chart,
        }.get(name)
        if fn is None:
            return self._record(ToolResult(name, args, error=f"unknown tool {name}"))
        try:
            return fn(**args)
        except TypeError as e:
            return self._record(ToolResult(name, args, error=f"bad arguments: {e}"))
        except Exception as e:  # tool errors are reported to the planner, not raised
            return self._record(ToolResult(name, args, error=str(e)))

    # -- tools -----------------------------------------------------------------------
    def list_metrics(self) -> dict:
        """Which measures, segments and tables exist."""
        return self._record(ToolResult("list_metrics", {}, rows=[catalogue(self.con)]))

    def query_gold(self, sql: str) -> dict:
        """Run one read-only SELECT on gold tables (guarded, limited, privacy-filtered)."""
        safe_sql = guard(sql)
        df = self.con.execute(safe_sql).df()
        df, small, diff = self._safe(df)
        return self._record(
            ToolResult(
                "query_gold",
                {"sql": sql},
                rows=_records(df),
                sql=safe_sql,
                hidden_small=small,
                hidden_differencing=diff,
            )
        )

    def _segment_row(self, g: dict) -> pd.Series:
        extra = set(g) - GROUP_KEYS
        if extra:
            raise ValueError(
                f"unknown group field(s) {sorted(extra)}: a group is only agency_code, "
                "segment_type and segment_value (one segment, no cross-filters). For "
                "autonomy/voice/coaching gaps within a subgroup, query ownership_gaps by "
                "group_var and group_value."
            )
        agency = g.get("agency_code", "ALL")
        seg_type = g.get("segment_type", "all")
        value = g.get("segment_value", "All respondents")
        df = self.con.execute(
            "SELECT * FROM segment_summary WHERE agency_code = ? AND segment_type = ? "
            "AND segment_value = ?",
            [agency, seg_type, value],
        ).df()
        if df.empty:
            raise ValueError(f"group not found or too small to show: {g}")
        return df.iloc[0]

    def compare_groups(self, metric: str, group_a: dict, group_b: dict) -> dict:
        """Weighted difference a - b with an approximate 95% CI and both sample sizes."""
        if metric not in PROPORTION_METRICS and metric not in INDEX_METRICS:
            raise ValueError(f"unknown metric {metric}")
        rows = pd.DataFrame([self._segment_row(group_a), self._segment_row(group_b)])
        rows, small, diff = self._safe(rows)
        args = {"metric": metric, "group_a": group_a, "group_b": group_b}
        if len(rows) < 2:
            return self._record(
                ToolResult(
                    "compare_groups",
                    args,
                    hidden_small=small,
                    hidden_differencing=diff,
                    error="a group is hidden for privacy",
                )
            )
        a, b = rows.iloc[0], rows.iloc[1]
        out = {
            "metric": metric,
            "group_a": group_a,
            "group_b": group_b,
            "value_a": a[metric],
            "value_b": b[metric],
            "n_a": int(a["n"]),
            "n_b": int(b["n"]),
            "difference_pts": a[metric] - b[metric],
        }
        note = ""
        if metric in PROPORTION_METRICS:
            pa, pb = a[metric] / 100, b[metric] / 100
            se = 100 * math.sqrt(
                pa * (1 - pa) / a["n_eff_intent"] + pb * (1 - pb) / b["n_eff_intent"]
            )
            out |= {
                "ci95_low": out["difference_pts"] - 1.96 * se,
                "ci95_high": out["difference_pts"] + 1.96 * se,
                "n_intent_a": int(a["n_intent"]),
                "n_intent_b": int(b["n_intent"]),
            }
            note = "Approximate CI using Kish effective sample size; treats groups as independent."
        else:
            note = "No CI: index scores are averages of item percentages."
        out = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items()}
        rows_out = [out]
        adj = self._ownership_row(metric, group_a, group_b)
        if adj:
            rows_out.append(adj)
            note += (
                " Adjusted gap (agency, tenure, age, supervisor) from the "
                "shared-ownership analysis is included."
            )
        return self._record(ToolResult("compare_groups", args, rows=rows_out, note=note))

    def _ownership_row(self, metric: str, a: dict, b: dict) -> dict | None:
        """If comparing low vs high bands of one construct, attach the adjusted estimate."""
        t = a.get("segment_type", "")
        if (
            metric not in ("pct_any_intent", "pct_leave_government")
            or t != b.get("segment_type")
            or not t.endswith("_band")
            or {a.get("segment_value"), b.get("segment_value")} != {"low", "high"}
            or a.get("agency_code", "ALL") != "ALL"
        ):
            return None
        target = "any_intent_to_leave" if metric == "pct_any_intent" else "leave_government"
        df = self.con.execute(
            "SELECT construct, target, n, n_low, n_high, raw_gap_pts, raw_ci_low, raw_ci_high,"
            " adj_gap_pts, adj_ci_low, adj_ci_high, coverage FROM ownership_gaps "
            "WHERE construct = ? AND target = ? AND group_var = 'all'",
            [t.removesuffix("_band"), target],
        ).df()
        df, _, _ = self._safe(df)
        if df.empty:
            return None
        row = _records(df)[0]
        row["direction"] = "low minus high"
        return row

    def explain_drivers(
        self,
        segment: dict | None = None,
        segment_type: str | None = None,
        segment_value: str | None = None,
    ) -> dict:
        """Saved group-level drivers: model SHAP ranking and descriptive item gaps.

        Takes {"segment": {...}} or the flat form segment_type=..., segment_value=...
        """
        if segment is None and segment_type is not None:
            segment = {"segment_type": segment_type, "segment_value": segment_value}
        segment = segment or {"segment_type": "all", "segment_value": "All respondents"}
        st = segment.get("segment_type", "all")
        sv = segment.get("segment_value", "All respondents")
        model = self.con.execute(
            "SELECT segment_type, segment_value, rank, feature, item_text, mean_abs_shap, "
            "direction, n FROM model_drivers WHERE segment_type = ? AND segment_value = ? "
            "AND feature LIKE 'q%' ORDER BY rank",
            [st, sv],
        ).df()
        agency = sv if st == "agency_code" else "ALL"
        desc = self.con.execute(
            "SELECT agency_code, variable, item_text, n, n_leavers, n_stayers, "
            "pct_positive_leavers, pct_positive_stayers, gap_pts FROM driver_scores "
            "WHERE agency_code = ? ORDER BY gap_pts DESC LIMIT 10",
            [agency],
        ).df()
        model, s1, _ = self._safe(model)
        desc, s2, _ = self._safe(desc)
        note = (
            "model_drivers: mean |SHAP| from the LightGBM model on held-out data "
            "(association, not cause), survey items only: agency, tenure and other "
            "background features are left out because HR cannot act on them. "
            "descriptive rows: percent positive among people considering leaving vs "
            "staying."
        )
        if model.empty:
            note += " No model drivers saved for this segment (fewer than 100 test rows)."
        return self._record(
            ToolResult(
                "explain_drivers",
                {"segment": segment},
                rows=_records(model) + _records(desc),
                hidden_small=s1 + s2,
                note=note,
            )
        )

    def make_chart(self, spec: dict) -> dict:
        """Build a Vega-Lite bar or line chart from an earlier tool result's rows."""
        rid = int(spec["result_id"])
        if not 0 <= rid < len(self.history):
            raise ValueError("result_id does not refer to an earlier tool result")
        x, y = spec["x"], spec["y"]
        # a result can mix row kinds (explain_drivers: model + descriptive rows)
        rows = [r for r in self.history[rid].rows if x in r and y in r]
        if not rows:
            raise ValueError("x and y must be columns of that result")
        chart = {
            "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
            "title": spec.get("title", ""),
            "data": {"values": [{x: r[x], y: r[y], "n": r.get("n")} for r in rows]},
            "mark": {"type": spec.get("type", "bar"), "tooltip": True},
            "encoding": {
                "y" if spec.get("type", "bar") == "bar" else "x": {
                    "field": x,
                    "type": "nominal",
                    "sort": "-x",
                },
                "x" if spec.get("type", "bar") == "bar" else "y": {
                    "field": y,
                    "type": "quantitative",
                },
                "color": {"value": "#0072B2"},  # colour-blind safe blue
            },
        }
        return self._record(
            ToolResult("make_chart", {"spec": spec}, chart=chart, note=f"chart of result {rid}")
        )
