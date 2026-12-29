"""Gold: aggregated tables only. All percentages use POSTWT; every row carries unweighted n.

Definitions (FEVS Technical Report 2024, ch.6):
- percent positive = weighted share answering 4 or 5 among those who gave a 1-5 answer.
  'Do Not Know' / 'No Basis to Judge' and blanks are excluded from the denominator.
- index score = mean of the unrounded item percent-positive scores; EEI = mean of 3 subindices.
"""

import duckdb
import pandas as pd

from peoplelens.codebook import Codebook
from peoplelens.constants import CONSTRUCTS, DEMOGRAPHICS, EEI_SUBINDICES, LIKERT_ITEMS

SEGMENT_TYPES = [
    *DEMOGRAPHICS.values(),
    "telework",
    *[f"{c}_band" for c in CONSTRUCTS],
]


def pct_positive(col: str, w: str = "weight") -> str:
    """SQL for the weighted percent positive of one item."""
    return (
        f"100.0 * SUM(CASE WHEN {col} >= 4 THEN {w} ELSE 0 END) "
        f"/ NULLIF(SUM(CASE WHEN {col} IS NOT NULL THEN {w} END), 0)"
    )


def mean_of(exprs: list[str]) -> str:
    """SQL averaging several scalar expressions."""
    return "(" + " + ".join(f"({e})" for e in exprs) + f") / {len(exprs)}"


def engagement_exprs(w: str = "weight") -> dict[str, str]:
    """SQL expressions for the EEI, its subindices and the three shared-ownership scores."""
    sub = {k: mean_of([pct_positive(i.lower(), w) for i in v]) for k, v in EEI_SUBINDICES.items()}
    out = {"eei": mean_of(list(sub.values())), **sub}
    for name, items in CONSTRUCTS.items():
        out[f"pct_positive_{name}"] = mean_of([pct_positive(i.lower(), w) for i in items])
    return out


def intent_exprs(w: str = "weight") -> dict[str, str]:
    """SQL for weighted intent-to-leave shares among those who answered DLEAVING."""
    denom = f"NULLIF(SUM(CASE WHEN any_intent_to_leave IS NOT NULL THEN {w} END), 0)"

    def share(cond: str) -> str:
        return f"100.0 * SUM(CASE WHEN {cond} THEN {w} ELSE 0 END) / {denom}"

    return {
        "n_intent": "COUNT(any_intent_to_leave)",
        # Kish effective sample size, used for approximate CIs on differences.
        "n_eff_intent": (
            f"POWER(SUM(CASE WHEN any_intent_to_leave IS NOT NULL THEN {w} END), 2) "
            f"/ NULLIF(SUM(CASE WHEN any_intent_to_leave IS NOT NULL THEN {w} * {w} END), 0)"
        ),
        "pct_any_intent": share("any_intent_to_leave = 1"),
        "pct_leave_government": share("leave_government = 1"),
        "pct_leave_other_federal": share("leaving_reason LIKE 'Yes, to take another job within%'"),
        "pct_leave_other_reason": share("leaving_reason LIKE 'Yes, other%'"),
    }


def _select(exprs: dict[str, str]) -> str:
    return ",\n".join(f"{e} AS {k}" for k, e in exprs.items())


def _suppress(df: pd.DataFrame, min_n: int) -> pd.DataFrame:
    """Drop groups below min_n; blank intent metrics where too few answered DLEAVING."""
    df = df[df["n"] >= min_n].copy()
    if "n_intent" in df.columns:
        small = df["n_intent"] < min_n
        intent_cols = [c for c in df.columns if c.startswith("pct_") and "leave" in c]
        df.loc[small, [*intent_cols, "pct_any_intent", "n_eff_intent"]] = None
    return df.reset_index(drop=True)


def _sql_agency_engagement() -> str:
    return f"""SELECT agency_code, agency_name, COUNT(*) AS n, {_select(engagement_exprs())}
        FROM silver GROUP BY agency_code, agency_name ORDER BY agency_code"""


def _sql_agency_intent() -> str:
    exprs = intent_exprs()
    exprs.pop("n_intent")  # n is the number who answered here
    return f"""SELECT agency_code, agency_name, COUNT(any_intent_to_leave) AS n, {_select(exprs)}
        FROM silver GROUP BY agency_code, agency_name ORDER BY agency_code"""


def _sql_unit_summary() -> str:
    exprs = engagement_exprs() | intent_exprs()
    return f"""SELECT agency_code, agency_name, level1_code, level1_name, COUNT(*) AS n,
        {_select(exprs)} FROM silver
        GROUP BY agency_code, agency_name, level1_code, level1_name ORDER BY level1_code"""


def _sql_segment_summary() -> str:
    """Engagement and intent by one segment at a time, governmentwide and within each agency."""
    exprs = _select(engagement_exprs() | intent_exprs())
    parts = []
    for seg in ["all", *SEGMENT_TYPES]:
        if seg == "all":
            value, where, sets = "'All respondents'", "", "((), (agency_code))"
        else:
            value, where, sets = seg, f"WHERE {seg} IS NOT NULL", f"(({seg}), (agency_code, {seg}))"
        parts.append(
            f"""SELECT COALESCE(agency_code, 'ALL') AS agency_code,
            '{seg}' AS segment_type, CAST({value} AS VARCHAR(200)) AS segment_value,
            COUNT(*) AS n, {exprs}
            FROM silver {where} GROUP BY GROUPING SETS {sets}"""
        )
    return " UNION ALL ".join(parts) + " ORDER BY 1, 2, 3"


def _sql_items_long() -> str:
    """One row per respondent x answered Likert item (portable UNION ALL, no UNPIVOT)."""
    return " UNION ALL ".join(
        f"SELECT agency_code, weight, any_intent_to_leave, '{i}' AS variable, "
        f"{i.lower()} AS value FROM silver WHERE {i.lower()} IS NOT NULL"
        for i in LIKERT_ITEMS
    )


def _sql_item_scores() -> str:
    """Percent positive / neutral / negative for every item, governmentwide and per agency."""

    def pct(cond: str) -> str:
        return f"100.0 * SUM(CASE WHEN {cond} THEN weight ELSE 0 END) / SUM(weight)"

    return f"""SELECT COALESCE(agency_code, 'ALL') AS agency_code, variable, COUNT(*) AS n,
        {pct("value >= 4")} AS pct_positive, {pct("value = 3")} AS pct_neutral,
        {pct("value <= 2")} AS pct_negative
        FROM items_long GROUP BY GROUPING SETS ((variable), (agency_code, variable))
        ORDER BY 1, 2"""


def _sql_driver_scores() -> str:
    """Descriptive drivers: percent positive among people intending to leave vs staying.

    gap_pts = stayers minus leavers. This is an association, not a cause.
    """

    def pp(group: int) -> str:
        return (
            f"100.0 * SUM(CASE WHEN any_intent_to_leave = {group} AND value >= 4 THEN weight "
            f"ELSE 0 END) / NULLIF(SUM(CASE WHEN any_intent_to_leave = {group} THEN weight END), 0)"
        )

    return f"""SELECT d.*, pct_positive_stayers - pct_positive_leavers AS gap_pts FROM (
        SELECT COALESCE(agency_code, 'ALL') AS agency_code, variable,
        COUNT(*) AS n,
        COUNT(*) FILTER (WHERE any_intent_to_leave = 1) AS n_leavers,
        COUNT(*) FILTER (WHERE any_intent_to_leave = 0) AS n_stayers,
        {pp(1)} AS pct_positive_leavers, {pp(0)} AS pct_positive_stayers
        FROM items_long WHERE any_intent_to_leave IS NOT NULL
        GROUP BY GROUPING SETS ((variable), (agency_code, variable))) AS d
        ORDER BY 1, gap_pts DESC"""


def gold_sql() -> dict[str, str]:
    """All aggregate gold queries as portable SQL (DuckDB here, Spark SQL on Databricks).
    `items_long` must be created first as a view from its own query."""
    return {
        "items_long": _sql_items_long(),
        "agency_engagement": _sql_agency_engagement(),
        "agency_intent": _sql_agency_intent(),
        "unit_summary": _sql_unit_summary(),
        "segment_summary": _sql_segment_summary(),
        "item_scores": _sql_item_scores(),
        "driver_scores": _sql_driver_scores(),
    }


def _add_item_text(df: pd.DataFrame, cb: Codebook) -> pd.DataFrame:
    text = cb.items.set_index("variable")["item_text"]
    df.insert(df.columns.get_loc("variable") + 1, "item_text", df["variable"].map(text))
    return df


def item_dictionary(silver: pd.DataFrame, cb: Codebook) -> pd.DataFrame:
    """Item code, text, index and dimension, with the number who answered (n)."""
    d = cb.items[cb.items["variable"].isin(LIKERT_ITEMS)].copy()
    d["n"] = [int(silver[v.lower()].notna().sum()) for v in d["variable"]]
    return d.reset_index(drop=True)


def suppress_all(tables: dict[str, pd.DataFrame], min_n: int) -> dict[str, pd.DataFrame]:
    """Apply small-group rules to every table (shared with the Databricks check)."""
    tables = {k: _suppress(v, min_n) for k, v in tables.items()}
    if "driver_scores" in tables:
        d = tables["driver_scores"]
        tables["driver_scores"] = d[(d["n_leavers"] >= min_n) & (d["n_stayers"] >= min_n)]
    return {k: v.reset_index(drop=True) for k, v in tables.items()}


def build_gold(silver: pd.DataFrame, cb: Codebook, min_n: int) -> dict[str, pd.DataFrame]:
    """Build all gold tables and apply small-group suppression."""
    con = duckdb.connect()
    con.register("silver", silver)
    queries = gold_sql()
    con.execute(f"CREATE TEMP TABLE items_long AS {queries.pop('items_long')}")
    tables = {name: con.sql(q).df() for name, q in queries.items()}
    for name in ("item_scores", "driver_scores"):
        tables[name] = _add_item_text(tables[name], cb)
    tables["item_dictionary"] = item_dictionary(silver, cb)
    con.close()
    return suppress_all(tables, min_n)
