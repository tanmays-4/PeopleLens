"""Privacy rules enforced in code on every tool result, before the LLM sees it.

1. Small groups: any row where a count column (n, n_low, n_intent, ...) is below 10 is hidden.
2. Metrics need counts: a result with metric columns but no count column is refused, so the
   size of every group shown is known and checkable.
3. Differencing: a session ledger remembers every group shown. If a parent group's n minus
   the n of the child groups shown so far leaves a remainder between 1 and 9, that remainder
   is a small group someone could work out by subtraction, so the new row is hidden too.
   Parent/child structure: agency 'ALL' > agency; segment 'all' > segment values of the same
   type in the same agency; agency > its level1 units; item 'ALL' > item in each agency.
"""

from dataclasses import dataclass, field

import pandas as pd

from peoplelens.config import MIN_GROUP_N

COUNT_COLS = ("n", "n_low", "n_high", "n_intent", "n_leavers", "n_stayers")
METRIC_PREFIXES = (
    "pct_",
    "eei",
    "leaders_lead",
    "supervisors",
    "intrinsic",
    "gap",
    "raw_gap",
    "adj_gap",
    "mean_abs_shap",
)


class PrivacyError(ValueError):
    """Raised when a result cannot be shown safely."""


def count_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c in COUNT_COLS]


def metric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(METRIC_PREFIXES)]


def hide_small_groups(df: pd.DataFrame, min_n: int = MIN_GROUP_N) -> tuple[pd.DataFrame, int]:
    """Drop rows where any count column is below min_n. Returns (kept rows, number hidden)."""
    counts = count_columns(df)
    if metric_columns(df) and not counts:
        raise PrivacyError("results that show a metric must also include its count column n")
    if not counts:
        return df, 0
    small = (df[counts].fillna(0) < min_n).any(axis=1)
    return df[~small].reset_index(drop=True), int(small.sum())


def _key(row: pd.Series) -> tuple | None:
    """Identify the group a result row describes, and its parent group."""
    agency = row.get("agency_code")
    if "level1_code" in row and pd.notna(row.get("level1_code")):
        return ("unit", agency), row["level1_code"]
    if "variable" in row and pd.notna(row.get("variable")):
        return None if agency in (None, "ALL") else (("item", row["variable"]), agency)
    if "segment_type" in row and pd.notna(row.get("segment_type")):
        if row["segment_type"] == "all":
            return ("agency", "ALL"), agency
        return ("segment", agency, row["segment_type"]), row["segment_value"]
    if agency is not None and pd.notna(agency) and agency != "ALL":
        return ("agency", "ALL"), agency
    return None


@dataclass
class DisclosureLedger:
    """Remembers group sizes shown in this session to block differencing."""

    parent_n: dict[tuple, int] = field(default_factory=dict)
    shown: dict[tuple, dict] = field(default_factory=dict)  # parent -> {child: n}
    min_n: int = MIN_GROUP_N

    def set_parents(self, totals: dict[tuple, int]) -> None:
        """Parent sizes are public (anyone can query them), so load them up front."""
        self.parent_n.update(totals)

    def _remainder(self, parent: tuple, children: dict) -> int | None:
        total = self.parent_n.get(parent)
        return None if total is None else total - sum(children.values())

    def filter(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """Hide rows that would let a small group be worked out by subtraction."""
        if "n" not in df.columns or df.empty:
            return df, 0
        keep, hidden = [], 0
        for _, row in df.iterrows():
            key = _key(row)
            if key is None:
                keep.append(True)
                continue
            parent, child = key
            children = dict(self.shown.get(parent, {}))
            children[child] = int(row["n"])
            rem = self._remainder(parent, children)
            if rem is not None and 0 < rem < self.min_n:
                keep.append(False)
                hidden += 1
                continue
            self.shown.setdefault(parent, {})[child] = int(row["n"])
            keep.append(True)
        return df[keep].reset_index(drop=True), hidden


def parent_totals(con) -> dict[tuple, int]:
    """Public parent sizes from the gold tables, used by the differencing check."""
    totals: dict[tuple, int] = {}
    seg = con.execute(
        "SELECT agency_code, n FROM segment_summary WHERE segment_type = 'all'"
    ).fetchall()
    by_agency = dict(seg)
    totals[("agency", "ALL")] = by_agency.get("ALL", 0)
    types = con.execute(
        "SELECT DISTINCT segment_type FROM segment_summary WHERE segment_type <> 'all'"
    ).fetchall()
    for agency, n in by_agency.items():
        for (t,) in types:
            totals[("segment", agency, t)] = n
        totals[("unit", agency)] = n
    items = con.execute("SELECT variable, n FROM item_scores WHERE agency_code = 'ALL'")
    for variable, n in items.fetchall():
        totals[("item", variable)] = n
    return totals
