"""Governmentwide Employee Engagement Index, compared with OPM's published 2024 figures."""

import duckdb
import pandas as pd

from peoplelens.constants import EEI_SUBINDICES, OPM_PUBLISHED_2024
from peoplelens.gold import engagement_exprs

# OPM publishes whole numbers, so a correct replication should round to the same value.
# We allow up to 1 point before treating it as a real mismatch that must be explained.
MAX_ABS_DIFF = 1.0


class EEIMismatchError(RuntimeError):
    """Raised when our EEI differs from OPM's published figure by more than MAX_ABS_DIFF."""


def governmentwide_eei(silver: pd.DataFrame, weighted: bool = True) -> dict[str, float]:
    """Compute the overall EEI and subindices for all respondents."""
    keys = ["eei", *EEI_SUBINDICES]
    exprs = engagement_exprs("weight" if weighted else "1.0")
    sql = ", ".join(f"{exprs[k]} AS {k}" for k in keys)
    con = duckdb.connect()
    con.register("silver", silver)
    row = con.sql(f"SELECT {sql} FROM silver").fetchall()[0]
    con.close()
    return {k: float(v) for k, v in zip(keys, row, strict=True)}


def compare_with_opm(silver: pd.DataFrame) -> dict:
    """Return ours (weighted and unweighted), OPM's figures, and the differences."""
    ours = governmentwide_eei(silver, weighted=True)
    unweighted = governmentwide_eei(silver, weighted=False)
    rows = {}
    for k, v in ours.items():
        published = OPM_PUBLISHED_2024[k]
        rows[k] = {
            "ours_weighted": round(v, 3),
            "ours_unweighted": round(unweighted[k], 3),
            "opm_published": published,
            "diff_weighted_minus_published": round(v - published, 3),
            "rounds_to_published": round(v) == published,
        }
    worst = max(abs(r["diff_weighted_minus_published"]) for r in rows.values())
    result = {
        "scores": rows,
        "n_respondents": len(silver),
        "opm_published_respondents": OPM_PUBLISHED_2024["respondents"],
        "max_abs_diff": round(worst, 3),
        "tolerance": MAX_ABS_DIFF,
        "source": OPM_PUBLISHED_2024["source"],
    }
    if worst > MAX_ABS_DIFF:
        raise EEIMismatchError(f"EEI differs from OPM by {worst:.2f} points: {rows}")
    return result
