"""Compare gold tables exported from Databricks with the local gold Parquet.

Usage: python scripts/compare_databricks.py data/databricks_export
Writes the result to reports/results.json under `databricks_check`.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from peoplelens import config
from peoplelens.results import update_results

KEYS = {
    "agency_engagement": ["agency_code"],
    "agency_intent": ["agency_code"],
    "unit_summary": ["level1_code"],
    "segment_summary": ["agency_code", "segment_type", "segment_value"],
    "item_scores": ["agency_code", "variable"],
    "driver_scores": ["agency_code", "variable"],
}


def compare(name: str, local: pd.DataFrame, remote: pd.DataFrame) -> dict:
    keys = KEYS[name]
    m = local.merge(remote, on=keys, how="outer", suffixes=("_local", "_db"), indicator=True)
    only = int((m["_merge"] != "both").sum())
    both = m[m["_merge"] == "both"]
    diffs = {}
    for c in local.columns:
        if c in keys or not pd.api.types.is_numeric_dtype(local[c]):
            continue
        a, b = both[f"{c}_local"].astype(float), both[f"{c}_db"].astype(float)
        d = np.nanmax(np.abs(a - b)) if len(both) else 0.0
        diffs[c] = float(d)
    worst = max(diffs.values()) if diffs else 0.0
    return {
        "rows_local": len(local),
        "rows_databricks": len(remote),
        "rows_unmatched": only,
        "max_abs_diff": worst,
        "match": only == 0 and worst < 1e-6,
    }


def main(export_dir: Path) -> None:
    out = {}
    for name in KEYS:
        local = pd.read_parquet(config.GOLD_DIR / f"{name}.parquet")
        local = local.drop(columns=[c for c in ("item_text",) if c in local.columns])
        remote = pd.read_csv(export_dir / f"{name}.csv")
        remote = remote.drop(columns=[c for c in ("item_text",) if c in remote.columns])
        out[name] = compare(name, local, remote)
        print(name, out[name])
    update_results(
        "databricks_check", {"tables": out, "all_match": all(v["match"] for v in out.values())}
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
