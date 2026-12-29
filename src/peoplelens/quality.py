"""Data-quality checks. Any failed check raises DataQualityError and stops the pipeline."""

import pandas as pd

from peoplelens.constants import CONSTRUCTS, EEI_SUBINDICES, LIKERT_ITEMS, MULTI_SELECT_ITEMS

MAX_MISSING_SHARE = 0.35  # highest observed in 2024 is DSEX at ~22%
MAX_TARGET_MISSING_SHARE = 0.10
MAX_DUPLICATE_ROW_SHARE = 0.001  # identical answers on every column except the ID
INDEX_COLS = {"eei", *EEI_SUBINDICES}


class DataQualityError(RuntimeError):
    """Raised when a data-quality check fails."""


def _fail_if(failures: list[str], stage: str) -> None:
    if failures:
        raise DataQualityError(f"{stage} checks failed:\n- " + "\n- ".join(failures))


def check_bronze(bronze: pd.DataFrame, expected_rows: int, expected_cols: list[str]) -> dict:
    """Bronze must have the same rows and columns as the raw CSV."""
    failures = []
    if len(bronze) != expected_rows:
        failures.append(f"row count {len(bronze)} != raw CSV data lines {expected_rows}")
    if list(bronze.columns) != expected_cols:
        failures.append("column list differs from raw CSV header")
    _fail_if(failures, "Bronze")
    return {"rows": len(bronze), "columns": len(bronze.columns)}


def check_silver(silver: pd.DataFrame) -> dict:
    """Ranges, missing share, duplicates and weights on the cleaned table."""
    failures: list[str] = []
    n = len(silver)

    if silver["respondent_id"].duplicated().any():
        failures.append("duplicate respondent_id values")
    dup_rows = int(silver.drop(columns="respondent_id").duplicated().sum())
    if dup_rows / n > MAX_DUPLICATE_ROW_SHARE:
        failures.append(f"{dup_rows} duplicate rows exceeds {MAX_DUPLICATE_ROW_SHARE:.1%}")

    if not (silver["weight"] > 0).all() or silver["weight"].isna().any():
        failures.append("weights must be present and > 0")

    likert = [c.lower() for c in LIKERT_ITEMS]
    bad_likert = [c for c in likert if not silver[c].dropna().between(1, 5).all()]
    if bad_likert:
        failures.append(f"Likert values outside 1-5 in {bad_likert}")
    multi = [c.lower() for c in MULTI_SELECT_ITEMS]
    bad_multi = [c for c in multi if not silver[c].dropna().isin([0, 1]).all()]
    if bad_multi:
        failures.append(f"multi-select values outside 0/1 in {bad_multi}")
    for target in ("any_intent_to_leave", "leave_government"):
        if not silver[target].dropna().isin([0, 1]).all():
            failures.append(f"{target} has values other than 0/1")
    for c in CONSTRUCTS:
        if not silver[f"{c}_score"].dropna().between(1, 5).all():
            failures.append(f"{c}_score outside 1-5")
    if silver["agency_name"].isna().any() or silver["level1_name"].isna().any():
        failures.append("agency or level1 code not found in codebook")

    missing = silver.isna().mean()
    target_missing = float(missing["any_intent_to_leave"])
    if target_missing > MAX_TARGET_MISSING_SHARE:
        failures.append(f"target missing share {target_missing:.1%} too high")
    too_missing = missing[missing > MAX_MISSING_SHARE]
    if len(too_missing):
        shares = too_missing.round(3).to_dict()
        failures.append(f"missing share > {MAX_MISSING_SHARE:.0%}: {shares}")

    _fail_if(failures, "Silver")
    return {
        "rows": n,
        "duplicate_rows_excluding_id": dup_rows,
        "weight_min": round(float(silver["weight"].min()), 4),
        "weight_max": round(float(silver["weight"].max()), 4),
        "weight_sum": round(float(silver["weight"].sum()), 1),
        "target_missing_share": round(target_missing, 4),
        "max_missing_column": str(missing.idxmax()),
        "max_missing_share": round(float(missing.max()), 4),
    }


def check_gold(tables: dict[str, pd.DataFrame], min_n: int) -> dict:
    """Every gold row must carry n >= min_n, and percentages must lie in 0-100."""
    failures = []
    for name, df in tables.items():
        if "n" not in df.columns:
            failures.append(f"{name} has no n column")
            continue
        if (df["n"] < min_n).any():
            failures.append(f"{name} has rows with n < {min_n}")
        pct_cols = [c for c in df.columns if c.startswith("pct_") or c in INDEX_COLS]
        for c in pct_cols:
            if not df[c].dropna().between(0, 100).all():
                failures.append(f"{name}.{c} outside 0-100")
    _fail_if(failures, "Gold")
    return {name: len(df) for name, df in tables.items()}
