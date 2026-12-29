"""Run bronze -> silver -> gold with quality checks. Usage: python -m peoplelens.pipeline"""

import time

import pandas as pd

from peoplelens import config
from peoplelens.bronze import build_bronze, raw_shape
from peoplelens.codebook import Codebook, load_codebook
from peoplelens.constants import EXCLUDED_FROM_FEATURES
from peoplelens.eei import compare_with_opm
from peoplelens.gold import build_gold
from peoplelens.quality import check_bronze, check_gold, check_silver
from peoplelens.results import update_results
from peoplelens.silver import build_silver

LEAKAGE_TERMS = ("retire", "leav", "quit", "turnover", "intend", "next year")


def leakage_scan(cb: Codebook) -> list[dict]:
    """List codebook items whose wording mentions leaving or retiring, for manual review."""
    hits = []
    for row in cb.items.itertuples():
        text = row.item_text.lower()
        terms = [t for t in LEAKAGE_TERMS if t in text]
        if terms:
            hits.append({"variable": row.variable, "item_text": row.item_text, "terms": terms})
    return hits


def write_exclusions_report(hits: list[dict], columns: list[str]) -> None:
    """Write reports/feature_exclusions.md from code so it cannot drift from the data."""
    lines = ["# Columns excluded from model features", "", "| Column | Reason |", "|---|---|"]
    lines += [f"| `{c}` | {r} |" for c, r in EXCLUDED_FROM_FEATURES.items()]
    lines += ["", "## Leakage scan of codebook item wording", ""]
    lines += [f"Searched for: {', '.join(LEAKAGE_TERMS)}.", ""]
    for h in hits:
        lines.append(f"- `{h['variable']}` ({', '.join(h['terms'])}): {h['item_text']}")
    if not hits:
        lines.append("- No survey item mentions these terms.")
    retire_cols = [c for c in columns if "RETIR" in c.upper()]
    lines += ["", f"Retirement columns present in the raw file: {retire_cols or 'none'}."]
    (config.REPORTS_DIR / "feature_exclusions.md").write_text("\n".join(lines) + "\n")


def run() -> None:
    t0 = time.time()
    config.REPORTS_DIR.mkdir(exist_ok=True)
    cb = load_codebook(config.CODEBOOK_XLSX)

    print("[bronze] csv -> parquet")
    bronze_path = config.BRONZE_DIR / "fevs_2024.parquet"
    build_bronze(config.RAW_CSV, bronze_path)
    bronze = pd.read_parquet(bronze_path)
    expected_rows, header = raw_shape(config.RAW_CSV)
    bronze_q = check_bronze(bronze, expected_rows, header)

    print("[silver] typing, cleaning, targets")
    silver = build_silver(bronze, cb)
    silver_q = check_silver(silver)
    config.SILVER_DIR.mkdir(parents=True, exist_ok=True)
    silver.to_parquet(config.SILVER_DIR / "fevs_2024.parquet", index=False)

    print("[gold] aggregates")
    gold = build_gold(silver, cb, config.MIN_GROUP_N)
    gold_q = check_gold(gold, config.MIN_GROUP_N)
    config.GOLD_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in gold.items():
        df.to_parquet(config.GOLD_DIR / f"{name}.parquet", index=False)

    print("[eei] compare with OPM published 2024 figures")
    eei = compare_with_opm(silver)
    hits = leakage_scan(cb)
    write_exclusions_report(hits, header)

    target_counts = silver["leaving_reason"].value_counts(dropna=False)
    update_results(
        "data",
        {
            "quality": {"bronze": bronze_q, "silver": silver_q, "gold_rows": gold_q},
            "eei_check": eei,
            "target_counts_unweighted": {str(k): int(v) for k, v in target_counts.items()},
            "min_group_n": config.MIN_GROUP_N,
            "leakage_scan_hits": hits,
        },
    )
    print(f"done in {time.time() - t0:.0f}s; wrote {config.RESULTS_JSON}")


if __name__ == "__main__":
    run()
