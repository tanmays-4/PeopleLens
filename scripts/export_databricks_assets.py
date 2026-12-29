"""Write the two small files the Databricks notebooks need (upload both to the volume):

- databricks/assets/codebook_labels.json: code -> label maps and item lists (codebook metadata,
  no respondent data)
- databricks/assets/gold_queries.json: the gold SQL from gold.py, transpiled DuckDB -> Databricks
"""

import json

import sqlglot

from peoplelens import config
from peoplelens.codebook import load_codebook
from peoplelens.constants import (
    CONSTRUCTS,
    DEMOGRAPHICS,
    LIKERT_ITEMS,
    MULTI_SELECT_ITEMS,
    TARGET_RAW,
)
from peoplelens.gold import gold_sql

OUT = config.ROOT / "databricks" / "assets"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cb = load_codebook(config.CODEBOOK_XLSX)
    meta = {
        "agencies": cb.agencies,
        "level1": cb.level1,
        "labels": {k: cb.value_labels[k] for k in ["Q91", TARGET_RAW, *DEMOGRAPHICS]},
        "demographics": DEMOGRAPHICS,
        "likert_items": LIKERT_ITEMS,
        "multi_select_items": MULTI_SELECT_ITEMS,
        "constructs": CONSTRUCTS,
    }
    (OUT / "codebook_labels.json").write_text(json.dumps(meta, indent=1))
    queries = {
        k: sqlglot.transpile(v, read="duckdb", write="databricks")[0] for k, v in gold_sql().items()
    }
    (OUT / "gold_queries.json").write_text(json.dumps(queries, indent=1))
    print(f"wrote {OUT}/codebook_labels.json and gold_queries.json ({len(queries)} queries)")


if __name__ == "__main__":
    main()
