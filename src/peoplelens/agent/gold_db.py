"""Read-only, in-memory DuckDB holding only the gold tables."""

from pathlib import Path

import duckdb
import pandas as pd

from peoplelens import config

GOLD_TABLES = [
    "agency_engagement",
    "agency_intent",
    "unit_summary",
    "segment_summary",
    "item_scores",
    "driver_scores",
    "item_dictionary",
    "model_drivers",
    "ownership_gaps",
]


def connect(gold_dir: Path | None = None) -> duckdb.DuckDBPyConnection:
    """Load gold Parquet into memory, then lock DuckDB so no file or network access remains."""
    gold_dir = gold_dir or config.GOLD_DIR
    con = duckdb.connect()
    for t in GOLD_TABLES:
        path = gold_dir / f"{t}.parquet"
        if path.exists():
            con.register(f"_{t}_df", pd.read_parquet(path))
            con.execute(f"CREATE TABLE {t} AS SELECT * FROM _{t}_df")
            con.unregister(f"_{t}_df")
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")
    return con


def schema(con: duckdb.DuckDBPyConnection) -> dict[str, list[str]]:
    """Table -> column names, for the planner prompt and list_metrics()."""
    rows = con.execute(
        "SELECT table_name, column_name FROM information_schema.columns ORDER BY ALL"
    ).fetchall()
    out: dict[str, list[str]] = {}
    for t, c in rows:
        out.setdefault(t, []).append(c)
    return out
