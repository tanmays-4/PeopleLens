"""Bronze: the raw CSV as Parquet, every column kept as text, nothing changed."""

import csv
from pathlib import Path

import duckdb


def raw_shape(csv_path: Path) -> tuple[int, list[str]]:
    """Count data lines and read the header straight from the file (independent of DuckDB)."""
    with csv_path.open(newline="") as f:
        header = next(csv.reader(f))
    with csv_path.open("rb") as f:
        lines = sum(chunk.count(b"\n") for chunk in iter(lambda: f.read(1 << 20), b""))
    return lines - 1, header


def build_bronze(csv_path: Path, out_path: Path) -> None:
    """Copy the CSV to Parquet with all columns as VARCHAR so nothing is reinterpreted."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duckdb.sql(
        f"""
        COPY (SELECT * FROM read_csv('{csv_path}', header = true, all_varchar = true))
        TO '{out_path}' (FORMAT parquet)
        """
    )
