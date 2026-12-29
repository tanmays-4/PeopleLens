"""Paths and settings. Values can be overridden in `.env`."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def _path(env_var: str, default: str) -> Path:
    """Resolve a path from an env var, relative to the repo root."""
    p = Path(os.getenv(env_var, default))
    return p if p.is_absolute() else ROOT / p


RAW_CSV = _path("FEVS_RAW_CSV", "data/raw/2024_OPM_FEVS_PRDF_rv20261007.csv")
CODEBOOK_XLSX = _path("FEVS_CODEBOOK", "data/raw/2024_OPM_FEVS_PRDF_Codebook.xlsx")

DATA_DIR = ROOT / "data"
BRONZE_DIR = DATA_DIR / "bronze"
SILVER_DIR = DATA_DIR / "silver"
GOLD_DIR = DATA_DIR / "gold"
REPORTS_DIR = ROOT / "reports"
RESULTS_JSON = REPORTS_DIR / "results.json"

# Groups with fewer respondents than this are never published.
MIN_GROUP_N = 10
