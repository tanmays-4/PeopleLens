"""Read and update reports/results.json, the single source for every reported number."""

import json
from datetime import UTC, datetime
from pathlib import Path

from peoplelens import config


def load_results(path: Path | None = None) -> dict:
    path = path or config.RESULTS_JSON
    return json.loads(path.read_text()) if path.exists() else {}


def update_results(section: str, payload: dict, path: Path | None = None) -> None:
    """Replace one top-level section, keeping the others."""
    path = path or config.RESULTS_JSON
    data = load_results(path)
    data[section] = {"generated_at": datetime.now(UTC).isoformat(timespec="seconds"), **payload}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n")
