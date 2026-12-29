"""End-to-end Phase 2 on synthetic data, writing only to a temp folder."""

import json

from fixtures.synthetic import make_bronze, make_codebook

from peoplelens import config, ownership, phase2
from peoplelens.silver import build_silver


def test_phase2_runs_on_synthetic(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(config, "RESULTS_JSON", tmp_path / "reports" / "results.json")
    monkeypatch.setattr(ownership, "N_BOOT_CLUSTER", 5)
    monkeypatch.setattr(ownership, "N_BOOT", 5)
    silver = build_silver(make_bronze(n=3000, seed=3), make_codebook())
    phase2.run(silver, n_boot=5, gold_dir=tmp_path)
    res = json.loads((tmp_path / "reports" / "results.json").read_text())
    assert {"models", "drivers", "fairness", "shared_ownership"} <= set(res)
    assert 0 <= res["models"]["any_intent_to_leave"]["lightgbm"]["auc"]["value"] <= 1
    assert (tmp_path / "ownership_gaps.parquet").exists()
