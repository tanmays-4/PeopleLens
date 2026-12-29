"""Run all Phase 2 analysis. Usage: python -m peoplelens.phase2

Writes reports/results.json sections `models`, `drivers`, `fairness`, `shared_ownership`,
and gold tables `model_drivers` and `ownership_gaps`. Logs runs to MLflow (mlruns/).
"""

import argparse
import time

import mlflow
import numpy as np
import pandas as pd

from peoplelens import config
from peoplelens.features import SEED, TARGETS, features, model_frame, split
from peoplelens.models import (
    check_against_shap_library,
    compare_drivers,
    fairness,
    final_evaluation,
    group_drivers,
    importance,
    linear_contributions,
    log_test_use,
    logistic_signs,
    shap_direction,
    tree_shap,
    tune,
    verdict,
)
from peoplelens.ownership import run_analysis
from peoplelens.results import update_results


def _flat(prefix: str, ev: dict) -> dict[str, float]:
    return {
        f"{prefix}_{m}": v["value"] for m, v in ev.items() if isinstance(v, dict) and "value" in v
    }


def _clean(obj):
    """Make numpy types JSON-friendly and round floats."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.floating | float):
        return None if np.isnan(obj) else round(float(obj), 5)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def run(
    silver: pd.DataFrame, n_boot: int, gold_dir=config.GOLD_DIR, item_text: dict | None = None
) -> None:
    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.ROOT / "mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{config.ROOT / 'mlruns' / 'mlflow.db'}")
    mlflow.set_experiment("peoplelens")
    item_text = item_text or {}

    df = model_frame(silver)
    splits = split(df)
    sizes = {k: len(v) for k, v in splits.items()}
    print("split sizes", sizes)

    models_out, fairness_out, drivers_out = {"split_sizes": sizes, "seed": SEED}, {}, {}
    for target in TARGETS:
        print(f"[tune] {target}")
        with mlflow.start_run(run_name=f"tune_{target}"):
            tuned = tune(splits, target)
            for i, t in enumerate(tuned["trials"]):
                mlflow.log_metric(f"val_auc_trial_{i}", t["val_auc"])
            mlflow.log_dict({"trials": tuned["trials"]}, "trials.json")

        print(f"[test] {target}: scoring the test set once")
        with mlflow.start_run(run_name=f"test_{target}"):
            ev = final_evaluation(splits, tuned, target, n_boot)
            uses = log_test_use(f"final evaluation for {target}")
            for m in ("logistic", "lightgbm"):
                mlflow.log_metrics(_flat(f"test_{m}", ev[m]))
            best = [t for t in tuned["trials"] if t["model"] == "lightgbm"]
            mlflow.log_params(
                {
                    "best_alpha": tuned["logistic"].named_steps["clf"].alpha,
                    "lgbm_best": str(max(best, key=lambda t: t["val_auc"])),
                }
            )
        models_out[target] = ev | {
            "trials": tuned["trials"],
            "verdict": verdict(ev["lightgbm_minus_logistic"]),
            "test_set_uses_logged": uses,
        }

        if target == "any_intent_to_leave":
            te = splits["test"]
            x, w = features(te), te.weight.to_numpy(dtype=float)
            print("[drivers] SHAP and logistic contributions")
            shap_vals = tree_shap(tuned["lightgbm"], x)
            lin = linear_contributions(tuned["logistic"], x)
            s_dir = shap_direction(shap_vals, x)
            drivers_out = compare_drivers(
                importance(shap_vals, w),
                importance(lin, w),
                s_dir,
                logistic_signs(tuned["logistic"]),
                item_text,
            )
            drivers_out["shap_library_max_abs_diff"] = check_against_shap_library(
                tuned["lightgbm"], x
            )
            gd = group_drivers(shap_vals, te, w, s_dir, item_text)
            gd.to_parquet(gold_dir / "model_drivers.parquet", index=False)
            print("[fairness]")
            fairness_out = fairness(te, ev["_preds"], target, n_boot=min(n_boot, 500))

    print("[ownership] autonomy / voice / coaching")
    with mlflow.start_run(run_name="shared_ownership"):
        own, table = run_analysis(silver)
        for r in own["headline"]:
            mlflow.log_metric(f"adj_gap_{r['construct']}_{r['target']}", r["adj_gap_pts"])
    table.to_parquet(gold_dir / "ownership_gaps.parquet", index=False)

    update_results("models", _clean(models_out))
    update_results("drivers", _clean(drivers_out))
    update_results("fairness", _clean({"by_group": fairness_out}))
    update_results("shared_ownership", _clean(own))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    from peoplelens.codebook import load_codebook

    t0 = time.time()
    silver = pd.read_parquet(config.SILVER_DIR / "fevs_2024.parquet")
    cb = load_codebook(config.CODEBOOK_XLSX)
    item_text = {v.lower(): t for v, t in zip(cb.items.variable, cb.items.item_text, strict=True)}
    run(silver, args.n_boot, item_text=item_text)
    print(f"phase 2 done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
