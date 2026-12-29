"""Phase 2 models: weighted logistic regression (baseline) vs LightGBM.

- Tune on validation only. The test set is scored once, at the end, and each use is logged
  in reports/test_set_log.json so re-use is visible.
- No row-level predictions are written to disk. Models are used only for group-level
  evaluation and drivers; nothing here scores or ranks an individual for a decision.
"""

import json
from datetime import UTC, datetime

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from peoplelens import config
from peoplelens.constants import DEMOGRAPHICS
from peoplelens.features import CATEGORICAL, NUMERIC, SEED, features
from peoplelens.metrics import Scorer, compare, evaluate, poisson_weights

LOGIT_GRID = [0.01, 0.1, 1.0]
LGBM_GRID = [{"num_leaves": nl, "min_child_samples": mcs} for nl in (15, 63) for mcs in (100, 400)]
FAIRNESS_VARS = list(DEMOGRAPHICS.values())
DRIVER_SEGMENTS = ["agency_code", *DEMOGRAPHICS.values()]
MIN_DRIVER_N = 100  # below this, group-level SHAP averages are too noisy to publish
TOP_K = 10


def norm_weights(w: pd.Series) -> np.ndarray:
    """Survey weights rescaled to mean 1 (same relative weights, stable regularisation)."""
    w = w.to_numpy(dtype=float)
    return w / w.mean()


def logistic(c: float) -> Pipeline:
    pre = ColumnTransformer(
        [
            (
                "num",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
                ),
                NUMERIC,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )
    return Pipeline([("pre", pre), ("clf", LogisticRegression(alpha=1.0 / c, max_iter=1000))])


def lgbm(params: dict) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=3000,
        learning_rate=0.05,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=SEED,
        verbose=-1,
        **params,
    )


def val_auc(y: pd.Series, p: np.ndarray, w: pd.Series) -> float:
    s = Scorer(y.to_numpy(), p, w.to_numpy())
    return s.auc(s.w)


def tune(splits: dict, target: str) -> dict:
    """Pick the best logistic C and LightGBM settings by validation AUC."""
    tr, va = splits["train"], splits["val"]
    xtr, xva, ytr, yva = features(tr), features(va), tr[target], va[target]
    wtr, wva = norm_weights(tr.weight), norm_weights(va.weight)
    trials = []
    best_lr, best_lr_auc = None, -1.0
    for c in LOGIT_GRID:
        m = logistic(c).fit(xtr, ytr, clf__sample_weight=wtr)
        auc = val_auc(yva, m.predict_proba(xva)[:, 1], va.weight)
        trials.append({"model": "logistic", "C": c, "val_auc": auc})
        print(f"  logistic C={c}: val AUC {auc:.4f}")
        if auc > best_lr_auc:
            best_lr, best_lr_auc = m, auc
    best_gb, best_gb_auc = None, -1.0
    for params in LGBM_GRID:
        m = lgbm(params).fit(
            xtr,
            ytr,
            sample_weight=wtr,
            eval_X=(xva,),
            eval_y=(yva,),
            eval_sample_weight=[wva],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        auc = val_auc(yva, m.predict_proba(xva)[:, 1], va.weight)
        trials.append(
            {"model": "lightgbm", **params, "best_iter": m.best_iteration_, "val_auc": auc}
        )
        print(f"  lightgbm {params} iters={m.best_iteration_}: val AUC {auc:.4f}")
        if auc > best_gb_auc:
            best_gb, best_gb_auc = m, auc
    return {"logistic": best_lr, "lightgbm": best_gb, "trials": trials}


def linear_contributions(model: Pipeline, x: pd.DataFrame) -> pd.DataFrame:
    """Exact SHAP values of a linear model on the log-odds scale: coef * (x - mean(x)),
    summed over the columns that came from the same original feature."""
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    xt = pre.transform(x)
    names = pre.get_feature_names_out()
    contrib = (xt - xt.mean(axis=0)) * clf.coef_[0]
    owner = [_original_feature(n) for n in names]
    return pd.DataFrame(contrib, columns=owner).T.groupby(level=0).sum().T


def _original_feature(name: str) -> str:
    block, col = name.split("__", 1)
    if block == "num":
        return col.removeprefix("missingindicator_")
    return next(c for c in CATEGORICAL if col.startswith(f"{c}_"))


def logistic_signs(model: Pipeline) -> dict[str, float]:
    """Coefficient on each standardised item value (direction of the linear association)."""
    names = model.named_steps["pre"].get_feature_names_out()
    coef = model.named_steps["clf"].coef_[0]
    return {
        n.removeprefix("num__"): float(c)
        for n, c in zip(names, coef, strict=True)
        if n.startswith("num__") and "missingindicator" not in n
    }


def tree_shap(model: lgb.LGBMClassifier, x: pd.DataFrame) -> pd.DataFrame:
    """TreeSHAP values (log-odds) via LightGBM's built-in implementation."""
    contrib = model.booster_.predict(x, pred_contrib=True)
    return pd.DataFrame(contrib[:, :-1], columns=x.columns, index=x.index)


def check_against_shap_library(model: lgb.LGBMClassifier, x: pd.DataFrame) -> float:
    """Max absolute difference between LightGBM's TreeSHAP and the shap package on 300 rows."""
    import shap

    sample = x.iloc[:300]
    ours = tree_shap(model, sample).to_numpy()
    theirs = shap.TreeExplainer(model).shap_values(sample)
    theirs = theirs[1] if isinstance(theirs, list) else theirs
    return float(np.abs(ours - theirs).max())


def importance(contrib: pd.DataFrame, w: np.ndarray) -> pd.Series:
    """Weighted mean absolute contribution per feature, largest first."""
    return (contrib.abs().mul(w, axis=0).sum() / w.sum()).sort_values(ascending=False)


def shap_direction(shap_vals: pd.DataFrame, x: pd.DataFrame) -> dict[str, float]:
    """Spearman correlation of an item's answer with its SHAP value (sign = direction)."""
    out = {}
    for c in NUMERIC:
        ok = x[c].notna()
        if ok.sum() > 50 and x.loc[ok, c].nunique() > 1:
            out[c] = float(spearmanr(x.loc[ok, c], shap_vals.loc[ok, c]).statistic)
    return out


def compare_drivers(shap_imp, lin_imp, shap_dir, lin_sign, item_text) -> dict:
    """Where do SHAP (LightGBM) and logistic coefficients agree or disagree?"""
    feats = shap_imp.index
    r_shap = shap_imp.rank(ascending=False)
    r_lin = lin_imp.reindex(feats).rank(ascending=False)
    rho = float(spearmanr(shap_imp, lin_imp.reindex(feats)).statistic)
    top_shap, top_lin = set(shap_imp.index[:TOP_K]), set(lin_imp.index[:TOP_K])
    disagreements = []
    for f in feats:
        reasons = []
        if (r_shap[f] <= TOP_K and r_lin[f] > 2 * TOP_K) or (
            r_lin[f] <= TOP_K and r_shap[f] > 2 * TOP_K
        ):
            reasons.append("top-10 in one method but outside top-20 in the other")
        both = f in shap_dir and f in lin_sign and min(r_shap[f], r_lin[f]) <= 2 * TOP_K
        if both and np.sign(shap_dir[f]) != np.sign(lin_sign[f]):
            reasons.append("opposite direction")
        if reasons:
            disagreements.append(
                {
                    "feature": f,
                    "item_text": item_text.get(f, f),
                    "rank_shap": int(r_shap[f]),
                    "rank_logistic": int(r_lin[f]),
                    "reasons": reasons,
                }
            )
    table = [
        {
            "feature": f,
            "item_text": item_text.get(f, f),
            "rank_shap": int(r_shap[f]),
            "rank_logistic": int(r_lin[f]),
            "mean_abs_shap": float(shap_imp[f]),
            "mean_abs_linear": float(lin_imp[f]),
            "shap_direction": shap_dir.get(f),
            "logistic_coef": lin_sign.get(f),
        }
        for f in feats[: 2 * TOP_K]
    ]
    return {
        "spearman_rank_corr": rho,
        "top10_overlap": len(top_shap & top_lin),
        "top20": table,
        "disagreements": disagreements,
    }


def group_drivers(shap_vals, test, w, shap_dir, item_text) -> pd.DataFrame:
    """Top drivers (mean |SHAP|) overall and within each agency / demographic group."""
    rows = []
    segs = [("all", pd.Series("All respondents", index=test.index))]
    segs += [(s, test[s].astype(str)) for s in DRIVER_SEGMENTS]
    for seg_type, values in segs:
        for value, idx in values.groupby(values).groups.items():
            if len(idx) < MIN_DRIVER_N:
                continue
            pos = test.index.get_indexer(idx)
            imp = importance(shap_vals.iloc[pos], w[pos])
            for rank, (feat, val) in enumerate(imp.iloc[:TOP_K].items(), start=1):
                d = shap_dir.get(feat)
                rows.append(
                    {
                        "segment_type": seg_type,
                        "segment_value": value,
                        "rank": rank,
                        "feature": feat,
                        "item_text": item_text.get(feat, feat),
                        "mean_abs_shap": float(val),
                        "direction": None
                        if d is None
                        else (
                            "more positive answers go with LOWER intent to leave"
                            if d < 0
                            else "more positive answers go with HIGHER intent to leave"
                        ),
                        "n": len(idx),
                    }
                )
    return pd.DataFrame(rows)


def fairness(
    test: pd.DataFrame, preds: dict[str, np.ndarray], target: str, n_boot: int = 500
) -> list[dict]:
    """AUC and calibration by demographic group, with bootstrap CIs and max-min gaps."""
    y, w = test[target].to_numpy(), test.weight.to_numpy(dtype=float)
    out = []
    for model, p in preds.items():
        for var in FAIRNESS_VARS:
            levels = test[var].astype(str).to_numpy()
            groups = {lv: np.flatnonzero(levels == lv) for lv in np.unique(levels)}
            groups = {k: v for k, v in groups.items() if len(v) >= config.MIN_GROUP_N}
            scorers = {k: Scorer(y[v], p[v], w[v]) for k, v in groups.items()}
            point = {
                k: (s.auc(s.w), s.calibration_in_the_large(s.w), s.ece(s.w))
                for k, s in scorers.items()
            }
            draws = []
            for pw in poisson_weights(len(y), n_boot, SEED):
                draws.append(
                    {
                        k: (
                            s.auc(s.w * pw[groups[k]]),
                            s.calibration_in_the_large(s.w * pw[groups[k]]),
                        )
                        for k, s in scorers.items()
                    }
                )
            auc_gap = [max(v[0] for v in d.values()) - min(v[0] for v in d.values()) for d in draws]
            levels_out = []
            for k, s in scorers.items():
                a = np.array([d[k][0] for d in draws])
                c = np.array([d[k][1] for d in draws])
                levels_out.append(
                    {
                        "group": k,
                        "n": len(groups[k]),
                        "observed_pct": float(100 * (s.w * s.y).sum() / s.w.sum()),
                        "mean_predicted_pct": float(100 * (s.w * s.p).sum() / s.w.sum()),
                        "auc": point[k][0],
                        "auc_ci95": np.percentile(a, [2.5, 97.5]).tolist(),
                        "calibration_gap_pts": point[k][1],
                        "calibration_gap_ci95": np.percentile(c, [2.5, 97.5]).tolist(),
                        "ece": point[k][2],
                    }
                )
            aucs = [v[0] for v in point.values()]
            out.append(
                {
                    "model": model,
                    "variable": var,
                    "levels": levels_out,
                    "auc_gap_max_minus_min": float(max(aucs) - min(aucs)),
                    "auc_gap_ci95": np.percentile(auc_gap, [2.5, 97.5]).tolist(),
                }
            )
    return out


def log_test_use(note: str) -> int:
    """Append to the test-set log and return how many times the test set has been used."""
    path = config.REPORTS_DIR / "test_set_log.json"
    log = json.loads(path.read_text()) if path.exists() else []
    log.append({"at": datetime.now(UTC).isoformat(timespec="seconds"), "note": note})
    path.write_text(json.dumps(log, indent=2) + "\n")
    return len(log)


def final_evaluation(splits: dict, tuned: dict, target: str, n_boot: int) -> dict:
    """Score the untouched test set once: metrics with CIs and a paired model comparison."""
    te = splits["test"]
    x, y, w = features(te), te[target].to_numpy(), te.weight.to_numpy(dtype=float)
    preds = {m: tuned[m].predict_proba(x)[:, 1] for m in ("logistic", "lightgbm")}
    out = {m: evaluate(y, p, w, n_boot=n_boot, seed=SEED) for m, p in preds.items()}
    for m, p in preds.items():
        out[m]["calibration_table"] = Scorer(y, p, w).calibration_table()
    out["lightgbm_minus_logistic"] = compare(
        y, preds["lightgbm"], preds["logistic"], w, n_boot=n_boot, seed=SEED
    )
    out["prevalence_pct"] = float(100 * (w * y).sum() / w.sum())
    return out | {"_preds": preds}


def verdict(diff: dict) -> str:
    """Plain-language comparison of LightGBM vs logistic AUC, decided by fixed rules."""
    d, (lo, hi) = diff["auc"]["value"], diff["auc"]["ci95"]
    if lo <= 0 <= hi:
        return f"No clear difference: LightGBM - logistic AUC = {d:.4f} (CI includes 0)."
    if d < 0.01:
        return (
            f"LightGBM beats logistic regression by only {d:.4f} AUC. The gain is real "
            "but too small to matter in practice."
        )
    return f"LightGBM beats logistic regression by {d:.4f} AUC."
