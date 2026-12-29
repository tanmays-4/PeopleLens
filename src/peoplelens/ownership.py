"""Shared-ownership analysis: do people with more autonomy, voice and coaching report less
intent to leave, and does that hold in every group? Associations only, not causes.

Method
- Bands (low < 3, mid 3-4, high >= 4 on the 1-5 score) were fixed in constants.py before
  any outcome was looked at.
- Raw gap = weighted intent rate (low) - weighted intent rate (high), in percentage points.
- Adjusted gap = direct standardisation: compare low vs high within each cell of
  agency x tenure x age group x supervisor status (missing = "Not reported"), then average
  the within-cell gaps using the weight of everyone in the cell. Cells with no low or no high
  scorers are dropped; `coverage` reports the share of weight kept.
- 95% CIs: Poisson bootstrap (500 replicates) on respondents; a level1-unit cluster
  bootstrap is reported for the headline gaps as a check.
- Heterogeneity: for each grouping variable, a Wald test that the adjusted gap is equal in
  all levels, using the joint bootstrap covariance; Holm correction across all tests.
"""

import numpy as np
import pandas as pd
from scipy import stats

from peoplelens.constants import CONSTRUCTS, DEMOGRAPHICS
from peoplelens.features import NOT_REPORTED

ADJUST_FOR = ["agency_code", "federal_tenure", "age_group", "supervisor_status"]
GROUP_VARS = [*DEMOGRAPHICS.values(), "telework", "agency_code"]
N_BOOT = 500
N_BOOT_CLUSTER = 500
SEED = 7
MIN_N = 10


def cronbach_alpha(items: pd.DataFrame) -> tuple[float, int]:
    """Cronbach's alpha on respondents who answered every item."""
    x = items.dropna().astype(float)
    k = x.shape[1]
    alpha = k / (k - 1) * (1 - x.var(ddof=1).sum() / x.sum(axis=1).var(ddof=1))
    return float(alpha), len(x)


def prepare(silver: pd.DataFrame) -> pd.DataFrame:
    """Respondents who answered the leaving question, with covariates and cell ids."""
    df = silver.dropna(subset=["any_intent_to_leave"]).reset_index(drop=True)
    for c in {*ADJUST_FOR, *GROUP_VARS}:
        df[c] = df[c].astype("object").fillna(NOT_REPORTED)
    df["cell"] = df.groupby(ADJUST_FOR, sort=False).ngroup()
    df["cluster"] = pd.factorize(df["level1_code"])[0]
    return df


class GapEstimator:
    """Raw and standardised low-vs-high gaps for one construct, target and grouping.

    Each row gets bin indices once; every bootstrap replicate is then three bincounts.
    Rows that do not count (wrong band, outcome 0 for the numerator) go to a dump bin.
    """

    def __init__(self, df: pd.DataFrame, construct: str, target: str, group: str | None):
        band = df[f"{construct}_band"].astype(object).fillna("").to_numpy()
        g = df[group] if group else pd.Series("All respondents", index=df.index)
        g_idx, self.levels = pd.factorize(g.astype(str), sort=True)
        self.n_cells = int(df["cell"].max()) + 1
        n_lev = len(self.levels)
        self.size = n_lev * self.n_cells
        has_band = band != ""
        lh = np.where(band == "low", 0, np.where(band == "high", 1, -1))
        pop = g_idx * self.n_cells + df["cell"].to_numpy()
        self.pop_key = np.where(has_band, pop, self.size)  # dump bin = size
        lh_ok = lh >= 0
        dump2 = self.size * 2
        self.den_key = np.where(lh_ok, pop * 2 + lh, dump2)
        y = df[target].to_numpy(dtype=float)
        self.num_key = np.where(lh_ok & (y == 1), pop * 2 + lh, dump2)
        self.n_low = np.bincount(g_idx[lh == 0], minlength=n_lev)
        self.n_high = np.bincount(g_idx[lh == 1], minlength=n_lev)

    def estimate(self, w: np.ndarray) -> np.ndarray:
        """Return array [level, (raw_gap, adj_gap, coverage)] for given row weights."""
        shape = (-1, self.n_cells, 2)
        den = np.bincount(self.den_key, w, self.size * 2 + 1)[:-1].reshape(shape)
        num = np.bincount(self.num_key, w, self.size * 2 + 1)[:-1].reshape(shape)
        pop = np.bincount(self.pop_key, w, self.size + 1)[:-1].reshape(-1, self.n_cells)
        with np.errstate(invalid="ignore", divide="ignore"):
            raw = num.sum(1) / den.sum(1)  # [level, band]
            valid = (den > 0).all(axis=2)
            rate = num / den
            within = np.where(valid, rate[..., 0] - rate[..., 1], 0.0)
            kept = (pop * valid).sum(1)
            adj = (pop * within).sum(1) / kept
            coverage = kept / pop.sum(1)
        return np.stack([100 * (raw[:, 0] - raw[:, 1]), 100 * adj, coverage], axis=1)


def _bootstrap(estimators: dict, base_w: np.ndarray, n_boot: int, seed: int, clusters=None) -> dict:
    """Run all estimators on the same replicate weights (keeps their joint distribution)."""
    rng = np.random.default_rng(seed)
    out = {k: [] for k in estimators}
    for _ in range(n_boot):
        if clusters is None:
            mult = rng.poisson(1.0, len(base_w)).astype(float)
        else:
            mult = rng.poisson(1.0, clusters.max() + 1).astype(float)[clusters]
        for k, est in estimators.items():
            out[k].append(est.estimate(base_w * mult))
    return {k: np.array(v) for k, v in out.items()}


def wald_equal(gaps: np.ndarray, draws: np.ndarray) -> tuple[float, int]:
    """Wald test that all level gaps are equal, using bootstrap covariance."""
    ok = ~np.isnan(gaps) & ~np.isnan(draws).any(axis=0)
    g, d = gaps[ok], draws[:, ok]
    if len(g) < 2:
        return float("nan"), 0
    contrast = g[1:] - g[0]
    cov = np.cov((d[:, 1:] - d[:, [0]]).T).reshape(len(g) - 1, len(g) - 1)
    stat = float(contrast @ np.linalg.pinv(cov) @ contrast)
    df = len(g) - 1
    return float(stats.chi2.sf(stat, df)), df


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def band_rates(df: pd.DataFrame) -> list[dict]:
    """Weighted intent rate per band, with n (descriptive, no CI)."""
    rows = []
    for c in CONSTRUCTS:
        for band, g in df.groupby(f"{c}_band"):
            for t in ("any_intent_to_leave", "leave_government"):
                rows.append(
                    {
                        "construct": c,
                        "band": band,
                        "target": t,
                        "n": len(g),
                        "pct": float(100 * (g.weight * g[t]).sum() / g.weight.sum()),
                    }
                )
    return rows


def run_analysis(silver: pd.DataFrame, n_boot: int = N_BOOT) -> tuple[dict, pd.DataFrame]:
    """Full analysis. Returns a results dict and a gold-style table of gaps."""
    df = prepare(silver)
    base_w = df["weight"].to_numpy(dtype=float)
    alphas = {}
    for c, items in CONSTRUCTS.items():
        a, n = cronbach_alpha(silver[[i.lower() for i in items]])
        alphas[c] = {"alpha": round(a, 4), "n_complete": n, "items": items}

    specs = {}
    for c in CONSTRUCTS:
        for t in ("any_intent_to_leave", "leave_government"):
            specs[(c, t, None)] = GapEstimator(df, c, t, None)
        for gv in GROUP_VARS:
            specs[(c, "any_intent_to_leave", gv)] = GapEstimator(df, c, "any_intent_to_leave", gv)

    point = {k: e.estimate(base_w) for k, e in specs.items()}
    boots = _bootstrap(specs, base_w, n_boot, SEED)
    headline = {k: e for k, e in specs.items() if k[2] is None}
    cboots = _bootstrap(headline, base_w, N_BOOT_CLUSTER, SEED + 1, df["cluster"].to_numpy())

    rows = []
    for (c, t, gv), est in specs.items():
        for i, level in enumerate(est.levels):
            raw, adj, cov = point[(c, t, gv)][i]
            row = {
                "construct": c,
                "target": t,
                "group_var": gv or "all",
                "group_value": level,
                "n_low": int(est.n_low[i]),
                "n_high": int(est.n_high[i]),
                "n": int(est.n_low[i] + est.n_high[i]),
                "raw_gap_pts": raw,
                "raw_ci_low": None,
                "raw_ci_high": None,
                "adj_gap_pts": adj,
                "adj_ci_low": None,
                "adj_ci_high": None,
                "coverage": cov,
            }
            b = boots[(c, t, gv)][:, i, :]
            row["raw_ci_low"], row["raw_ci_high"] = np.nanpercentile(b[:, 0], [2.5, 97.5])
            row["adj_ci_low"], row["adj_ci_high"] = np.nanpercentile(b[:, 1], [2.5, 97.5])
            if gv is None:
                cb = cboots[(c, t, gv)][:, i, 1]
                row["adj_ci_cluster"] = np.nanpercentile(cb, [2.5, 97.5]).tolist()
            rows.append(row)
    table = pd.DataFrame(rows)
    small = (table["n_low"] < MIN_N) | (table["n_high"] < MIN_N)
    table = table[~small].reset_index(drop=True)

    tests = []
    for (c, t, gv), est in specs.items():
        if gv is None:
            continue
        ok_levels = (est.n_low >= MIN_N) & (est.n_high >= MIN_N)
        p, dof = wald_equal(point[(c, t, gv)][ok_levels, 1], boots[(c, t, gv)][:, ok_levels, 1])
        gaps = point[(c, t, gv)][ok_levels, 1]
        tests.append(
            {
                "construct": c,
                "group_var": gv,
                "levels": int(ok_levels.sum()),
                "df": dof,
                "p_value": p,
                "min_gap_pts": float(np.nanmin(gaps)),
                "max_gap_pts": float(np.nanmax(gaps)),
                "all_levels_positive_ci": bool(
                    (table[(table.construct == c) & (table.group_var == gv)].adj_ci_low > 0).all()
                ),
            }
        )
    for test, p_adj in zip(tests, holm([x["p_value"] for x in tests]), strict=True):
        test["p_holm"] = p_adj

    results = {
        "method": __doc__.strip(),
        "adjusted_for": ADJUST_FOR,
        "n_respondents": len(df),
        "n_boot": n_boot,
        "cronbach_alpha": alphas,
        "band_rates": band_rates(df),
        "headline": _records(table[table.group_var == "all"]),
        "heterogeneity_tests": tests,
    }
    return results, table


def _records(df: pd.DataFrame) -> list[dict]:
    return [
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
        for r in df.to_dict("records")
    ]
