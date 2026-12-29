"""Weighted classification metrics with Poisson-bootstrap 95% confidence intervals.

Poisson bootstrap: each replicate multiplies every row's survey weight by a Poisson(1) draw.
This approximates resampling rows with replacement, and lets us sort predictions only once.
"""

from collections.abc import Iterator

import numpy as np

N_BINS = 10


class Scorer:
    """Precomputes sort order and bins so each bootstrap replicate is cheap."""

    def __init__(self, y: np.ndarray, p: np.ndarray, w: np.ndarray) -> None:
        self.y = np.asarray(y, dtype=float)
        self.p = np.asarray(p, dtype=float)
        self.w = np.asarray(w, dtype=float)
        # Distinct score values in descending order; ties share a group.
        uniq, inv = np.unique(-self.p, return_inverse=True)
        self.group = inv
        self.n_groups = len(uniq)
        edges = np.quantile(self.p, np.linspace(0, 1, N_BINS + 1))
        self.bin = np.clip(np.searchsorted(edges, self.p, side="right") - 1, 0, N_BINS - 1)

    def _by_group(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos = np.bincount(self.group, w * self.y, self.n_groups)
        neg = np.bincount(self.group, w * (1 - self.y), self.n_groups)
        return pos, neg

    def auc(self, w: np.ndarray) -> float:
        """Weighted ROC AUC with ties counted as half."""
        pos, neg = self._by_group(w)
        neg_below = neg.sum() - np.cumsum(neg)  # negatives with strictly lower score
        return float((pos * (neg_below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))

    def pr_auc(self, w: np.ndarray) -> float:
        """Weighted average precision (step-wise area under the precision-recall curve)."""
        pos, neg = self._by_group(w)
        tp, fp = np.cumsum(pos), np.cumsum(neg)
        precision = tp / np.maximum(tp + fp, 1e-12)
        return float((precision * pos).sum() / pos.sum())

    def brier(self, w: np.ndarray) -> float:
        return float((w * (self.p - self.y) ** 2).sum() / w.sum())

    def ece(self, w: np.ndarray) -> float:
        """Expected calibration error over 10 equal-count bins of the prediction."""
        bw = np.bincount(self.bin, w, N_BINS)
        obs = np.bincount(self.bin, w * self.y, N_BINS) / np.maximum(bw, 1e-12)
        pred = np.bincount(self.bin, w * self.p, N_BINS) / np.maximum(bw, 1e-12)
        return float((bw * np.abs(obs - pred)).sum() / bw.sum())

    def calibration_in_the_large(self, w: np.ndarray) -> float:
        """Mean predicted minus observed rate, in percentage points."""
        return float(100 * ((w * self.p).sum() - (w * self.y).sum()) / w.sum())

    def calibration_table(self) -> list[dict]:
        bw = np.bincount(self.bin, self.w, N_BINS)
        return [
            {
                "bin": int(b),
                "n": int((self.bin == b).sum()),
                "mean_predicted": float((self.w * self.p)[self.bin == b].sum() / bw[b]),
                "observed_rate": float((self.w * self.y)[self.bin == b].sum() / bw[b]),
            }
            for b in range(N_BINS)
            if bw[b] > 0
        ]


METRICS = ["auc", "pr_auc", "brier", "ece"]


def poisson_weights(n: int, n_boot: int, seed: int) -> Iterator[np.ndarray]:
    """Yield n_boot arrays of Poisson(1) multipliers, one per bootstrap replicate."""
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield rng.poisson(1.0, n).astype(float)


def ci(draws: np.ndarray) -> list[float]:
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    return [float(lo), float(hi)]


def evaluate(
    y: np.ndarray,
    p: np.ndarray,
    w: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    metrics: list[str] = METRICS,
) -> dict:
    """Point estimates and bootstrap CIs for the chosen metrics."""
    s = Scorer(y, p, w)
    point = {m: getattr(s, m)(s.w) for m in metrics}
    boots = np.array(
        [
            [getattr(s, m)(s.w * pw) for m in metrics]
            for pw in poisson_weights(len(s.y), n_boot, seed)
        ]
    )
    return {m: {"value": point[m], "ci95": ci(boots[:, i])} for i, m in enumerate(metrics)} | {
        "n": len(s.y)
    }


def compare(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    w: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Paired bootstrap of metric(a) - metric(b) on the same rows."""
    a, b = Scorer(y, p_a, w), Scorer(y, p_b, w)
    diffs = np.array(
        [
            [getattr(a, m)(a.w * pw) - getattr(b, m)(b.w * pw) for m in METRICS]
            for pw in poisson_weights(len(a.y), n_boot, seed)
        ]
    )
    return {
        m: {"value": getattr(a, m)(a.w) - getattr(b, m)(b.w), "ci95": ci(diffs[:, i])}
        for i, m in enumerate(METRICS)
    }
