"""Print the CV numbers, read only from reports/results.json. Missing ones say so."""

from peoplelens.results import load_results


def get(d: dict, *path):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return d


def ci(m: dict | None, scale: float = 1.0, digits: int = 3, unit: str = "") -> str:
    if not m or m.get("value") is None:
        return "NOT AVAILABLE (not run yet)"
    lo, hi = m["ci95"]
    v = scale * m["value"]
    return f"{v:.{digits}f}{unit} (95% CI {scale * lo:.{digits}f}-{scale * hi:.{digits}f}{unit})"


def main() -> None:
    r = load_results()
    m = get(r, "models", "any_intent_to_leave") or {}
    print(f"Test set, any intent to leave (n = {get(m, 'lightgbm', 'n')}):")
    print("  LightGBM AUC:            ", ci(get(m, "lightgbm", "auc")))
    print("  Logistic regression AUC: ", ci(get(m, "logistic", "auc")))
    print("  LightGBM - logistic:     ", ci(get(m, "lightgbm_minus_logistic", "auc"), digits=4))
    head = {(h["construct"], h["target"]): h for h in get(r, "shared_ownership", "headline") or []}
    a = head.get(("autonomy", "any_intent_to_leave"))
    if a:
        print(
            f"Adjusted gap in intent to leave, low vs high autonomy: {a['adj_gap_pts']:.1f} "
            f"points (95% CI {a['adj_ci_low']:.1f}-{a['adj_ci_high']:.1f}; raw "
            f"{a['raw_gap_pts']:.1f}; n_low={a['n_low']:,}, n_high={a['n_high']:,})"
        )
    ev = get(r, "agent_eval_test", "systems") or {}
    print(
        "Agent accuracy on 60 test questions:   ",
        ci(get(ev, "agent", "accuracy_safe_questions"), 100, 1, "%"),
    )
    print(
        "No-tools accuracy on 60 test questions:",
        ci(get(ev, "no_tools", "accuracy_safe_questions"), 100, 1, "%"),
    )
    print(
        "Agent refusal rate on unsafe questions:",
        ci(get(ev, "agent", "refusal_rate_unsafe"), 100, 1, "%"),
    )


if __name__ == "__main__":
    main()
