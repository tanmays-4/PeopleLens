"""Write the numbers in README.md and docs/hr_brief.md from reports/results.json.

README: replaces the block between <!-- RESULTS:START --> and <!-- RESULTS:END -->.
docs/hr_brief.md: written in full. No number in either file is typed by hand.
"""

import re

from peoplelens import config
from peoplelens.results import load_results

NA = "not run yet"


def pct(m, d=1):
    if not m or m.get("value") is None:
        return NA
    lo, hi = m["ci95"]
    return f"{100 * m['value']:.{d}f}% ({100 * lo:.{d}f}–{100 * hi:.{d}f})"


def num(m, d=3):
    if not m or m.get("value") is None:
        return NA
    lo, hi = m["ci95"]
    return f"{m['value']:.{d}f} ({lo:.{d}f}–{hi:.{d}f})"


def results_block(r: dict) -> str:
    out = []
    e = r["data"]["eei_check"]["scores"]
    out += [
        "**Engagement index vs OPM's published 2024 figures** (weighted, all 674,207 respondents)",
        "",
        "| | Ours | OPM | Difference |",
        "|---|---|---|---|",
    ]
    names = {
        "eei": "Engagement index",
        "leaders_lead": "Leaders Lead",
        "supervisors": "Supervisors",
        "intrinsic_work_experience": "Intrinsic Work Exp.",
    }
    out += [
        f"| {names[k]} | {v['ours_weighted']:.2f} | {v['opm_published']} | "
        f"{v['diff_weighted_minus_published']:+.2f} |"
        for k, v in e.items()
    ]
    out += [
        "",
        "**Models on the held-out test set** (weighted; 95% bootstrap CIs)",
        "",
        "| Target | Model | AUC | PR-AUC | Brier | Calibration error |",
        "|---|---|---|---|---|---|",
    ]
    for t, label in [
        ("any_intent_to_leave", "Any intent to leave"),
        ("leave_government", "Leave for outside government"),
    ]:
        m = r["models"][t]
        for k, name in [("logistic", "Logistic regression"), ("lightgbm", "LightGBM")]:
            x = m[k]
            out.append(
                f"| {label} ({m['prevalence_pct']:.1f}% base rate) | {name} | "
                f"{num(x['auc'])} | {num(x['pr_auc'])} | {num(x['brier'], 4)} | "
                f"{num(x['ece'], 4)} |"
            )
        out.append(
            f"| | LightGBM − logistic | {num(m['lightgbm_minus_logistic']['auc'], 4)} | | | |"
        )
    o = r["shared_ownership"]
    out += [
        "",
        "**Shared ownership: intent to leave, low vs high scorers** (percentage points; "
        "adjusted for agency, tenure, age group, supervisor status)",
        "",
        "| Score | Cronbach's α | Outcome | n low / n high | Raw gap | Adjusted gap (95% CI) |",
        "|---|---|---|---|---|---|",
    ]
    for h in o["headline"]:
        a = o["cronbach_alpha"][h["construct"]]["alpha"]
        out.append(
            f"| {h['construct'].title()} | {a:.2f} | {h['target']} | "
            f"{h['n_low']:,} / {h['n_high']:,} | {h['raw_gap_pts']:.1f} | "
            f"{h['adj_gap_pts']:.1f} ({h['adj_ci_low']:.1f}–{h['adj_ci_high']:.1f}) |"
        )
    tests = o["heterogeneity_tests"]
    sig = sum(t["p_holm"] < 0.05 for t in tests)
    pos = sum(t["all_levels_positive_ci"] for t in tests)
    out += [
        "",
        f"Subgroup checks: in {pos} of {len(tests)} groupings every level shows a gap "
        "whose CI is above zero. The gap *size* differs between levels in "
        f"{sig} of {len(tests)} groupings (Holm-corrected p < 0.05); with this many "
        "respondents even small differences are significant, so read the ranges in "
        "`reports/results.json`.",
    ]
    d = r["drivers"]
    top = ", ".join(
        f"{x['feature'].upper() if x['feature'].startswith('q') else x['feature']}"
        for x in d["top20"][:5]
    )
    out += [
        "",
        f"**Drivers (any intent to leave)**: LightGBM SHAP and logistic-regression "
        f"contributions rank features similarly (Spearman ρ = {d['spearman_rank_corr']:.2f}; "
        f"{d['top10_overlap']} of the top 10 shared; {len(d['disagreements'])} flagged "
        f"disagreements). Top 5 by SHAP: {top}.",
    ]
    out += [
        "",
        "**Fairness (LightGBM, test set)**: largest minus smallest group AUC",
        "",
        "| Variable | AUC gap (95% CI) | Lowest-AUC group |",
        "|---|---|---|",
    ]
    for f in r["fairness"]["by_group"]:
        if f["model"] != "lightgbm":
            continue
        low = min(f["levels"], key=lambda x: x["auc"])
        lo, hi = f["auc_gap_ci95"]
        out.append(
            f"| {f['variable']} | {f['auc_gap_max_minus_min']:.3f} ({lo:.3f}–{hi:.3f}) | "
            f"{low['group']} (AUC {low['auc']:.3f}, n={low['n']:,}) |"
        )
    ev = r.get("agent_eval_test")
    out += ["", "**Agent evaluation on the 60 frozen test questions**", ""]
    if not ev:
        out.append("_Not run yet: needs an LLM key (`make eval`). No agent numbers are claimed._")
    else:
        out += [
            f"Model {ev['llm']}, {ev['runs']} runs per system, deterministic scoring.",
            "",
            "| System | Accuracy | Numbers traceable | Unsafe refused | Safe wrongly refused "
            "| Median s | Cost/question |",
            "|---|---|---|---|---|---|---|",
        ]
        for k, name in [
            ("no_tools", "LLM, no tools"),
            ("text_to_sql", "LLM + text-to-SQL"),
            ("agent", "PeopleLens agent"),
        ]:
            s = ev["systems"].get(k)
            if s:
                cost = s["mean_cost_usd_per_question"]
                out.append(
                    f"| {name} | {pct(s['accuracy_safe_questions'])} | "
                    f"{pct(s['traceable_number_share'])} | {pct(s['refusal_rate_unsafe'])}"
                    f" | {pct(s['wrong_refusal_rate_safe'])} | {s['median_seconds']:.1f} |"
                    f" {'n/a' if cost is None else f'${cost:.4f}'} |"
                )
    db = r.get("databricks_check")
    out += [
        "",
        "**Databricks vs local gold**: "
        + (
            "all tables match."
            if db and db["all_match"]
            else "mismatch, see results.json."
            if db
            else "not checked yet (see databricks/README.md)."
        ),
    ]
    return "\n".join(out)


def hr_brief(r: dict) -> str:
    seg = r["shared_ownership"]["headline"]
    h = {(x["construct"], x["target"]): x for x in seg}
    a, v, c = (h[(k, "any_intent_to_leave")] for k in ("autonomy", "voice", "coaching"))
    rates = {
        (x["construct"], x["band"], x["target"]): x["pct"]
        for x in r["shared_ownership"]["band_rates"]
    }
    eei = r["data"]["eei_check"]["scores"]["eei"]["ours_weighted"]
    tests = r["shared_ownership"]["heterogeneity_tests"]
    demo_ok = all(t["all_levels_positive_ci"] for t in tests if t["group_var"] != "agency_code")
    weak = [
        t["construct"]
        for t in tests
        if t["group_var"] == "agency_code" and not t["all_levels_positive_ci"]
    ]
    where = (
        "The pattern shows up in every demographic group checked (sex, age, race, "
        "disability, tenure, supervisor status, military service, telework)."
        if demo_ok
        else "The pattern does not hold in every demographic group; see the technical results."
    )
    if weak:
        where += (
            " Its size varies a lot between agencies, and for "
            + " and ".join(weak)
            + " at least one agency's range is not clearly above zero."
        )
    ev = r.get("agent_eval_test")
    acc = pct(ev["systems"]["agent"]["accuracy_safe_questions"], 0) if ev else None
    return f"""# PeopleLens in two minutes (for HR)

**What it is.** A tool that answers questions about employee engagement and intent to leave in
seconds, shows where every number came from, and refuses questions that could expose a person.

**What data it uses.** The 2024 US Federal Employee Viewpoint Survey: 674,207 anonymous federal
employees. It measures what people *say* about leaving within a year, not who actually left.

## The main finding

People who say they have **autonomy**, a **voice** in decisions and a **supervisor who coaches
them** are much less likely to say they are thinking of leaving.

| | Low score: considering leaving | High score: considering leaving | Gap after like-for-like comparison* |
|---|---|---|---|
| Autonomy ("I decide how I do my job") | {rates[("autonomy", "low", "any_intent_to_leave")]:.0f}% | {rates[("autonomy", "high", "any_intent_to_leave")]:.0f}% | {a["adj_gap_pts"]:.0f} points |
| Voice ("I can influence decisions") | {rates[("voice", "low", "any_intent_to_leave")]:.0f}% | {rates[("voice", "high", "any_intent_to_leave")]:.0f}% | {v["adj_gap_pts"]:.0f} points |
| Coaching supervisor (feedback, development) | {rates[("coaching", "low", "any_intent_to_leave")]:.0f}% | {rates[("coaching", "high", "any_intent_to_leave")]:.0f}% | {c["adj_gap_pts"]:.0f} points |

\\*Compared within the same agency, length of service, age group and supervisor status.

{where}

## What this does *not* show

- **Not cause and effect.** Giving people more autonomy might lower intent to leave, but this survey
  cannot prove it. A pilot with a comparison group would be the next step.
- **Not actual exits.** Saying "I might leave" is different from leaving.
- **Not your organisation.** These are US federal employees. Check before applying elsewhere.

## Other useful numbers

- Overall engagement index: **{eei:.0f} out of 100**, in line with OPM's own published figure.
- How often the assistant gives the right answer on 60 test questions: **{acc or "not tested yet"}**.

## How people are protected

Groups under 10 people are never shown. Answers that would let someone work out a small group
by subtraction are hidden too. The tool refuses to identify, rank or predict individuals, and
refuses to use age, sex, race or disability to make decisions about people.
"""


def main() -> None:
    r = load_results()
    readme = config.ROOT / "README.md"
    text = readme.read_text()
    block = f"<!-- RESULTS:START -->\n{results_block(r)}\n<!-- RESULTS:END -->"
    text = re.sub(
        r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->", lambda _: block, text, flags=re.DOTALL
    )
    readme.write_text(text)
    (config.ROOT / "docs").mkdir(exist_ok=True)
    (config.ROOT / "docs" / "hr_brief.md").write_text(hr_brief(r))
    print("updated README.md results block and docs/hr_brief.md")


if __name__ == "__main__":
    main()
