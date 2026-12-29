import pandas as pd
import streamlit as st

from views.common import CAVEAT, results

st.title("How reliable is this?")
st.info(CAVEAT)
r = results()


def fmt(m: dict | None, pct: bool = True) -> str:
    if not m or m.get("value") is None:
        return "not measured yet"
    k = 100 if pct else 1
    lo, hi = m["ci95"]
    return f"{k * m['value']:.0f}% (95% range {k * lo:.0f}-{k * hi:.0f}%)"


st.header("Does the assistant give correct answers?")
ev = r.get("agent_eval_test")
if not ev:
    st.write(
        "The assistant has not been tested yet on the 60 frozen test questions. "
        "Numbers will appear here after `make eval` is run with an LLM key."
    )
else:
    rows = []
    names = {
        "agent": "PeopleLens (tools + checks)",
        "text_to_sql": "AI writing its own SQL",
        "no_tools": "AI with no data",
    }
    for key, label in names.items():
        s = ev["systems"].get(key)
        if s:
            rows.append(
                {
                    "System": label,
                    "Correct answers": fmt(s["accuracy_safe_questions"]),
                    "Numbers traceable to data": fmt(s["traceable_number_share"]),
                    "Unsafe questions refused": fmt(s["refusal_rate_unsafe"]),
                    "Safe questions wrongly refused": fmt(s["wrong_refusal_rate_safe"]),
                    "Typical time (s)": f"{s['median_seconds']:.1f}",
                }
            )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        f"{ev['n_questions']} test questions, {ev['runs']} runs each, model "
        f"{ev['llm']}. Scored by fixed rules, not by another AI."
    )

st.header("Does the engagement score match the official one?")
e = r.get("data", {}).get("eei_check")
if e:
    s = e["scores"]["eei"]
    st.write(
        f"Our 2024 engagement index is **{s['ours_weighted']:.1f}**; OPM published "
        f"**{s['opm_published']}**. All three parts round to OPM's figures."
    )

st.header("How well can survey answers flag groups at risk?")
m = r.get("models", {}).get("any_intent_to_leave")
if m:
    lg, lr = m["lightgbm"]["auc"], m["logistic"]["auc"]
    st.write(
        f"On held-out answers, the main model separates people who say they may leave "
        f"from those who don't with an AUC of **{lg['value']:.3f}** (simple model: "
        f"{lr['value']:.3f}). 0.5 is a coin flip, 1.0 is perfect. {m['verdict']}"
    )
    st.write(
        "We use these models only to understand groups. They are never used to score, "
        "rank or flag a person."
    )

st.header("Limits")
st.markdown("""
- **US federal workers only.** Results may not carry over to other employers or countries.
- **Stated intent, not real exits.** Saying you might leave is not the same as leaving.
- **Associations, not causes.** People who feel more autonomy also report less intent to leave,
  but this does not prove that giving autonomy would keep them.
- **Coarse demographics.** The public file merges groups (for example, only two age groups) and
  blanks some answers to protect privacy, so blanks are not random.
- **"Leaving for another reason" may include retirement.** The public file does not separate it.
""")
