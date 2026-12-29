import json

import pandas as pd
import streamlit as st

from peoplelens import config
from views.common import CAVEAT

DEMO_FILE = config.ROOT / "app" / "demo_answers.json"

st.title("Ask PeopleLens")
st.info(CAVEAT)


@st.cache_resource
def live_agent():
    from peoplelens.agent.graph import Agent
    from peoplelens.agent.llm import from_env

    llm = from_env()
    return None if llm is None else Agent(llm)


def show(ans: dict) -> None:
    """Render one answer in the fixed format."""
    if ans["status"] == "refused":
        st.warning(ans["answer"])
        st.write(f"**Try instead:** {ans.get('alternative', '')}")
        return
    st.markdown(f"### {ans['answer']}")
    if ans.get("numbers"):
        st.dataframe(pd.DataFrame(ans["numbers"]), hide_index=True, width="stretch")
    if ans.get("table"):
        st.dataframe(pd.DataFrame(ans["table"]), hide_index=True, width="stretch")
    if ans.get("chart"):
        st.vega_lite_chart(ans["chart"], width="stretch")
    st.markdown(f"**What this does not show:** {ans.get('not_shown', '')}")
    with st.expander("How I got this"):
        for i, step in enumerate(ans.get("trace", [])):
            st.markdown(f"**Step {i + 1}: `{step['tool']}`** {step.get('note') or ''}")
            if step.get("sql"):
                st.code(step["sql"], language="sql")
            else:
                st.json(step.get("args", {}), expanded=False)
            if step.get("hidden_small_groups") or step.get("hidden_differencing"):
                st.caption(
                    f"Hidden for privacy: {step.get('hidden_small_groups', 0)} small "
                    f"groups, {step.get('hidden_differencing', 0)} that could be worked "
                    "out by subtraction."
                )
            if step.get("error"):
                st.caption(f"Tool error: {step['error']}")
        v = ans.get("verification")
        if v:
            st.caption(
                f"Number check: {v['checked']} numbers checked against tool results; "
                f"unsupported: {v['unsupported'] or 'none'}."
            )


agent = live_agent()
demo = agent is None or st.toggle(
    "Demo mode (saved answers)", value=agent is None, disabled=agent is None
)
if demo:
    st.caption(
        "**Demo mode.** These are saved answers, not live ones. See the label on each "
        "answer for how it was made. Add an LLM key in `.env` for live answers."
    )
    if not DEMO_FILE.exists():
        st.error("No saved answers. Run `uv run python scripts/make_demo_answers.py`.")
        st.stop()
    saved = json.loads(DEMO_FILE.read_text())
    q = st.selectbox("Pick a question", [a["question"] for a in saved["answers"]])
    ans = next(a for a in saved["answers"] if a["question"] == q)
    st.caption(f"Saved answer · {saved['how_made']} · {saved['made_at']}")
    show(ans)
else:
    q = st.chat_input(
        "Ask about engagement or intent to leave, e.g. 'Which agencies are most "
        "at risk of losing people, and what is behind it?'"
    )
    if q:
        with st.spinner("Checking the data..."):
            ans = agent.ask(q)
        st.chat_message("user").write(q)
        with st.chat_message("assistant"):
            show(ans)
