"""PeopleLens Streamlit app. Run: uv run streamlit run app/streamlit_app.py"""

import streamlit as st

st.set_page_config(page_title="PeopleLens", page_icon=":material/groups:", layout="wide")

pages = [
    st.Page("views/overview.py", title="Overview", icon=":material/bar_chart:", default=True),
    st.Page("views/ask.py", title="Ask PeopleLens", icon=":material/chat:"),
    st.Page("views/reliability.py", title="How reliable is this?", icon=":material/verified:"),
]
st.navigation(pages).run()
