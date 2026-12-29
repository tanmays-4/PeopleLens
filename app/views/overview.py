import altair as alt
import streamlit as st

from views.common import BLUE, CAVEAT, ORANGE, gold, gold_available

st.title("Engagement and intent to leave")
st.info(CAVEAT)

if not gold_available():
    st.warning("No data yet. Run `make pipeline` first (see README).")
    st.stop()

eng, intent = gold("agency_engagement"), gold("agency_intent")
df = eng.merge(
    intent[["agency_code", "n", "pct_any_intent", "pct_leave_government"]],
    on="agency_code",
    suffixes=("", "_answered"),
)
seg = gold("segment_summary")

overall = seg[(seg.agency_code == "ALL") & (seg.segment_type == "all")].iloc[0]
c1, c2, c3 = st.columns(3)
c1.metric("Engagement index (0-100)", f"{overall.eei:.1f}")
c2.metric("Considering leaving (any reason)", f"{overall.pct_any_intent:.1f}%")
c3.metric("People who answered", f"{int(overall.n):,}")

st.subheader("By agency")
left, right = st.columns([1, 3])
with left:
    measure = st.radio("Show", ["Considering leaving (%)", "Engagement index"], index=0)
    min_n = st.slider("Only agencies with at least this many respondents", 10, 5000, 500, 10)
    picked = st.multiselect("Agencies (empty = all)", sorted(df.agency_name))
col = "pct_any_intent" if measure.startswith("Considering") else "eei"
view = df[df.n >= min_n]
if picked:
    view = view[view.agency_name.isin(picked)]
with right:
    chart = (
        alt.Chart(view)
        .mark_bar(color=BLUE if col == "eei" else ORANGE)
        .encode(
            x=alt.X(f"{col}:Q", title=measure),
            y=alt.Y("agency_name:N", sort="-x", title=None),
            tooltip=["agency_name", alt.Tooltip(f"{col}:Q", format=".1f"), "n"],
        )
        .properties(height=max(250, 22 * len(view)))
    )
    st.altair_chart(chart, width="stretch")

st.subheader("By group")
types = {
    "Autonomy (low / mid / high)": "autonomy_band",
    "Voice": "voice_band",
    "Coaching supervisor": "coaching_band",
    "Age group": "age_group",
    "Supervisor status": "supervisor_status",
    "Years in federal service": "federal_tenure",
    "Sex": "sex",
    "Telework": "telework",
    "Disability": "disability",
    "Military service": "military_service",
}
g1, g2 = st.columns([1, 3])
with g1:
    label = st.selectbox("Split by", list(types))
    agency = st.selectbox("Within", ["All agencies", *sorted(df.agency_name)])
code = "ALL" if agency == "All agencies" else df[df.agency_name == agency].agency_code.iloc[0]
part = seg[(seg.agency_code == code) & (seg.segment_type == types[label])]
with g2:
    if part.empty:
        st.write("No groups large enough to show.")
    else:
        st.altair_chart(
            alt.Chart(part)
            .mark_bar(color=ORANGE)
            .encode(
                x=alt.X("pct_any_intent:Q", title="Considering leaving (%)"),
                y=alt.Y("segment_value:N", title=None, sort="-x"),
                tooltip=[
                    "segment_value",
                    alt.Tooltip("pct_any_intent:Q", format=".1f"),
                    alt.Tooltip("eei:Q", format=".1f"),
                    "n",
                ],
            ),
            width="stretch",
        )
        st.dataframe(
            part[["segment_value", "n", "pct_any_intent", "pct_leave_government", "eei"]].round(1),
            hide_index=True,
            width="stretch",
        )
st.caption(
    "Percentages are weighted to represent the federal workforce. n = people in the "
    "group (unweighted)."
)
