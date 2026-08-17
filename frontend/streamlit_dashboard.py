# =================================================================
# dashboard.py  -  a simple FRONT END to monitor the email assistant.
# It reads assistant_log.csv (written by approach1_python_only.py)
# and shows metrics, charts, and a table of recent emails.
#
# install:  pip install streamlit pandas
# run:      streamlit run dashboard.py
# (run the assistant in one terminal, the dashboard in another)
# =================================================================

import os
import pandas as pd
import streamlit as st

# resolve the log path relative to the project root (one level up from
# frontend/), so it finds the same assistant_log.csv the backend writes to,
# regardless of what directory `streamlit run` is launched from.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

LOG_CSV = os.path.join(PROJECT_ROOT, "assistant_log.csv")
SLA_SECONDS = 60          # the 1-minute SLA the client requires

st.set_page_config(page_title="Email Assistant Monitor", layout="wide")
st.title("Customer Email Assistant - Monitor")
st.caption("A live view of what the assistant is doing.")

# ---- sidebar controls ----
auto = st.sidebar.checkbox("Auto-refresh every 15s", value=True)
st.sidebar.write("Tip: keep the assistant running so new rows appear.")
st.sidebar.link_button(
    "Open Email Tracker Details",
    "https://docs.google.com/spreadsheets/d/1iIlqL5fsx36hWn51TTKHXPZ-8EQsCeHidz3cnSH2dtg/edit?gid=0#gid=0",
    icon=":material/link:",
)

# colour a whole row light red if it broke the SLA
def highlight_sla(row):
    if row["elapsed_seconds"] > SLA_SECONDS:
        return ["background-color: #ffd6d6"] * len(row)
    return [""] * len(row)


def render_dashboard():
    # ---- load the log file ----
    if not os.path.exists(LOG_CSV):
        st.warning("No data yet. Start the assistant and let it process an email.")
        st.stop()

    df = pd.read_csv(LOG_CSV)

    # make sure the number columns are really numbers
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
    df["elapsed_seconds"] = pd.to_numeric(df["elapsed_seconds"], errors="coerce")

    # ---- optional filter by source ----
    sources = sorted(df["source"].dropna().unique().tolist())
    chosen = st.sidebar.multiselect("Filter by source", sources, default=sources)
    df = df[df["source"].isin(chosen)]

    if len(df) == 0:
        st.info("No rows match the current filter.")
        st.stop()

    # ---- top metric cards ----
    total = len(df)
    avg_time = round(df["elapsed_seconds"].mean(), 1)
    within_sla = int((df["elapsed_seconds"] <= SLA_SECONDS).sum())
    sla_pct = round(100 * within_sla / total, 1) if total else 0
    needs_human = int((df["status"] == "needs_human").sum())
    avg_conf = round(df["confidence"].mean(), 0)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Emails processed", total)
    c2.metric("Avg response time", f"{avg_time}s")
    c3.metric("Within 1-min SLA", f"{sla_pct}%")
    c4.metric("Avg confidence", f"{avg_conf:.0f}%")
    c5.metric("Need a human", needs_human)

    # a clear warning if any email broke the SLA
    breaches = int((df["elapsed_seconds"] > SLA_SECONDS).sum())
    if breaches > 0:
        st.error(f"{breaches} email(s) took longer than {SLA_SECONDS}s - SLA breached!")
    else:
        st.success("All processed emails were within the 1-minute SLA.")

    st.divider()

    # ---- charts ----
    left, right = st.columns(2)

    with left:
        st.subheader("How answers were sourced")
        # knowledge_base vs web_search vs fallback_human
        source_counts = df["source"].value_counts()
        st.bar_chart(source_counts)

    with right:
        st.subheader("Response time per email")
        st.caption(f"Anything above {SLA_SECONDS}s is an SLA breach.")
        st.line_chart(df["elapsed_seconds"].reset_index(drop=True))

    st.divider()

    # ---- recent emails table (newest first, SLA breaches highlighted red) ----
    st.subheader("Recent emails")

    recent = df.iloc[::-1].reset_index(drop=True)   # newest at the top

    st.dataframe(
        recent.style.apply(highlight_sla, axis=1),
        width="stretch",
        height=350,
    )


# ---- render, auto-refreshing just this section every 15s when enabled ----
if auto:
    st.fragment(render_dashboard, run_every="15s")()
else:
    render_dashboard()