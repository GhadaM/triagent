"""Triagent demo page: triage an issue, or ask the agent.

Usage (API running): uv run --group ui streamlit run src/triagent/ui/app.py
"""

from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from triagent.agent.mcp_agent import ask
from triagent.config import get_settings
from triagent.ui.client import ApiError, call_api
from triagent.ui.helpers import parse_issue_number

API = get_settings().api_url
DRIFT_DIR = Path("reports/drift")
REPO = get_settings().github_repo
EXAMPLES = [
    "Is issue #142470 a duplicate of an open issue?",
    "Which labels would the classifier suggest for issue #142470?",
    "Which docs explain how GPU device plugins work?",
]


def show_triage(result: dict[str, Any]) -> None:
    steps = result["steps"]
    for column, step in zip(st.columns(len(steps)), steps, strict=True):
        column.metric(step["tool"], f"{step['ms']:.0f} ms")
        if not step["ok"]:
            column.caption("failed")
    for warning in result["warnings"]:
        st.warning(warning)

    number = result["number"]
    st.subheader(f"#{number}: {result['title']}" if number else result["title"])

    st.divider()
    st.markdown("#### Labels")
    if result["labels"]:
        for label in result["labels"]:
            st.progress(label["probability"], text=f"{label['label']} · {label['probability']:.2f}")
    else:
        st.caption("No label above its threshold")

    st.divider()
    st.markdown("#### Possible duplicates")
    if result["duplicates"]:
        st.dataframe(
            [
                {
                    "Issue": m["url"],
                    "Title": m["title"],
                    "State": m["state"],
                    "Score": round(m["score"], 4),
                }
                for m in result["duplicates"]
            ],
            column_config={
                "Issue": st.column_config.LinkColumn("Issue", display_text=r"issues/(\d+)")
            },
            hide_index=True,
        )
    else:
        st.caption("None found")

    st.divider()
    st.markdown("#### Relevant docs")
    if result["docs"]:
        for doc in result["docs"]:
            st.markdown(f"- [{doc['title']}]({doc['url']})")
    else:
        st.caption("None found")

    st.divider()

    st.markdown("**Draft reply**")
    if result["draft"]:
        st.code(result["draft"], language="markdown", wrap_lines=True)
        removed = len(result["removed_links"])
        st.caption(
            f"Link guard removed {removed} link(s) · prompt {result['prompt_version']}"
            f" · {result['llm_model']}"
        )
    else:
        st.info("No draft: see the warnings above.")


st.set_page_config(page_title="Triagent", layout="wide")
st.title("Triagent")
st.caption(f"AI triage for {REPO} issues: labels, duplicates, docs and a draft reply.")

with st.sidebar:
    st.subheader("Service")
    try:
        st.success("API online")
        st.json(call_api(API, "/health", timeout=5), expanded=False)
    except (ApiError, OSError):
        st.error(f"API not reachable at {API}")
    st.subheader("Behind the scenes")
    st.markdown(
        "- [Grafana dashboards](http://localhost:3000)\n"
        "- [Prefect flows](http://localhost:4200)\n"
        "- [MLflow experiments](http://localhost:5001)\n"
        "- [Langfuse traces](https://cloud.langfuse.com)\n"
    )

triage_tab, agent_tab, drift_tab = st.tabs(
    ["Triage an issue", "Ask the agent", "Drift report (Evidently)"]
)

with triage_tab:
    mode = st.radio(
        "Input",
        ["Issue number or link", "New issue text"],
        horizontal=True,
        label_visibility="collapsed",
    )
    payload: dict[str, Any] | None
    if mode == "Issue number or link":
        number = parse_issue_number(st.text_input("Issue number or GitHub link", value="142470"))
        payload = {"number": number} if number is not None else None
    else:
        title = st.text_input("Title")
        body = st.text_area("Body", height=200)
        payload = {"title": title, "body": body} if title.strip() else None

    if st.button("Triage issue", type="primary"):
        if payload is None:
            st.error("Enter an issue number, a GitHub issue link, or a title.")
        else:
            with st.spinner("Classifying, searching duplicates and docs, drafting a reply..."):
                try:
                    show_triage(call_api(API, "/triage", payload))
                except ApiError as error:
                    st.error(f"The API returned {error.status}: {error.detail}")
                except OSError:
                    st.error(f"API not reachable at {API}")

with agent_tab:
    st.caption("The LLM reads the MCP tool list and decides which Triagent tools to call.")
    example = st.selectbox("Example questions", EXAMPLES)
    question = st.text_input("Your question", value=example)
    if st.button("Ask", type="primary"):
        with st.spinner("The agent is choosing tools..."):
            try:
                answer = ask(question)
            except Exception as error:  # show any agent failure on the page
                st.error(f"The agent failed: {error}")
            else:
                st.markdown("**Tools the agent chose**")
                for step, (name, arguments) in enumerate(answer.tool_calls, start=1):
                    args = ", ".join(f"{key}={value!r}" for key, value in arguments.items())
                    st.markdown(f"{step}. `{name}({args})`")
                if not answer.tool_calls:
                    st.caption("No tool calls")
                st.markdown("**Answer**")
                st.markdown(answer.text)

with drift_tab:
    reports = sorted(DRIFT_DIR.glob("drift_*.html"))
    if not reports:
        st.info("No drift report yet. Run: uv run python -m triagent.pipelines.drift")
    else:
        latest = reports[-1]
        st.caption(
            f"Latest Evidently report: {latest.name}" + "(last 30 days vs the held-out test period)"
        )
        st.download_button(
            "Download report", latest.read_bytes(), file_name=latest.name, mime="text/html"
        )
        components.html(latest.read_text(encoding="utf-8"), height=900, scrolling=True)
