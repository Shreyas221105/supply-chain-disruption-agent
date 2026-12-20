"""Streamlit control tower for disruption analysis and human review."""

import json
from pathlib import Path
from uuid import uuid4

import pandas as pd
import plotly.express as px
import streamlit as st
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from openai import AuthenticationError as OpenAIAuthenticationError

from src.graph import build_graph
from src.state import ImpactSummary, ReroutingOption


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"


@st.cache_data
def load_sample_alerts() -> list[dict[str, str]]:
    """Load the preset disruption alerts from the generated JSON file.

    Inputs: None; reads data/sample_alerts.json relative to this project.
    Outputs: A list of alert dictionaries with id, title, and text fields.
    """
    alerts_path = DATA_DIR / "sample_alerts.json"
    with alerts_path.open(encoding="utf-8") as alerts_file:
        return json.load(alerts_file)


@st.cache_resource
def get_graph() -> CompiledStateGraph:
    """Create one graph instance so paused threads survive Streamlit reruns.

    Inputs: None.
    Outputs: The compiled LangGraph workflow with in-memory checkpointing.
    """
    return build_graph()


def get_thread_snapshot(
    graph: CompiledStateGraph,
    thread_id: str,
) -> tuple[dict[str, object], bool]:
    """Read the latest workflow state and report whether it is awaiting approval.

    Inputs: Compiled graph and the current LangGraph thread ID.
    Outputs: Plain state values and a flag indicating a pending interrupt.
    """
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    has_pending_interrupt = any(task.interrupts for task in snapshot.tasks)
    return dict(snapshot.values), has_pending_interrupt


def show_openai_authentication_error() -> None:
    """Explain how to fix an OpenAI key rejected by the API.

    Inputs: None; called when OpenAI raises an authentication error.
    Outputs: A safe Streamlit message that does not display credential details.
    """
    st.error(
        "OpenAI rejected the configured API key. Replace the placeholder or "
        "expired key in the project .env file with a valid key, then restart "
        "Streamlit. Do not paste the key into chat."
    )


def render_analysis(workflow_state: dict[str, object]) -> None:
    """Render impact metrics, the ranked options, and the at-risk shipment table.

    Inputs: Completed analysis fields from the LangGraph state.
    Outputs: Streamlit dashboard components; does not change workflow state.
    """
    impact_data = workflow_state.get("impact_summary")
    option_data = workflow_state.get("rerouting_options")
    shipment_data = workflow_state.get("at_risk_shipments")
    if not isinstance(impact_data, dict):
        raise ValueError("The workflow state does not contain an impact summary.")
    if not isinstance(option_data, list) or not isinstance(shipment_data, list):
        raise ValueError(
            "The workflow state does not contain route or shipment results."
        )

    impact = ImpactSummary.model_validate(impact_data)
    options = [ReroutingOption.model_validate(option) for option in option_data]
    st.subheader("Disruption impact")
    metric_columns = st.columns(4)
    metric_columns[0].metric("At-risk shipments", impact.at_risk_shipment_count)
    metric_columns[1].metric(
        "Revenue at risk",
        f"${impact.revenue_at_risk_usd:,.2f}",
    )
    metric_columns[2].metric("Projected late shipments", impact.late_shipment_count)
    metric_columns[3].metric(
        "Potential SLA penalties",
        f"${impact.sla_penalty_at_risk_usd:,.2f}",
    )

    st.subheader("Rerouting options")
    options_frame = pd.DataFrame(
        [option.model_dump(mode="json") for option in options]
    )
    figure = px.scatter(
        options_frame,
        x="added_cost_usd",
        y="delivery_delay_days",
        color="option_name",
        text="option_name",
        hover_data=["rank", "mode", "at_risk_shipment_count"],
        title="Added cost vs. average delivery delay",
    )
    figure.update_traces(textposition="top center")
    figure.update_layout(
        xaxis_title="Added Cost (USD)",
        yaxis_title="Average Delivery Delay (Days)",
        legend_title="Rerouting Option",
    )
    st.plotly_chart(figure, use_container_width=True)
    st.dataframe(
        options_frame[
            [
                "rank",
                "option_name",
                "mode",
                "added_cost_usd",
                "delivery_delay_days",
                "at_risk_shipment_count",
            ]
        ],
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("At-risk shipments")
    shipments_frame = pd.DataFrame(shipment_data)
    st.dataframe(shipments_frame, hide_index=True, use_container_width=True)

    memo = workflow_state.get("recommendation_memo")
    if isinstance(memo, str) and memo:
        st.subheader("Executive recommendation")
        st.write(memo)


def main() -> None:
    """Run the Streamlit input, analysis, approval, and results interface.

    Inputs: User selections and review actions from the Streamlit session.
    Outputs: Dashboard UI; graph results are persisted in session state.
    """
    st.set_page_config(
        page_title="Supply Chain Disruption Control Tower",
        layout="wide",
    )
    st.title("Supply Chain Disruption & Re-Planning Agent")
    st.caption(
        "Review disruption impact, compare rerouting options, "
        "and record a human decision."
    )

    st.session_state.setdefault("workflow_state", {})
    st.session_state.setdefault("awaiting_approval", False)
    st.session_state.setdefault("thread_id", str(uuid4()))

    alert_source_label = st.radio(
        "Alert source",
        ["Preset scenario", "Custom text", "Live Tavily search"],
        horizontal=True,
    )
    alert_source_by_label = {
        "Preset scenario": "preset",
        "Custom text": "custom",
        "Live Tavily search": "live_search",
    }
    alert_source = alert_source_by_label[alert_source_label]
    alert_text = ""
    live_search_query = ""

    if alert_source == "preset":
        presets = load_sample_alerts()
        preset_by_title = {alert["title"]: alert for alert in presets}
        selected_title = st.selectbox("Choose a scenario", list(preset_by_title))
        alert_text = preset_by_title[selected_title]["text"]
        st.text_area("Selected alert", value=alert_text, height=110, disabled=True)
    elif alert_source == "custom":
        alert_text = st.text_area(
            "Disruption alert",
            placeholder=(
                "Describe the event, affected port or region, and expected delay."
            ),
            height=130,
        )
    else:
        live_search_query = st.text_input(
            "Search for a live disruption",
            placeholder="Example: port congestion at Mundra",
        )

    graph = get_graph()
    run_analysis = st.button(
        "Analyze disruption",
        type="primary",
        disabled=st.session_state["awaiting_approval"],
    )
    if run_analysis:
        if alert_source == "live_search" and not live_search_query.strip():
            st.error("Enter a search query before starting a live search.")
        elif alert_source != "live_search" and not alert_text.strip():
            st.error("Enter or select a disruption alert before starting analysis.")
        else:
            thread_id = str(uuid4())
            st.session_state["thread_id"] = thread_id
            initial_state = {
                "alert_source": alert_source,
                "alert_text": alert_text,
                "live_search_query": live_search_query,
            }
            config = {"configurable": {"thread_id": thread_id}}
            try:
                graph.invoke(initial_state, config)
                state_values, awaiting_approval = get_thread_snapshot(graph, thread_id)
                st.session_state["workflow_state"] = state_values
                st.session_state["awaiting_approval"] = awaiting_approval
            except OpenAIAuthenticationError:
                show_openai_authentication_error()
            except (FileNotFoundError, ValueError) as error:
                st.error(f"Could not analyze the alert: {error}")

    workflow_state = st.session_state["workflow_state"]
    if workflow_state:
        render_analysis(workflow_state)

    if st.session_state["awaiting_approval"]:
        st.subheader("Human approval")
        st.info(
            "Review the recommendation and route metrics before recording a decision."
        )
        reviewer = st.text_input("Reviewer", value="Control Tower Operator")
        review_comment = st.text_area("Review comment (optional)", max_chars=500)
        approve_column, reject_column = st.columns(2)
        approve_clicked = approve_column.button("Approve plan", type="primary")
        reject_clicked = reject_column.button("Reject plan")

        if approve_clicked or reject_clicked:
            if not reviewer.strip():
                st.error("Enter a reviewer name before recording a decision.")
            else:
                approval = {
                    "approved": approve_clicked,
                    "reviewer": reviewer.strip(),
                    "comment": review_comment.strip(),
                }
                thread_id = st.session_state["thread_id"]
                try:
                    graph.invoke(
                        Command(resume=approval),
                        {"configurable": {"thread_id": thread_id}},
                    )
                    state_values, awaiting_approval = get_thread_snapshot(
                        graph,
                        thread_id,
                    )
                    st.session_state["workflow_state"] = state_values
                    st.session_state["awaiting_approval"] = awaiting_approval
                    st.rerun()
                except OpenAIAuthenticationError:
                    show_openai_authentication_error()

    if workflow_state.get("audit_recorded"):
        approval_data = workflow_state.get("approval")
        approved = isinstance(approval_data, dict) and approval_data.get("approved")
        if approved:
            st.success("Plan approved and recorded in data/audit_trail.csv.")
        else:
            st.info("Plan rejected and recorded in data/audit_trail.csv.")


if __name__ == "__main__":
    main()
