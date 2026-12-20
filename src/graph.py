"""Build the checkpointed LangGraph disruption analysis workflow."""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.nodes import (
    analyze_shipments,
    fetch_live_alert,
    log_decision,
    parse_alert,
    request_human_approval,
    simulate_routes,
    write_recommendation,
)
from src.state import AgentState


def build_graph() -> CompiledStateGraph:
    """Compile the control-tower graph with an in-memory human-approval checkpoint.

    Inputs: None; nodes use project data files and configured API keys.
    Outputs: A compiled graph that pauses for approval before writing the audit row.
    """
    workflow = StateGraph(AgentState)
    workflow.add_node("fetch_live_alert", fetch_live_alert)
    workflow.add_node("parse_alert", parse_alert)
    workflow.add_node("analyze_shipments", analyze_shipments)
    workflow.add_node("simulate_routes", simulate_routes)
    workflow.add_node("write_recommendation", write_recommendation)
    workflow.add_node("request_human_approval", request_human_approval)
    workflow.add_node("log_decision", log_decision)

    workflow.add_edge(START, "fetch_live_alert")
    workflow.add_edge("fetch_live_alert", "parse_alert")
    workflow.add_edge("parse_alert", "analyze_shipments")
    workflow.add_edge("analyze_shipments", "simulate_routes")
    workflow.add_edge("simulate_routes", "write_recommendation")
    workflow.add_edge("write_recommendation", "request_human_approval")
    workflow.add_edge("request_human_approval", "log_decision")
    workflow.add_edge("log_decision", END)

    # Keep one compiled graph alive so paused threads survive Streamlit reruns.
    return workflow.compile(checkpointer=InMemorySaver())
