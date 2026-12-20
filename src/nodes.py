"""LangGraph node functions for parsing, analysis, approval, and audit logging."""

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langgraph.types import interrupt

from src.simulator import (
    find_at_risk_shipments,
    load_dataset,
    simulate_rerouting_options,
    summarize_impact,
)
from src.state import (
    AgentState,
    ApprovalDecision,
    DisruptionEvent,
    ImpactSummary,
    ReroutingOption,
)


load_dotenv()

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
AUDIT_FIELDS = [
    "recorded_at_utc",
    "approved",
    "reviewer",
    "review_comment",
    "event_type",
    "affected_region",
    "estimated_delay_days",
    "severity",
    "at_risk_shipment_count",
    "revenue_at_risk_usd",
    "sla_penalty_at_risk_usd",
    "recommendation_memo",
    "ranked_options_json",
]


def _create_chat_model() -> ChatOpenAI:
    """Build the configured OpenAI chat model after checking its API key.

    Inputs: OPENAI_API_KEY and optional OPENAI_MODEL environment variables.
    Outputs: A deterministic ChatOpenAI instance for structured parsing or memo writing.
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key.casefold().startswith(("replace-", "your-")):
        raise ValueError(
            "OPENAI_API_KEY is missing or still has a placeholder value. "
            "Set a valid OpenAI API key in the project .env file."
        )

    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return ChatOpenAI(model=model_name, temperature=0, api_key=api_key)


def fetch_live_alert(state: AgentState) -> dict[str, str]:
    """Search Tavily for a live alert when the selected source is live_search.

    Inputs: Workflow state with alert_source and live_search_query.
    Outputs: An updated alert_text field; returns no update for other alert sources.
    """
    if state.get("alert_source") != "live_search":
        return {}

    query = state.get("live_search_query", "").strip()
    if not query:
        raise ValueError("Provide a search query when alert_source is live_search.")
    if not os.getenv("TAVILY_API_KEY"):
        raise ValueError("Set TAVILY_API_KEY in your .env file to search live alerts.")

    search_tool = TavilySearch(
        max_results=5,
        topic="news",
        search_depth="basic",
        include_answer=False,
        include_raw_content=False,
    )
    search_response = search_tool.invoke({"query": query})
    if not isinstance(search_response, dict):
        raise TypeError("Tavily returned an unexpected response format.")

    search_results = search_response.get("results")
    if not isinstance(search_results, list) or not search_results:
        raise ValueError(f"Tavily returned no search results for: {query}")

    alert_lines = []
    for result in search_results:
        if not isinstance(result, dict):
            raise TypeError("A Tavily search result was not an object.")

        title = result.get("title", "")
        content = result.get("content", "")
        url = result.get("url", "")
        if not isinstance(title, str) or not isinstance(content, str):
            raise TypeError("Tavily result titles and content must be text.")
        if title or content:
            alert_lines.append(f"- {title}: {content} (Source: {url})")

    if not alert_lines:
        raise ValueError(f"Tavily returned no readable result text for: {query}")

    return {
        "alert_text": f"Live search results for '{query}':\n"
        + "\n".join(alert_lines)
    }


def parse_alert(state: AgentState) -> dict[str, dict[str, str | int]]:
    """Extract the four required disruption fields using structured LLM output.

    Inputs: Workflow state containing alert_text.
    Outputs: The event field containing a strictly validated DisruptionEvent.
    """
    alert_text = state.get("alert_text", "").strip()
    if not alert_text:
        raise ValueError(
            "Provide alert_text or choose live_search as the alert source."
        )

    shipments = load_dataset("shipments.csv")
    known_regions = sorted(
        set(shipments["origin_port"].dropna().astype(str))
        | set(shipments["destination_region"].dropna().astype(str))
    )

    parser_prompt = (
        "Extract a supply-chain disruption as structured data. "
        "Use an event_type from port_congestion, weather, labor_action, "
        "customs_delay, infrastructure_failure, or other. "
        "Use a severity from low, moderate, high, or critical. "
        "Set estimated_delay_days to a non-negative whole number. "
        "Prefer an exact affected_region label from this dataset list: "
        f"{known_regions}. "
        "Do not invent a delay when none is stated; use 0."
    )
    parsed_event = _create_chat_model().with_structured_output(
        DisruptionEvent
    ).invoke(
        [
            ("system", parser_prompt),
            ("human", alert_text),
        ]
    )
    if not isinstance(parsed_event, DisruptionEvent):
        raise TypeError("The alert parser did not return a DisruptionEvent.")

    return {"event": parsed_event.model_dump(mode="json")}


def analyze_shipments(state: AgentState) -> dict[str, object]:
    """Filter at-risk shipments and calculate revenue and SLA exposure.

    Inputs: Workflow state containing a validated event.
    Outputs: Updated shipment records and an impact_summary model.
    """
    event_data = state.get("event")
    if event_data is None:
        raise ValueError(
            "The disruption event must be parsed before shipment analysis."
        )
    event = DisruptionEvent.model_validate(event_data)

    shipments = load_dataset("shipments.csv")
    at_risk_shipments = find_at_risk_shipments(shipments, event)
    impact_summary = summarize_impact(at_risk_shipments)

    return {
        "at_risk_shipments": at_risk_shipments.to_dict(orient="records"),
        "impact_summary": impact_summary.model_dump(mode="json"),
    }


def simulate_routes(state: AgentState) -> dict[str, object]:
    """Calculate and rank the three route cost/delay trade-offs.

    Inputs: Workflow state containing the event and at-risk shipment records.
    Outputs: Updated rerouting_options with exact Python-calculated metrics.
    """
    event_data = state.get("event")
    shipment_records = state.get("at_risk_shipments")
    if event_data is None or shipment_records is None:
        raise ValueError(
            "Parse the event and analyze shipments before route simulation."
        )

    event = DisruptionEvent.model_validate(event_data)
    at_risk_shipments = pd.DataFrame(shipment_records)
    alternate_routes = load_dataset("alternate_routes.csv")
    rerouting_options = simulate_rerouting_options(
        at_risk_shipments,
        alternate_routes,
        event,
    )
    return {
        "rerouting_options": [
            option.model_dump(mode="json") for option in rerouting_options
        ]
    }


def write_recommendation(state: AgentState) -> dict[str, str]:
    """Ask the LLM to write a short memo from already-calculated exact metrics.

    Inputs: Workflow state containing the event, impact summary, and ranked routes.
    Outputs: A recommendation_memo string that cites the supplied values.
    """
    event_data = state.get("event")
    impact_data = state.get("impact_summary")
    option_data = state.get("rerouting_options")
    if event_data is None or impact_data is None or option_data is None:
        raise ValueError(
            "Impact and route results are required before writing the memo."
        )

    event = DisruptionEvent.model_validate(event_data)
    impact = ImpactSummary.model_validate(impact_data)
    options = [ReroutingOption.model_validate(option) for option in option_data]
    option_lines = [
        (
            f"Rank {option.rank}: {option.option_name}; "
            f"added cost ${option.added_cost_usd:,.2f}; "
            f"average delivery delay {option.delivery_delay_days:.2f} days."
        )
        for option in options
    ]
    facts = "\n".join(
        [
            f"Event: {event.event_type} in {event.affected_region}.",
            f"Severity: {event.severity}; estimated disruption delay: "
            f"{event.estimated_delay_days} days.",
            f"At-risk shipments: {impact.at_risk_shipment_count}.",
            f"Revenue at risk: ${impact.revenue_at_risk_usd:,.2f}.",
            f"Potential SLA penalties: ${impact.sla_penalty_at_risk_usd:,.2f}.",
            "Shipments projected late without rerouting: "
            f"{impact.late_shipment_count}.",
            "Ranked options:",
            *option_lines,
        ]
    )
    response = _create_chat_model().invoke(
        [
            (
                "system",
                "Write a concise executive recommendation memo (under 85 words). "
                "Use only the supplied facts. Copy all dollar amounts and day values "
                "exactly; do not calculate, round, or invent metrics. Recommend the "
                "top-ranked option and briefly state its trade-off.",
            ),
            ("human", facts),
        ]
    )
    if not isinstance(response.content, str) or not response.content.strip():
        raise TypeError("The memo model returned no plain-text recommendation.")

    top_option = options[0]
    verified_figures = (
        f"Verified figures: {impact.at_risk_shipment_count} shipments at risk; "
        f"${impact.revenue_at_risk_usd:,.2f} revenue at risk; "
        f"${impact.sla_penalty_at_risk_usd:,.2f} potential SLA penalties; "
        f"{top_option.option_name} adds ${top_option.added_cost_usd:,.2f} "
        f"with {top_option.delivery_delay_days:.2f} average delay days."
    )
    return {
        "recommendation_memo": f"{response.content.strip()}\n\n{verified_figures}"
    }


def request_human_approval(state: AgentState) -> dict[str, dict[str, str | bool]]:
    """Pause the graph until a reviewer supplies a validated decision.

    Inputs: Workflow state containing the memo and route options.
    Outputs: The approval field after the graph resumes with reviewer input.
    """
    memo = state.get("recommendation_memo")
    option_data = state.get("rerouting_options")
    if memo is None or option_data is None:
        raise ValueError(
            "A recommendation and route options are required for approval."
        )

    # LangGraph checkpoints here and returns the resume payload from interrupt().
    resume_payload = interrupt(
        {
            "message": "Review the recommendation and approve or reject the plan.",
            "recommendation_memo": memo,
            "rerouting_options": option_data,
        }
    )
    decision = ApprovalDecision.model_validate(resume_payload)
    return {"approval": decision.model_dump(mode="json")}


def log_decision(state: AgentState) -> dict[str, bool]:
    """Append the human-reviewed decision and exact results to the audit CSV.

    Inputs: Workflow state with the parsed event, impact, options, memo, and approval.
    Outputs: audit_recorded=True after the audit row has been written successfully.
    """
    event_data = state.get("event")
    impact_data = state.get("impact_summary")
    option_data = state.get("rerouting_options")
    memo = state.get("recommendation_memo")
    approval_data = state.get("approval")
    if (
        event_data is None
        or impact_data is None
        or option_data is None
        or memo is None
        or approval_data is None
    ):
        raise ValueError("Cannot audit a decision until the reviewer has responded.")

    event = DisruptionEvent.model_validate(event_data)
    impact = ImpactSummary.model_validate(impact_data)
    options = [ReroutingOption.model_validate(option) for option in option_data]
    approval = ApprovalDecision.model_validate(approval_data)
    audit_record = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "approved": str(approval.approved).lower(),
        "reviewer": approval.reviewer,
        "review_comment": approval.comment,
        "event_type": event.event_type,
        "affected_region": event.affected_region,
        "estimated_delay_days": str(event.estimated_delay_days),
        "severity": event.severity,
        "at_risk_shipment_count": str(impact.at_risk_shipment_count),
        "revenue_at_risk_usd": f"{impact.revenue_at_risk_usd:.2f}",
        "sla_penalty_at_risk_usd": f"{impact.sla_penalty_at_risk_usd:.2f}",
        "recommendation_memo": memo,
        "ranked_options_json": json.dumps(
            [option.model_dump(mode="json") for option in options],
            sort_keys=True,
        ),
    }

    audit_path = DATA_DIR / "audit_trail.csv"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not audit_path.exists() or audit_path.stat().st_size == 0
    with audit_path.open("a", newline="", encoding="utf-8") as audit_file:
        writer = csv.DictWriter(audit_file, fieldnames=AUDIT_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(audit_record)

    return {"audit_recorded": True}
