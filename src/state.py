"""Pydantic data models and shared state for the disruption workflow."""

from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field


EventType = Literal[
    "port_congestion",
    "weather",
    "labor_action",
    "customs_delay",
    "infrastructure_failure",
    "other",
]
Severity = Literal["low", "moderate", "high", "critical"]
AlertSource = Literal["custom", "preset", "live_search"]


class DisruptionEvent(BaseModel):
    """Validated disruption fields extracted from an alert.

    Inputs: Structured output from the alert parser or a validated event payload.
    Outputs: A strict event model that rejects unknown fields and invalid values.
    """

    # Strict validation keeps loosely formatted LLM output out of calculations.
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    event_type: EventType
    affected_region: str = Field(min_length=2, max_length=100)
    estimated_delay_days: int = Field(ge=0, le=90)
    severity: Severity


class ImpactSummary(BaseModel):
    """Summarize exposed shipment revenue and potential SLA penalties.

    Inputs: Calculated shipment counts, revenue, lateness, and penalty exposure.
    Outputs: A validated impact summary for the memo and dashboard.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    at_risk_shipment_count: int = Field(ge=0)
    revenue_at_risk_usd: float = Field(ge=0)
    late_shipment_count: int = Field(ge=0)
    sla_penalty_at_risk_usd: float = Field(ge=0)


class ReroutingOption(BaseModel):
    """Represent one route simulation and its computed cost/delay trade-off.

    Inputs: Route identity, rank, added cost, estimated delay, and shipment count.
    Outputs: A validated option that can be shown and audited without LLM math.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    rank: int = Field(ge=1)
    route_option_id: str = Field(min_length=1)
    option_name: str = Field(min_length=1)
    mode: str = Field(min_length=1)
    added_cost_usd: float
    delivery_delay_days: float = Field(ge=0)
    at_risk_shipment_count: int = Field(ge=0)


class ApprovalDecision(BaseModel):
    """Capture a human's approval or rejection before audit logging.

    Inputs: Approval boolean, reviewer identifier, and optional review comment.
    Outputs: A validated decision record for the workflow state and audit trail.
    """

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    approved: bool
    reviewer: str = Field(min_length=1, max_length=100)
    comment: str = Field(default="", max_length=500)


class AgentState(TypedDict, total=False):
    """Hold input and outputs shared by LangGraph nodes.

    Inputs: Initial alert fields supplied by the UI and partial node updates.
    Outputs: A merged workflow state; each node returns only the fields it changes.
    """

    # LangGraph merges each node's partial dictionary into this shared state.
    alert_source: AlertSource
    alert_text: str
    live_search_query: str
    # Store model dumps so checkpointers can safely serialize workflow state.
    event: dict[str, str | int]
    at_risk_shipments: list[dict[str, object]]
    impact_summary: dict[str, int | float]
    rerouting_options: list[dict[str, str | int | float]]
    recommendation_memo: str
    approval: dict[str, str | bool]
    audit_recorded: bool
