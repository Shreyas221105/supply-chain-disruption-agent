"""Pandas calculations for shipment impact and rerouting comparisons."""

from pathlib import Path

import pandas as pd

from src.state import DisruptionEvent, ImpactSummary, ReroutingOption


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"


def load_dataset(file_name: str) -> pd.DataFrame:
    """Read one generated CSV dataset from the project's data directory.

    Inputs: CSV file name relative to the data directory.
    Outputs: A Pandas DataFrame with the file's rows and inferred column types.
    """
    file_path = DATA_DIR / file_name
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {file_path}. Run generate_data.py first."
        )

    return pd.read_csv(file_path)


def find_at_risk_shipments(
    shipments: pd.DataFrame,
    event: DisruptionEvent,
) -> pd.DataFrame:
    """Filter shipments whose origin port or destination matches the event region.

    Inputs: Shipment rows and a validated disruption event.
    Outputs: A copied DataFrame with matching shipments and projected late days.
    """
    required_columns = {
        "origin_port",
        "destination_region",
        "baseline_transit_days",
        "promised_delivery_days",
    }
    missing_columns = required_columns.difference(shipments.columns)
    if missing_columns:
        raise ValueError(
            f"Shipment dataset is missing columns: {sorted(missing_columns)}"
        )

    region = event.affected_region.strip()
    # Disable regex matching so region names are treated as literal text.
    matching_origins = shipments["origin_port"].astype("string").str.contains(
        region,
        case=False,
        regex=False,
        na=False,
    )
    matching_destinations = (
        shipments["destination_region"]
        .astype("string")
        .str.contains(region, case=False, regex=False, na=False)
    )
    at_risk_shipments = shipments.loc[
        matching_origins | matching_destinations
    ].copy()

    # Annotate the filtered copy so the source dataset stays unchanged.
    projected_delivery_days = (
        at_risk_shipments["baseline_transit_days"] + event.estimated_delay_days
    )
    at_risk_shipments["unmitigated_late_days"] = (
        projected_delivery_days - at_risk_shipments["promised_delivery_days"]
    ).clip(lower=0)

    return at_risk_shipments


def summarize_impact(at_risk_shipments: pd.DataFrame) -> ImpactSummary:
    """Calculate revenue and SLA exposure for the filtered shipments.

    Inputs: At-risk shipment rows, including unmitigated_late_days.
    Outputs: A validated count, revenue total, late-shipment count, and penalty total.
    """
    required_columns = {
        "revenue_usd",
        "sla_penalty_per_day_usd",
        "unmitigated_late_days",
    }
    missing_columns = required_columns.difference(at_risk_shipments.columns)
    if missing_columns:
        raise ValueError(
            f"At-risk shipment data is missing columns: {sorted(missing_columns)}"
        )

    late_days = at_risk_shipments["unmitigated_late_days"]
    penalty_per_shipment = (
        at_risk_shipments["sla_penalty_per_day_usd"] * late_days
    )

    return ImpactSummary(
        at_risk_shipment_count=len(at_risk_shipments),
        revenue_at_risk_usd=round(float(at_risk_shipments["revenue_usd"].sum()), 2),
        late_shipment_count=int((late_days > 0).sum()),
        sla_penalty_at_risk_usd=round(float(penalty_per_shipment.sum()), 2),
    )


def simulate_rerouting_options(
    at_risk_shipments: pd.DataFrame,
    alternate_routes: pd.DataFrame,
    event: DisruptionEvent,
) -> list[ReroutingOption]:
    """Compute and rank route cost and delivery-delay estimates in Python.

    Inputs: At-risk shipments, route assumptions, and the parsed disruption event.
    Outputs: Route options ranked by lowest delay, then lowest added cost.
    """
    if at_risk_shipments.empty:
        raise ValueError("Cannot simulate rerouting without at-risk shipments.")
    if alternate_routes.empty:
        raise ValueError("The alternate-routes dataset does not contain any options.")

    required_shipment_columns = {
        "base_freight_cost_usd",
        "promised_delivery_days",
    }
    missing_shipment_columns = required_shipment_columns.difference(
        at_risk_shipments.columns
    )
    if missing_shipment_columns:
        raise ValueError(
            f"At-risk shipment data is missing columns: "
            f"{sorted(missing_shipment_columns)}"
        )

    required_route_columns = {
        "route_option_id",
        "option_name",
        "mode",
        "cost_multiplier",
        "transit_days",
    }
    missing_route_columns = required_route_columns.difference(
        alternate_routes.columns
    )
    if missing_route_columns:
        raise ValueError(
            f"Alternate-routes data is missing columns: "
            f"{sorted(missing_route_columns)}"
        )

    candidates: list[dict[str, str | float | int]] = []
    for _, route in alternate_routes.iterrows():
        cost_multiplier = float(route["cost_multiplier"])
        if cost_multiplier <= 0:
            raise ValueError(
                f"Route {route['route_option_id']} has a non-positive cost multiplier."
            )

        # This is deterministic arithmetic: no model is asked to estimate costs.
        added_cost_usd = (
            at_risk_shipments["base_freight_cost_usd"] * (cost_multiplier - 1)
        ).sum()
        # Compare rerouted time plus disruption delay with delivery promises.
        projected_route_days = (
            float(route["transit_days"]) + event.estimated_delay_days
        )
        late_days = (
            projected_route_days - at_risk_shipments["promised_delivery_days"]
        ).clip(lower=0)

        candidates.append(
            {
                "route_option_id": str(route["route_option_id"]),
                "option_name": str(route["option_name"]),
                "mode": str(route["mode"]),
                "added_cost_usd": round(float(added_cost_usd), 2),
                "delivery_delay_days": round(float(late_days.mean()), 2),
                "at_risk_shipment_count": len(at_risk_shipments),
            }
        )

    # Delivery speed is the primary ranking criterion; cost breaks ties.
    candidates.sort(
        key=lambda option: (
            float(option["delivery_delay_days"]),
            float(option["added_cost_usd"]),
        )
    )

    return [
        ReroutingOption(rank=rank, **candidate)
        for rank, candidate in enumerate(candidates, start=1)
    ]
