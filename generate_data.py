"""Generate deterministic synthetic data for the supply-chain control tower."""

import csv
import json
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

PORTS = [
    "Mundra",
    "Nhava Sheva",
    "Singapore",
    "Rotterdam",
    "Los Angeles",
]

PRODUCTS = ["SOLAR-PANEL", "BATTERY-PACK", "INVERTER", "EV-CHARGER"]

SHIPMENT_FIELDS = [
    "shipment_id",
    "order_id",
    "customer",
    "origin_port",
    "destination_region",
    "sku",
    "quantity_units",
    "unit_price_usd",
    "revenue_usd",
    "base_freight_cost_usd",
    "baseline_transit_days",
    "promised_delivery_days",
    "sla_penalty_per_day_usd",
]

INVENTORY_FIELDS = [
    "warehouse_id",
    "warehouse_name",
    "region",
    "sku",
    "on_hand_units",
    "safety_stock_level",
]

ROUTE_FIELDS = [
    "route_option_id",
    "option_name",
    "mode",
    "cost_multiplier",
    "transit_days",
]

WAREHOUSES = [
    {"warehouse_id": "WH-MUM", "warehouse_name": "Mumbai Buffer", "region": "India"},
    {
        "warehouse_id": "WH-RTM",
        "warehouse_name": "Rotterdam Hub",
        "region": "Europe",
    },
    {
        "warehouse_id": "WH-LAX",
        "warehouse_name": "Los Angeles Hub",
        "region": "North America",
    },
]

DESTINATION_REGIONS = {
    "Mundra": "India",
    "Nhava Sheva": "India",
    "Singapore": "Southeast Asia",
    "Rotterdam": "Europe",
    "Los Angeles": "North America",
}


def build_shipments() -> list[dict[str, object]]:
    """Create 40 repeatable shipment records across five origin ports.

    Inputs: None; values are derived from the module-level port and product lists.
    Outputs: Shipment dictionaries with order revenue, freight, transit, and SLA data.
    """
    shipments = []
    base_transit_days_by_port = {
        "Mundra": 18,
        "Nhava Sheva": 16,
        "Singapore": 14,
        "Rotterdam": 22,
        "Los Angeles": 24,
    }

    for shipment_index in range(40):
        port = PORTS[shipment_index % len(PORTS)]
        sku = PRODUCTS[shipment_index % len(PRODUCTS)]
        quantity_units = 40 + (shipment_index % 9) * 10
        unit_price_usd = 180 + (shipment_index % 7) * 35
        baseline_transit_days = base_transit_days_by_port[port] + (
            shipment_index % 3
        )

        # Keep order value explicit so downstream impact summaries avoid re-deriving it.
        shipments.append(
            {
                "shipment_id": f"SHP-{1001 + shipment_index}",
                "order_id": f"ORD-{2001 + shipment_index}",
                "customer": f"Customer {(shipment_index % 8) + 1:02d}",
                "origin_port": port,
                "destination_region": DESTINATION_REGIONS[port],
                "sku": sku,
                "quantity_units": quantity_units,
                "unit_price_usd": unit_price_usd,
                "revenue_usd": quantity_units * unit_price_usd,
                "base_freight_cost_usd": 500 + (shipment_index % 6) * 175,
                "baseline_transit_days": baseline_transit_days,
                "promised_delivery_days": baseline_transit_days
                - (shipment_index % 2),
                "sla_penalty_per_day_usd": 125 + (shipment_index % 5) * 25,
            }
        )

    return shipments


def build_inventory() -> list[dict[str, object]]:
    """Create stock levels for every product at three regional warehouses.

    Inputs: None; values are derived from the module-level warehouse and product lists.
    Outputs: Inventory dictionaries with on-hand and safety-stock quantities.
    """
    inventory = []

    for warehouse_index, warehouse in enumerate(WAREHOUSES):
        for product_index, sku in enumerate(PRODUCTS):
            inventory.append(
                {
                    "warehouse_id": warehouse["warehouse_id"],
                    "warehouse_name": warehouse["warehouse_name"],
                    "region": warehouse["region"],
                    "sku": sku,
                    "on_hand_units": 180 + warehouse_index * 45 + product_index * 30,
                    "safety_stock_level": 70 + warehouse_index * 10 + product_index * 5,
                }
            )

    return inventory


def build_alternate_routes() -> list[dict[str, object]]:
    """Describe the three rerouting choices and their cost/transit assumptions.

    Inputs: None.
    Outputs: Route dictionaries; transit_days is the estimated route duration.
    """
    return [
        {
            "route_option_id": "AIR",
            "option_name": "Expedited Air Freight",
            "mode": "Air",
            "cost_multiplier": 2.8,
            "transit_days": 4,
        },
        {
            "route_option_id": "SEA",
            "option_name": "Alternate Sea Port",
            "mode": "Sea",
            "cost_multiplier": 1.25,
            "transit_days": 18,
        },
        {
            "route_option_id": "BUFFER",
            "option_name": "Regional Buffer Warehouse",
            "mode": "Warehouse transfer",
            "cost_multiplier": 1.45,
            "transit_days": 8,
        },
    ]


def build_sample_alerts() -> list[dict[str, str]]:
    """Return five fictional disruption alerts for dashboard demos.

    Inputs: None.
    Outputs: Alert dictionaries containing a stable ID, title, and readable alert text.
    """
    return [
        {
            "id": "ALERT-001",
            "title": "Mundra port congestion",
            "text": (
                "Fictional training alert: Severe congestion at Mundra port is "
                "expected to delay outbound shipments by 7 days."
            ),
        },
        {
            "id": "ALERT-002",
            "title": "Nhava Sheva customs backlog",
            "text": (
                "Fictional training alert: A customs processing backlog near "
                "Nhava Sheva may delay shipments by 4 days; severity is moderate."
            ),
        },
        {
            "id": "ALERT-003",
            "title": "Singapore Strait weather disruption",
            "text": (
                "Fictional training alert: Severe weather around Singapore is "
                "expected to add 5 days to affected vessel schedules."
            ),
        },
        {
            "id": "ALERT-004",
            "title": "Rotterdam terminal labor action",
            "text": (
                "Fictional training alert: A labor action at Rotterdam terminal "
                "is expected to delay inbound containers by 6 days."
            ),
        },
        {
            "id": "ALERT-005",
            "title": "Los Angeles berth closure",
            "text": (
                "Fictional training alert: A berth closure at Los Angeles port "
                "could delay inbound shipments by 9 days; severity is critical."
            ),
        },
    ]


def write_csv(
    file_path: Path,
    fieldnames: list[str],
    rows: list[dict[str, object]],
) -> None:
    """Write rows to a UTF-8 CSV using a fixed, documented column order.

    Inputs: Destination path, ordered CSV field names, and row dictionaries.
    Outputs: None; creates or replaces the requested CSV file.
    """
    with file_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(file_path: Path, payload: object) -> None:
    """Write JSON data with indentation for easy inspection and editing.

    Inputs: Destination path and a JSON-serializable payload.
    Outputs: None; creates or replaces the requested JSON file.
    """
    with file_path.open("w", encoding="utf-8") as json_file:
        json.dump(payload, json_file, indent=2)
        json_file.write("\n")


def main() -> None:
    """Generate all demo datasets under the project's data directory.

    Inputs: None; uses the project-relative DATA_DIR path.
    Outputs: None; writes four files and prints their locations.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    datasets = [
        ("shipments.csv", SHIPMENT_FIELDS, build_shipments()),
        ("inventory.csv", INVENTORY_FIELDS, build_inventory()),
        ("alternate_routes.csv", ROUTE_FIELDS, build_alternate_routes()),
    ]

    for file_name, fieldnames, rows in datasets:
        file_path = DATA_DIR / file_name
        write_csv(file_path, fieldnames, rows)
        print(f"Generated {file_path}")

    alerts_path = DATA_DIR / "sample_alerts.json"
    write_json(alerts_path, build_sample_alerts())
    print(f"Generated {alerts_path}")


if __name__ == "__main__":
    main()
