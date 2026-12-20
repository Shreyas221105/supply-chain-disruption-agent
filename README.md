# supply-chain-disruption-agent
Stateful AI decision-support agent built with LangGraph and Pandas that detects supply chain disruptions, simulates cost vs. delay rerouting options, and logs human-approved decisions.
# Supply Chain Disruption & Re-Planning Agent

A stateful AI decision-support control tower that helps logistics and supply chain teams respond to disruptions (port closures, weather delays, supplier bottlenecks) in seconds instead of hours.

Instead of just answering questions like a basic chatbot, this agent **detects the disruption, analyzes impacted orders, simulates ranked rerouting options using deterministic math, and pauses for human approval** before logging the final decision.

![Demo Placeholder](assets/demo.gif)
<!-- Tip: Replace this line with a 30–60 second screen recording GIF of your Streamlit dashboard! -->

---

## Why This Matters
When a port shuts down or a route is delayed, planners normally scramble through emails, news feeds, and spreadsheets—often defaulting to expensive emergency air freight for every order.

This project solves that operational bottleneck by:
- **Compressing response time** from hours of manual spreadsheet checks to seconds.
- **Protecting profit margins** by comparing exact **Added Cost ($)** vs. **Delivery Delay (Days)** per option.
- **Ensuring reliability & trust** by keeping all financial math strictly in **Pandas** (no LLM hallucinations) and requiring a **human-in-the-loop** approval step with an audit trail.

---

## Architecture & Workflow

The application is built as a stateful **LangGraph** workflow:

1. **Disruption Detector Node:** Parses raw text alerts, preset scenarios, or live **Tavily Search** results into a strict **Pydantic** schema (`event_type`, `affected_region`, `estimated_delay_days`, `severity`).
2. **Impact Analysis Node:** Queries relational CSV datasets (`shipments.csv`, `inventory.csv`) using **Pandas** to identify at-risk orders, revenue exposure, and SLA breaches.
3. **Option Generator Node:** Deterministically simulates 3 fallback strategies:
   - *Option A:* Expedited Air Freight (lowest delay, highest cost)
   - *Option B:* Alternate Sea Port / Carrier (balanced trade-off)
   - *Option C:* Regional Buffer Warehouse (lowest cost, reduces safety stock)
4. **Scoring & Ranking Node:** Ranks options based on configurable business weights (Cost vs. Delay vs. Risk).
5. **Executive Summary & Human-in-the-Loop Node:** An LLM generates a concise recommendation memo citing the exact simulated numbers, then pauses via a LangGraph checkpointer until the user clicks **Approve & Execute**.

---

## Tech Stack
- **Language:** Python 3.11+
- **Agent Orchestration:** LangGraph (`SqliteSaver` for human-in-the-loop state persistence)
- **LLM & Structured Output:** Gemini API / OpenAI API + Pydantic
- **Data & Simulation:** Pandas (deterministic cost, delay, and SLA calculations)
- **Live Disruption Signals:** Tavily Search API *(optional—runs offline with preset scenarios)*
- **Frontend & Visualization:** Streamlit + Plotly

---

## Project Structure

```text
supply-chain-disruption-agent/
├── data/
│   ├── shipments.csv          # Active shipments across major global ports
│   ├── inventory.csv          # Warehouse stock & safety thresholds
│   ├── alternate_routes.csv   # Cost/time matrix for fallback options
│   └── sample_alerts.json     # Realistic preset disruption scenarios
├── src/
│   ├── state.py               # TypedDict / Pydantic schemas for LangGraph state
│   ├── simulator.py           # Deterministic Pandas impact & cost-vs-delay math
│   ├── nodes.py               # LangGraph workflow nodes
│   └── graph.py               # Workflow compilation & persistence
├── generate_data.py           # Script to generate synthetic datasets
├── app.py                     # Streamlit dashboard & Plotly trade-off charts
├── requirements.txt
└── .env.example
