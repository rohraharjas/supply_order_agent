# Supplier Order Timing — OpenEnv Environment

> Multi-SKU, multi-supplier inventory management for LLM agents.
> Built for the Meta OpenEnv Hackathon.

---

## Overview

Real procurement teams make this decision every day: *which supplier do I order from, how much, and when?* Get it wrong and you either run out of stock (lost revenue, angry customers) or overstock (cash tied up, storage costs). Static reorder-point rules — the industry default — fail under variable demand, seasonal patterns, and unreliable suppliers.

This environment puts an LLM agent in the seat of a procurement manager. The agent observes live inventory signals across 3 SKUs and 8 suppliers, and must decide daily: place an order or not, from which supplier, and how many units. Each supplier has a different unit cost, lead time, reliability score, and minimum order quantity — forcing the agent to reason about tradeoffs, not just thresholds.

This problem class does not exist in the current OpenEnv catalog. It fills a real gap for evaluating multi-step reasoning under uncertainty in a logistics domain.

---

## SKUs and Suppliers

### SKUs

| SKU | Name | Base Demand | Holding Cost | Stockout Penalty | Character |
|---|---|---|---|---|---|
| SKU-A | Standard Widget | 25 units/day | $0.10/unit/day | $5.00/unit | Fast-mover, steady demand |
| SKU-B | Premium Component | 8 units/day | $0.40/unit/day | $15.00/unit | Slow-mover, critical — stockout is very expensive |
| SKU-C | Seasonal Goods | 15 units/day ±12 seasonal | $0.08/unit/day | $4.00/unit | Demand spikes monthly, hardest to anticipate |

### Suppliers (per SKU)

**SKU-A — 3 suppliers:**

| Supplier | Unit Cost | Lead Time | Reliability | MOQ |
|---|---|---|---|---|
| SUP-A1 GlobalBulk Ltd | $4.50 | 5–10 days | 75% | 100 |
| SUP-A2 FastTrack Supplies | $6.80 | 2–4 days | 97% | 20 |
| SUP-A3 LocalDepot Co | $5.90 | 1–3 days | 90% | 50 |

**SKU-B — 2 suppliers:**

| Supplier | Unit Cost | Lead Time | Reliability | MOQ |
|---|---|---|---|---|
| SUP-B1 EcoSource Partners | $12.00 | 7–14 days | 70% | 50 |
| SUP-B2 PremiumDirect Inc | $18.50 | 2–3 days | 99% | 10 |

**SKU-C — 3 suppliers:**

| Supplier | Unit Cost | Lead Time | Reliability | MOQ |
|---|---|---|---|---|
| SUP-C1 SeasonalWholesale | $3.20 | 6–12 days | 65% | 200 |
| SUP-C2 RegionalHub Ltd | $5.10 | 3–6 days | 88% | 100 |
| SUP-C3 ExpressGlobal | $7.90 | 1–2 days | 98% | 20 |

Reliability < 100% means there is a chance the order arrives 2 days late. Only one order per SKU can be in transit at a time.

---

## Action Space

The agent submits a list of order lines each day — one per SKU it wants to replenish. It may order 0, 1, 2, or all 3 SKUs in a single step.

```json
{
  "orders": [
    {"sku_id": "SKU-A", "supplier_id": "SUP-A2", "quantity": 150},
    {"sku_id": "SKU-C", "supplier_id": "SUP-C1", "quantity": 300}
  ]
}
```

An empty list means no orders placed today. Ordering below a supplier's MOQ is automatically raised to MOQ. Ordering above max capacity is clamped.

---

## Observation Space

Each step returns a full snapshot of all active SKUs:

```json
{
  "day": 12,
  "episode_length": 30,
  "budget_cap": null,
  "last_step_reward": -47.30,
  "last_step_cost_breakdown": {
    "holding": 12.50,
    "stockout": 25.00,
    "procurement": 0.00,
    "order_fixed": 0.00,
    "budget_penalty": 0.00
  },
  "skus": [
    {
      "sku_id": "SKU-A",
      "sku_name": "Standard Widget (fast-mover)",
      "stock_level": 42,
      "pending_order_qty": 150,
      "days_to_arrival": 2,
      "demand_forecast": 24.7,
      "stockout_today": false,
      "available_suppliers": [...]
    }
  ],
  "message": "Day 12/30. SKU-A: stock=42, order of 150 arriving in 2d | SKU-B: stock=5, ⚠ STOCKOUT | ..."
}
```

The `message` field is a pre-formatted natural language summary suitable for direct inclusion in an LLM prompt.

---

## Reward Function

Reward is emitted every step — continuous signal throughout the trajectory, not just at episode end.

```
reward = -(holding_cost × stock_level)          # per SKU
       - (stockout_penalty × unmet_units)        # per SKU
       - (order_fixed_cost × orders_placed)      # per order line
       - (budget_penalty × budget_violations)    # hard task only
```

Costs vary by SKU (see table above). Order fixed cost: $5 (easy), $10 (medium/hard). Budget penalty: $25 per violation on hard task.

This reward structure creates a genuine tradeoff — the agent cannot simply overstock to avoid stockouts because holding costs accumulate, and it cannot order every day because fixed costs add up.

---

## Tasks

### Easy — Prevent Stockout (14 days)

- **SKUs active:** SKU-A only
- **Initial stock:** 30 units (demand is 25/day — agent has ~1 day before stockout)
- **Demand:** deterministic, 25 units/day
- **Lead time:** fixed 2 days (SUP-A1 through SUP-A3 differ on cost)
- **Budget cap:** none
- **Grader:** `score = 1 - (stockout_days / 14)`, weighted 60% cost efficiency + 40% stockout rate. Score in (0.01, 0.99).
- **What makes it hard:** agent must act on day 1 or it will stockout before any order arrives.

### Medium — Minimise Total Cost (30 days)

- **SKUs active:** SKU-A, SKU-B, SKU-C
- **Demand:** stochastic (Gaussian noise ±5 units around base demand)
- **Lead time:** variable, 2–5 days depending on supplier
- **Budget cap:** none
- **Grader:** 50% cost efficiency + 30% weighted stockout rate (weighted by SKU penalty) + 20% supplier cost efficiency (did agent choose cheap suppliers where safe?). Score in (0.01, 0.99).
- **What makes it hard:** SKU-B has a $15 stockout penalty but $18.50 fast supplier — agent must decide when the premium is worth it.

### Hard — Seasonal Demand + Budget Cap (60 days)

- **SKUs active:** SKU-A, SKU-B, SKU-C
- **Demand:** SKU-C has ±12 unit seasonal sine wave on 30-day cycle — demand swings between 3 and 27 units/day
- **Lead time:** 2–7 days, with reliability as low as 65% (SUP-C1)
- **Budget cap:** $500 per order line (unit_cost × quantity ≤ $500)
- **Grader:** 40% cost + 25% weighted stockout + 20% budget compliance + 15% lead-time anticipation (did agent order before peak demand, not during it?). Score in (0.01, 0.99).
- **What makes it hard:** the budget cap prevents bulk ordering from cheap suppliers — agent must split orders across days, which conflicts with the one-order-per-SKU-in-transit constraint.

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `GET /health` | GET | Health check — returns `{"status": "ok"}` |
| `GET /metadata` | GET | Environment metadata and SKU catalog |
| `GET /tasks` | GET | List all 3 tasks with difficulty and score range |
| `POST /reset` | POST | Start a new episode. Body: `{"session_id": "x", "task": "easy\|medium\|hard"}` |
| `POST /step` | POST | Take one step. Body: `{"session_id": "x", "action": {"orders": [...]}}` |
| `POST /state` | POST | Get full episode state. Body: `{"session_id": "x"}` |
| `POST /grade` | POST | Get current grader score. Body: `{"session_id": "x"}` |
| `POST /close` | POST | End session and clean up. Body: `{"session_id": "x"}` |

---

## Setup & Usage

### Run locally

```bash
pip install fastapi uvicorn pydantic requests openai
cd supplier_order_env/server
uvicorn app:app --host 0.0.0.0 --port 8000
```

Verify it works:
```bash
curl http://localhost:8000/health
curl http://localhost:8000/tasks
```

### Run with Docker

```bash
docker build -t supplier-order-env -f supplier_order_env/server/Dockerfile .
docker run -p 8000:8000 supplier-order-env
```

### Run inference (baseline)

```bash
# Required
export HF_TOKEN=your_huggingface_token

# Optional — defaults shown
export API_BASE_URL=https://api.openai.com/v1
export MODEL_NAME=gpt-4o-mini
export ENV_BASE_URL=https://YOUR-HF-USERNAME-supplier-order-env.hf.space
export TASK=medium

python inference.py
```

`inference.py` must be in the root directory. It reads `ENV_BASE_URL` to connect to the environment server — this must point to your deployed HF Space, not localhost, when run by the evaluation portal.

---

## Environment Variables

| Variable | Default | Required | Description |
|---|---|---|---|
| `HF_TOKEN` | — | Yes | HuggingFace API token — used as LLM API key |
| `API_BASE_URL` | `https://api.openai.com/v1` | No | LLM API endpoint |
| `MODEL_NAME` | `gpt-4o-mini` | No | Model identifier |
| `ENV_BASE_URL` | *(your HF Space URL)* | No | URL of the deployed environment server |
| `TASK` | `medium` | No | Task to run: `easy`, `medium`, or `hard` |
| `SESSION_ID` | `inference-session` | No | Session identifier for the env server |

---

## Project Structure

```
supply_order_env/
├── __init__.py
├── catalog.py                        # SKU and supplier definitions
├── grader.py                         # Normalized graders per task, score in (0.01, 0.99)
├── models.py                         # Pydantic models: Action, Observation, State
├── openenv.yaml                      # OpenEnv manifest (spec_version: 1)
├── README.md
├── Dockerfile
├── inference.py                          # Baseline inference script
└── server/
    ├── __init__.py
    ├── app.py                        # FastAPI server with all endpoints
    ├── supply_order_env_environment.py       # Core simulation logic
    └── requirements.txt
```

---

## License

MIT