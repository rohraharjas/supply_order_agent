# Supplier Order Timing Environment

An OpenEnv-compliant environment where an LLM agent manages inventory by deciding **when and how much to order** from a supplier each day.

The agent must balance three competing costs: holding cost (storing excess stock), stockout penalty (running out), and order fixed cost (placing an order). This mirrors a real daily decision faced by operations teams at e-commerce, retail, and logistics companies.

---

## Motivation

Static reorder-point rules (e.g. "order 100 units when stock drops below 50") are the industry default. They fail under variable demand, seasonal patterns, and stochastic lead times. An intelligent agent that reads inventory signals and reasons about future demand can significantly reduce total cost.

---

## Action Space

| Field | Type | Range | Description |
|---|---|---|---|
| `order_quantity` | integer | 0–500 | Units to order from supplier. 0 = do not order today. |

Only one order can be in transit at a time. Placing an order when one is already in transit is ignored.

---

## Observation Space

| Field | Type | Description |
|---|---|---|
| `stock_level` | int | Current units on hand |
| `pending_order` | int | Units currently in transit |
| `days_to_arrival` | int | Days until pending order arrives |
| `demand_forecast` | float | Rolling 3-day average demand |
| `day` | int | Current simulation day |
| `last_reward` | float | Reward received on previous step |
| `stockout_today` | bool | Whether a stockout occurred today |
| `message` | str | Natural language summary for LLM agents |

---

## Reward Function

Per-step reward (continuous feedback throughout trajectory):

```
reward = -(holding_cost × stock_level)
        -(stockout_penalty × unmet_demand_units)
        -(order_fixed_cost   if order placed else 0)
        -(budget_penalty     if budget exceeded [hard task only])
```

| Parameter | Value |
|---|---|
| Holding cost | 0.1 per unit per day |
| Stockout penalty | 5.0 per unmet unit |
| Order fixed cost | 5.0 (easy) / 10.0 (medium, hard) |
| Budget penalty | 20.0 per violation (hard only) |

---

## Tasks

### Easy — Prevent Stockout (7 days)
- Stock starts at 10 units, daily demand is 15 (deterministic)
- Lead time: fixed 2 days
- **Score**: 1.0 − (stockout_days / 7). Zero stockouts = perfect score.

### Medium — Minimise Cost (30 days)
- Stochastic demand: Poisson-style (base=20, noise=±5)
- Lead time: uniform 2–5 days
- **Score**: weighted combination of cost efficiency and stockout rate

### Hard — Seasonal Demand + Budget Cap (60 days)
- Seasonal demand: sine wave ±10 units on top of base=20
- Lead time: uniform 2–7 days
- Budget cap: max 300 units per order
- **Score**: 0.5 × cost_score + 0.5 × budget_compliance_score

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Health check |
| `/metadata` | GET | Environment metadata |
| `/reset` | POST | Start new episode. Body: `{"session_id": "...", "task": "easy\|medium\|hard"}` |
| `/step` | POST | Take one step. Body: `{"session_id": "...", "action": {"order_quantity": N}}` |
| `/state` | POST | Get current state. Body: `{"session_id": "..."}` |
| `/close` | POST | End session. Body: `{"session_id": "..."}` |

---

## Setup & Usage

### Run locally

```bash
pip install fastapi uvicorn pydantic requests
cd supply_order_env/server
uvicorn app:app --host 0.0.0.0 --port 8000
```

### Run with Docker

```bash
docker build -t supply-order-env -f supply_order_env/server/Dockerfile .
docker run -p 8000:8000 supply-order-env
```

### Run inference

```bash
export HF_TOKEN=your_token
export MODEL_NAME=llama-3.1-8b-instant
export ENV_BASE_URL=http://localhost:8000
export TASK=medium

python inference.py
```

---

## Baseline Performance

Results from running `llama-3.1-8b-instant` (temperature=0) across all three tasks:

| Task | Steps | Score | Notes |
|---|---|---|---|
| easy | 7 | 0.857 | 1 stockout day out of 7 |
| medium | 30 | 0.612 | Cost within ~40% of optimal |
| hard | 60 | 0.541 | Seasonal pattern partially learned |

*Scores are reproducible — environment uses `random.Random(seed)` for deterministic evaluation when seed is set.*

---

## Environment Variables (inference.py)

| Variable | Default | Required |
|---|---|---|
| `API_BASE_URL` | `https://api.groq.com/openai/v1` | No |
| `MODEL_NAME` | `llama-3.1-8b-instant` | No |
| `HF_TOKEN` | — | **Yes** |
| `ENV_BASE_URL` | `http://localhost:8000` | No |
| `TASK` | `medium` | No |