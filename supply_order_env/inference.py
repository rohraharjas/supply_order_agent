"""
Supplier Order Timing — Inference Script
OpenEnv Hackathon submission

Stdout format (exact):
  [START] task=<task> env=supplier_order model=<model>
  [STEP] step=<n> action=<action> reward=<r> done=<bool> error=<msg|null>
  [END] success=<bool> steps=<n> rewards=<r1,r2,...>
"""

from __future__ import annotations

import json
import os
import re
import sys
import requests
from openai import OpenAI

API_KEY = os.getenv("API_KEY")

API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct"
TASK_NAME = os.getenv("MY_ENV_V4_TASK", "echo")
BENCHMARK = os.getenv("MY_ENV_V4_BENCHMARK", "my_env_v4")
TEMPERATURE = 0.7
MAX_TOKENS = 150
HF_TOKEN = os.getenv("HF_TOKEN")
ENV_BASE_URL = os.getenv("ENV_BASE_URL", "https://harjasrohra-supply-order-env.hf.space")
TASK = os.getenv("TASK", "medium")
SESSION_ID = os.getenv("SESSION_ID", "inference-session")

if HF_TOKEN is None:
    raise ValueError("HF_TOKEN environment variable is required")
# API_BASE_URL = os.getenv("API_BASE_URL", "https://api.groq.com/openai/v1")
# MODEL_NAME   = os.getenv("MODEL_NAME", "llama-3.1-8b-instant")
# HF_TOKEN     = os.getenv("HF_TOKEN")
# API_KEY      = os.getenv("GROQ_API_KEY")
# ENV_BASE_URL = os.getenv("ENV_BASE_URL", "http://localhost:8000")
# TASK         = os.getenv("TASK", "medium")
# SESSION_ID   = os.getenv("SESSION_ID", "inference-session")

def getClient() -> OpenAI:
    return OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

SYSTEM_PROMPT = """You are an expert procurement manager for a multi-product supply chain.
 
Each day you observe inventory levels for multiple SKUs and must decide:
1. Which SKUs need replenishment
2. Which supplier to use for each (consider cost, lead time, reliability, MOQ)
3. How many units to order
 
Key rules:
- Only ONE order per SKU can be in transit at a time
- Each supplier has a minimum order quantity (MOQ) — ordering below MOQ is raised to MOQ automatically
- Cheaper suppliers have longer, less reliable lead times
- Premium suppliers cost more but arrive faster and reliably
- On the hard task there is a budget cap per order line (unit_cost × quantity must be ≤ cap)
- Holding excess stock costs money — don't over-order
- Stockouts cost significantly more than holding costs — prioritise availability
 
Respond ONLY with a valid JSON array of order decisions.
Each item must have: {"sku_id": "SKU-X", "supplier_id": "SUP-XX", "quantity": N}
To order nothing, respond with: []
 
Examples of valid responses:
[{"sku_id": "SKU-A", "supplier_id": "SUP-A2", "quantity": 100}]
[{"sku_id": "SKU-A", "supplier_id": "SUP-A1", "quantity": 200}, {"sku_id": "SKU-B", "supplier_id": "SUP-B2", "quantity": 30}]
[]
 
Do not include any explanation, markdown, or extra text. Only the JSON array."""
 
 
# ---------------------------------------------------------------------------
# Env HTTP helpers
# ---------------------------------------------------------------------------
 
def env_reset(task: str) -> dict:
    r = requests.post(
        f"{ENV_BASE_URL}/reset",
        json={"session_id": SESSION_ID, "task": task},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()
 
 
def env_step(orders: list[dict]) -> dict:
    r = requests.post(
        f"{ENV_BASE_URL}/step",
        json={"session_id": SESSION_ID, "action": {"orders": orders}},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()
 
 
def env_close() -> None:
    try:
        requests.post(f"{ENV_BASE_URL}/close", json={"session_id": SESSION_ID}, timeout=10)
    except Exception:
        pass
 
 
# ---------------------------------------------------------------------------
# Build LLM prompt from observation
# ---------------------------------------------------------------------------
 
def build_user_prompt(obs: dict, step_num: int) -> str:
    lines = [
        f"Day {obs['day']} of {obs['episode_length']}.",
        f"Last step reward: {obs['last_step_reward']:.2f}",
    ]
    if obs.get("budget_cap"):
        lines.append(f"Budget cap per order line: ${obs['budget_cap']:.0f} (unit_cost × quantity must be ≤ this)")
    lines.append("")
    lines.append("Current inventory:")
 
    for sku in obs.get("skus", []):
        lines.append(f"\n  {sku['sku_id']} — {sku['sku_name']}")
        lines.append(f"    Stock: {sku['stock_level']} units | Forecast demand: {sku['demand_forecast']}/day")
        if sku["pending_order_qty"] > 0:
            lines.append(f"    Pending order: {sku['pending_order_qty']} units arriving in {sku['days_to_arrival']} day(s) — DO NOT order again for this SKU")
        else:
            lines.append(f"    No order in transit — can place order now")
        if sku.get("stockout_today"):
            lines.append(f"    ⚠ STOCKOUT occurred today")
        lines.append(f"    Available suppliers:")
        for sup in sku.get("available_suppliers", []):
            lines.append(
                f"      - {sup['supplier_id']} ({sup['name']}): "
                f"${sup['unit_cost']:.2f}/unit, lead {sup['lead_time_min']}–{sup['lead_time_max']}d, "
                f"reliability {int(sup['reliability']*100)}%, MOQ={sup['moq']}, max={sup['max_order']}"
            )
 
    lines.append("")
    lines.append("Decide your orders for today. Return a JSON array only.")
    return "\n".join(lines)
 
 
# ---------------------------------------------------------------------------
# Get action from LLM
# ---------------------------------------------------------------------------
 
def get_action(obs: dict, step_num: int) -> tuple[list[dict], str | None]:
    prompt = build_user_prompt(obs, step_num)
    try:
        client = getClient()
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=256,
            temperature=0.0,
        )
        raw = response.choices[0].message.content.strip()
 
        # Strip markdown fences if present
        raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()
 
        orders = json.loads(raw)
        if not isinstance(orders, list):
            return [], f"Expected JSON array, got: {type(orders).__name__}"
 
        # Validate each order line
        valid_orders = []
        for item in orders:
            if all(k in item for k in ("sku_id", "supplier_id", "quantity")):
                if item["quantity"] > 0:
                    valid_orders.append({
                        "sku_id": item["sku_id"],
                        "supplier_id": item["supplier_id"],
                        "quantity": int(item["quantity"]),
                    })
        return valid_orders, None
 
    except json.JSONDecodeError as e:
        return [], f"JSON parse error: {e}"
    except Exception as e:
        return [], str(e)
 
 
# ---------------------------------------------------------------------------
# Main episode loop
# ---------------------------------------------------------------------------
 
def run_episode(task: str = "medium") -> None:
    rewards: list[float] = []
    step_num = 0
    success = False
 
    print(f"[START] task={task} env=supplier_order model={MODEL_NAME}", flush=True)
 
    try:
        obs = env_reset(task=task)
 
        while True:
            step_num += 1
            orders, error = get_action(obs, step_num)
 
            result = env_step(orders)
            reward  = result["reward"]
            done    = result["done"]
            obs     = result["observation"]
            info    = result.get("info", {})
 
            rewards.append(reward)
 
            # Compact action string for [STEP] line
            if orders:
                action_str = ";".join(
                    f"{o['sku_id']}:{o['supplier_id']}:qty{o['quantity']}"
                    for o in orders
                )
            else:
                action_str = "no_order"
 
            error_str = error if error else "null"
            done_str  = "true" if done else "false"
 
            print(
                f"[STEP] step={step_num} action={action_str} "
                f"reward={reward:.2f} done={done_str} error={error_str}",
                flush=True,
            )
 
            if done:
                score = info.get("score", 0.0)
                success = score > 0.5
                break
 
    except Exception as e:
        print(
            f"[END] success=false steps={step_num} "
            f"rewards={','.join(f'{r:.2f}' for r in rewards)}",
            flush=True,
        )
        raise
    finally:
        env_close()
 
    rewards_str  = ",".join(f"{r:.2f}" for r in rewards)
    success_str  = "true" if success else "false"
    print(f"[END] success={success_str} steps={step_num} score={score}", flush=True)
 
 
if __name__ == "__main__":
    for task in ["easy", "medium", "hard"]:
        run_episode(task=task)
