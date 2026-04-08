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

API_BASE_URL = os.getenv("API_BASE_URL", "https://api.groq.com/openai/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "llama-3.1-8b-instant")
API_KEY = os.getenv("GROQ_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")
ENV_BASE_URL = os.getenv("ENV_BASE_URL", "http://localhost:8000")
TASK = os.getenv("TASK", "medium")
SESSION_ID = os.getenv("SESSION_ID", "inference-session")

if HF_TOKEN is None:
    raise ValueError("HF_TOKEN environment variable is required")

client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
SYSTEM_PROMPT = """You are an expert inventory manager for a supplier ordering system.

Each day you observe the current inventory state and must decide how many units to order.

Rules:
- You can only have ONE order in transit at a time
- Orders arrive after a lead time (2-7 days depending on task)
- Holding stock costs money. Running out of stock costs much more.
- On the hard task, you have a budget cap per order.

Respond with ONLY a single integer — the number of units to order (0 if you don't want to order).
Do not include any explanation, units, or text. Just the integer.

Examples of valid responses:
0
50
100
200
"""
def env_reset(task: str = "medium") -> dict:
    r = requests.post(
        f"{ENV_BASE_URL}/reset",
        json={"session_id": SESSION_ID, "task": task},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


def env_step(order_quantity: int) -> dict:
    r = requests.post(
        f"{ENV_BASE_URL}/step",
        json={
            "session_id": SESSION_ID,
            "action": {"order_quantity": order_quantity},
        },
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


def env_close() -> None:
    try:
        requests.post(
            f"{ENV_BASE_URL}/close",
            json={"session_id": SESSION_ID},
            timeout=10,
        )
    except Exception:
        pass


def get_action(observation: dict, step_num: int) -> tuple[int, str | None]:
    """Ask the LLM what to order. Returns (order_quantity, error_or_None)."""
    user_message = f"""
Current inventory state:
- Day: {observation.get('day')}
- Stock on hand: {observation.get('stock_level')} units
- Pending order in transit: {observation.get('pending_order')} units (arrives in {observation.get('days_to_arrival')} days)
- 3-day demand forecast: {observation.get('demand_forecast')} units/day
- Last step reward: {observation.get('last_reward')}
- Stockout today: {observation.get('stockout_today')}

Summary: {observation.get('message')}

How many units do you want to order today? Reply with a single integer only.
"""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            max_tokens=16,
            temperature=0.0,
        )
        raw = response.choices[0].message.content.strip()

        match = re.search(r"\d+", raw)
        if match:
            qty = int(match.group())
            qty = max(0, min(qty, 500))  
            return qty, None
        else:
            return 0, f"Could not parse integer from model response: {repr(raw)}"

    except Exception as e:
        return 0, str(e)


def run_episode(task: str = "medium") -> None:
    rewards: list[float] = []
    step_num = 0
    success = False
    last_error = None

    print(f"[START] task={task} env=supplier_order model={MODEL_NAME}", flush=True)

    try:
        obs = env_reset(task=task)

        while True:
            step_num += 1

            order_qty, error = get_action(obs, step_num)
            last_error = error

            result = env_step(order_qty)
            reward = result["reward"]
            done = result["done"]
            obs = result["observation"]
            info = result.get("info", {})

            rewards.append(reward)
            error_str = error if error else "null"
            done_str = "true" if done else "false"

            print(
                f"[STEP] step={step_num} action={order_qty} "
                f"reward={reward:.2f} done={done_str} error={error_str}",
                flush=True,
            )

            if done:
                score = info.get("score", 0.0)
                success = score >= 0.5
                break

    except Exception as e:
        last_error = str(e)
        print(
            f"[END] success=false steps={step_num} "
            f"rewards={','.join(f'{r:.2f}' for r in rewards)}",
            flush=True,
        )
        raise
    finally:
        env_close()

    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    success_str = "true" if success else "false"

    print(
        f"[END] success={success_str} steps={step_num} rewards={rewards_str}",
        flush=True,
    )


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else TASK
    run_episode(task=task)