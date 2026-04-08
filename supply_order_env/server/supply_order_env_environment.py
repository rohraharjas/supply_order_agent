from __future__ import annotations

import math
import random
import uuid
from typing import Any, Dict, Optional, Tuple

try:
    from ..models import SupplierAction, SupplierObservation, SupplierState
except ImportError:
    from models import SupplierAction, SupplierObservation, SupplierState


TASKS: Dict[str, Dict[str, Any]] = {
    "easy": {
        "description": "Prevent stockout over 7 days. Stock is critically low.",
        "episode_length": 7,
        "initial_stock": 10,
        "base_demand": 15,
        "demand_noise": 0.0,          
        "lead_time_min": 2,
        "lead_time_max": 2,           
        "holding_cost": 0.1,
        "stockout_penalty": 5.0,
        "order_fixed_cost": 5.0,
        "budget_per_day": None,
        "seasonal": False,
    },
    "medium": {
        "description": "Minimise total cost over 30 days with variable demand and stochastic lead times.",
        "episode_length": 30,
        "initial_stock": 80,
        "base_demand": 20,
        "demand_noise": 5.0,          
        "lead_time_min": 2,
        "lead_time_max": 5,
        "holding_cost": 0.1,
        "stockout_penalty": 5.0,
        "order_fixed_cost": 10.0,
        "budget_per_day": None,
        "seasonal": False,
    },
    "hard": {
        "description": "Minimise cost over 60 days with seasonal demand and a daily budget cap.",
        "episode_length": 60,
        "initial_stock": 100,
        "base_demand": 20,
        "demand_noise": 5.0,
        "lead_time_min": 2,
        "lead_time_max": 7,
        "holding_cost": 0.1,
        "stockout_penalty": 5.0,
        "order_fixed_cost": 10.0,
        "budget_per_day": 300,        
        "seasonal": True,
    },
}

WORST_CASE_COST = {
    "easy": 350.0,
    "medium": 3500.0,
    "hard": 9000.0,
}


class SupplierEnvironment:
    """
    OpenEnv-compliant environment for the Supplier Order Timing agent.

    The agent decides how many units to order each day.
    An LLM agent reads the observation (as text) and returns an order_quantity.
    """

    def __init__(self, task: str = "medium", seed: Optional[int] = None):
        if task not in TASKS:
            raise ValueError(f"Unknown task '{task}'. Choose from: {list(TASKS.keys())}")
        self.task_name = task
        self.cfg = TASKS[task]
        self.seed = seed
        self._rng = random.Random(seed)
        self._episode_id: str = ""
        self._reset_state()


    def _reset_state(self) -> None:
        self._episode_id = str(uuid.uuid4())[:8]
        self._day = 0
        self._stock = self.cfg["initial_stock"]
        self._pending_order_qty = 0
        self._days_to_arrival = 0
        self._total_cost = 0.0
        self._stockout_days = 0
        self._done = False
        self._last_reward = 0.0
        self._demand_history: list[float] = []
        self._budget_violations = 0

    def _get_demand(self) -> float:
        base = self.cfg["base_demand"]
        noise = self.cfg["demand_noise"]
        seasonal_mod = 0.0
        if self.cfg["seasonal"]:
            seasonal_mod = 10.0 * math.sin(2 * math.pi * self._day / 30)
        raw = base + seasonal_mod
        if noise > 0:
            raw += self._rng.gauss(0, noise)
        return max(0.0, raw)

    def _rolling_forecast(self) -> float:
        if not self._demand_history:
            return float(self.cfg["base_demand"])
        window = self._demand_history[-3:]
        return round(sum(window) / len(window), 1)

    def _build_observation(self, stockout_today: bool = False) -> SupplierObservation:
        msg_parts = [
            f"Day {self._day} of {self.cfg['episode_length']}.",
            f"Stock on hand: {self._stock} units.",
        ]
        if self._pending_order_qty > 0:
            msg_parts.append(
                f"Pending order of {self._pending_order_qty} units arrives in "
                f"{self._days_to_arrival} day(s)."
            )
        else:
            msg_parts.append("No order currently in transit.")
        msg_parts.append(f"Demand forecast (3-day avg): {self._rolling_forecast()} units/day.")
        if stockout_today:
            msg_parts.append("WARNING: Stockout occurred today — demand exceeded available stock.")
        if self.cfg["budget_per_day"]:
            msg_parts.append(f"Budget cap: max {self.cfg['budget_per_day']} units per order.")

        return SupplierObservation(
            stock_level=self._stock,
            pending_order=self._pending_order_qty,
            days_to_arrival=self._days_to_arrival,
            demand_forecast=self._rolling_forecast(),
            day=self._day,
            last_reward=round(self._last_reward, 2),
            stockout_today=stockout_today,
            message=" ".join(msg_parts),
        )


    def reset(self, task: Optional[str] = None) -> SupplierObservation:
        """Reset episode, optionally switching task."""
        if task and task in TASKS:
            self.task_name = task
            self.cfg = TASKS[task]
        self._reset_state()
        self._day = 1
        return self._build_observation()

    def step(self, action: SupplierAction) -> Tuple[SupplierObservation, float, bool, Dict]:
        """
        Process one day:
        1. Receive any arriving order
        2. Place new order (agent action)
        3. Satisfy demand
        4. Compute reward
        5. Advance day
        """
        if self._done:
            raise RuntimeError("Episode is done. Call reset() first.")

        order_qty = action.order_quantity
        budget_violated = False

        if self._pending_order_qty > 0:
            self._days_to_arrival -= 1
            if self._days_to_arrival <= 0:
                self._stock += self._pending_order_qty
                self._pending_order_qty = 0
                self._days_to_arrival = 0

        order_placed = False
        if order_qty > 0:
            if self.cfg["budget_per_day"] and order_qty > self.cfg["budget_per_day"]:
                budget_violated = True
                order_qty = self.cfg["budget_per_day"]  
                self._budget_violations += 1

            if self._pending_order_qty == 0:  
                lead = self._rng.randint(
                    self.cfg["lead_time_min"], self.cfg["lead_time_max"]
                )
                self._pending_order_qty = order_qty
                self._days_to_arrival = lead
                order_placed = True

        demand = self._get_demand()
        self._demand_history.append(demand)
        demand_int = int(round(demand))
        fulfilled = min(self._stock, demand_int)
        stockout_units = max(0, demand_int - self._stock)
        self._stock = max(0, self._stock - demand_int)
        stockout_today = stockout_units > 0
        if stockout_today:
            self._stockout_days += 1

        holding_cost = self.cfg["holding_cost"] * self._stock
        stockout_cost = self.cfg["stockout_penalty"] * stockout_units
        order_cost = self.cfg["order_fixed_cost"] if order_placed else 0.0
        budget_penalty = 20.0 if budget_violated else 0.0

        step_cost = holding_cost + stockout_cost + order_cost + budget_penalty
        reward = -step_cost
        self._total_cost += step_cost
        self._last_reward = reward

        self._day += 1
        done = self._day > self.cfg["episode_length"]
        self._done = done

        obs = self._build_observation(stockout_today=stockout_today)
        info = {
            "demand": demand_int,
            "fulfilled": fulfilled,
            "stockout_units": stockout_units,
            "order_placed": order_placed,
            "budget_violated": budget_violated,
            "score": self._compute_score(),
        }
        return obs, round(reward, 2), done, info

    def state(self) -> SupplierState:
        return SupplierState(
            episode_id=self._episode_id,
            task=self.task_name,
            step_count=self._day - 1,
            total_cost=round(self._total_cost, 2),
            stockout_days=self._stockout_days,
            episode_length=self.cfg["episode_length"],
            done=self._done,
            score=self._compute_score(),
        )

    def metadata(self) -> Dict[str, Any]:
        return {
            "name": "supplier_order_env",
            "version": "1.0.0",
            "description": "Supplier order timing environment for LLM agents.",
            "tasks": list(TASKS.keys()),
            "current_task": self.task_name,
        }

    def close(self) -> None:
        pass


    def _compute_score(self) -> float:
        """Compute current score for the active task."""
        task = self.task_name
        ep_len = self.cfg["episode_length"]
        steps_run = max(1, self._day - 1)

        if task == "easy":
            return round(max(0.0, 1.0 - (self._stockout_days / ep_len)), 3)

        elif task == "medium":
            worst = WORST_CASE_COST["medium"]
            cost_score = max(0.0, 1.0 - (self._total_cost / worst))
            stockout_rate = self._stockout_days / max(1, steps_run)
            stockout_score = max(0.0, 1.0 - stockout_rate * 2)
            return round(0.6 * cost_score + 0.4 * stockout_score, 3)

        elif task == "hard":
            worst = WORST_CASE_COST["hard"]
            cost_score = max(0.0, 1.0 - (self._total_cost / worst))
            budget_score = max(0.0, 1.0 - (self._budget_violations / max(1, steps_run)))
            return round(0.5 * cost_score + 0.5 * budget_score, 3)

        return 0.0