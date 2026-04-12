from __future__ import annotations
 
import math
import random
import uuid
from typing import Any, Dict, List, Optional, Tuple
 
try:
    from .catalog import SKUS, SKU, Supplier, suppliers_for_sku
    from ..models import (
        SupplierAction, SupplierObservation, SupplierState,
        OrderLine, SKUState,
    )
    from .grader import grade
except ImportError:
    from .catalog import SKUS, SKU, Supplier, suppliers_for_sku
    from ..models import (
        SupplierAction, SupplierObservation, SupplierState,
        OrderLine, SKUState,
    )
    from grader import grade
 
 
# ---------------------------------------------------------------------------
# Task configurations
# ---------------------------------------------------------------------------
 
TASKS: Dict[str, Dict[str, Any]] = {
    "easy": {
        "description": "Manage SKU-A inventory over 14 days. Single fast-mover SKU, 3 supplier choices.",
        "episode_length": 14,
        "active_skus": ["SKU-A"],
        "initial_stock": {"SKU-A": 30},
        "order_fixed_cost": 5.0,
        "budget_cap": None,
    },
    "medium": {
        "description": "Manage all 3 SKUs over 30 days. Balance cost vs service level across supplier options.",
        "episode_length": 30,
        "active_skus": ["SKU-A", "SKU-B", "SKU-C"],
        "initial_stock": {"SKU-A": 60, "SKU-B": 20, "SKU-C": 50},
        "order_fixed_cost": 10.0,
        "budget_cap": None,
    },
    "hard": {
        "description": "All 3 SKUs over 60 days. Seasonal demand on SKU-C, budget cap per order line, unreliable suppliers.",
        "episode_length": 60,
        "active_skus": ["SKU-A", "SKU-B", "SKU-C"],
        "initial_stock": {"SKU-A": 80, "SKU-B": 25, "SKU-C": 60},
        "order_fixed_cost": 10.0,
        "budget_cap": 500.0,        # max spend per order line (unit_cost × qty)
    },
}
 
 
# ---------------------------------------------------------------------------
# Per-SKU runtime state
# ---------------------------------------------------------------------------
 
class SKUInventory:
    def __init__(self, sku: SKU, initial_stock: int, rng: random.Random):
        self.sku = sku
        self.stock = initial_stock
        self.pending_qty = 0
        self.days_to_arrival = 0
        self.demand_history: List[float] = []
        self.stockout_days = 0
        self._rng = rng
 
    def get_demand(self, day: int) -> float:
        base = self.sku.base_demand
        noise = self._rng.gauss(0, self.sku.demand_std) if self.sku.demand_std > 0 else 0.0
        seasonal = 0.0
        if self.sku.seasonal:
            seasonal = self.sku.seasonal_amplitude * math.sin(
                2 * math.pi * day / self.sku.seasonal_period
            )
        return max(0.0, base + seasonal + noise)
 
    def rolling_forecast(self) -> float:
        if not self.demand_history:
            return round(self.sku.base_demand, 1)
        window = self.demand_history[-3:]
        return round(sum(window) / len(window), 1)
 
    def receive_arrivals(self) -> int:
        """Tick down lead time. Returns units received (0 if nothing arriving)."""
        if self.pending_qty > 0:
            self.days_to_arrival -= 1
            if self.days_to_arrival <= 0:
                received = self.pending_qty
                self.stock += received
                self.pending_qty = 0
                self.days_to_arrival = 0
                return received
        return 0
 
    def place_order(self, supplier: Supplier, quantity: int, rng: random.Random) -> int:
        """Place an order if no order is in transit. Returns qty accepted (0 if blocked)."""
        if self.pending_qty > 0:
            return 0                          # already an order in transit
        if quantity < supplier.moq:
            quantity = supplier.moq           # enforce MOQ silently — agent should know
        if quantity > supplier.max_order:
            quantity = supplier.max_order
        lead = rng.randint(supplier.lead_time_min, supplier.lead_time_max)
        # Reliability check: unreliable suppliers add 2 extra days
        if rng.random() > supplier.reliability:
            lead += 2
        self.pending_qty = quantity
        self.days_to_arrival = lead
        return quantity
 
    def consume_demand(self, day: int) -> Tuple[int, int]:
        """Consume demand. Returns (fulfilled, stockout_units)."""
        demand = self.get_demand(day)
        self.demand_history.append(demand)
        demand_int = int(round(demand))
        fulfilled = min(self.stock, demand_int)
        stockout = max(0, demand_int - self.stock)
        self.stock = max(0, self.stock - demand_int)
        if stockout > 0:
            self.stockout_days += 1
        return fulfilled, stockout
 
    def to_sku_state(self) -> SKUState:
        return SKUState(
            sku_id=self.sku.sku_id,
            sku_name=self.sku.name,
            stock_level=self.stock,
            pending_order_qty=self.pending_qty,
            days_to_arrival=self.days_to_arrival,
            demand_forecast=self.rolling_forecast(),
            stockout_today=False,             # filled in after consume_demand
            available_suppliers=[
                {
                    "supplier_id": s.supplier_id,
                    "name": s.name,
                    "unit_cost": s.unit_cost,
                    "lead_time_min": s.lead_time_min,
                    "lead_time_max": s.lead_time_max,
                    "moq": s.moq,
                    "max_order": s.max_order,
                    "reliability": s.reliability,
                }
                for s in self.sku.suppliers
            ],
        )
 
 
# ---------------------------------------------------------------------------
# Main environment
# ---------------------------------------------------------------------------
 
class SupplierEnvironment:
    def __init__(self, task: str = "medium", seed: Optional[int] = None):
        if task not in TASKS:
            raise ValueError(f"Unknown task '{task}'. Valid: {list(TASKS.keys())}")
        self.task_name = task
        self.cfg = TASKS[task]
        self._seed = seed
        self._rng = random.Random(seed)
        self._inventories: Dict[str, SKUInventory] = {}
        self._episode_id = ""
        self._day = 0
        self._done = False
        self._last_reward = 0.0
        self._last_cost_breakdown: Dict[str, float] = {}
        self._total_cost = 0.0
        self._procurement_spend = 0.0
        self._orders_placed = 0
        self._budget_violations = 0
        # Trace for grader
        self._step_trace: List[Dict] = []
        self._order_trace: List[Dict] = []
 
    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
 
    def _init_inventories(self) -> None:
        self._inventories = {}
        for sku_id in self.cfg["active_skus"]:
            sku = SKUS[sku_id]
            init_stock = self.cfg["initial_stock"].get(sku_id, 50)
            self._inventories[sku_id] = SKUInventory(sku, init_stock, self._rng)
 
    def _build_message(self, stockouts: Dict[str, int]) -> str:
        parts = [f"Day {self._day}/{self.cfg['episode_length']}."]
        for sku_id, inv in self._inventories.items():
            line = (
                f"{sku_id} ({inv.sku.name}): "
                f"stock={inv.stock}, forecast={inv.rolling_forecast()}/day"
            )
            if inv.pending_qty > 0:
                line += f", order of {inv.pending_qty} units arriving in {inv.days_to_arrival}d"
            if stockouts.get(sku_id, 0) > 0:
                line += f" ⚠ STOCKOUT ({stockouts[sku_id]} unmet units)"
            parts.append(line)
        if self.cfg["budget_cap"]:
            parts.append(f"Budget cap: max ${self.cfg['budget_cap']:.0f} spend per order line.")
        parts.append("Suppliers available per SKU are listed in the observation.")
        return " | ".join(parts)
 
    def _build_observation(self, stockouts: Dict[str, int]) -> SupplierObservation:
        sku_states = []
        for sku_id, inv in self._inventories.items():
            s = inv.to_sku_state()
            s.stockout_today = stockouts.get(sku_id, 0) > 0
            sku_states.append(s)
 
        return SupplierObservation(
            day=self._day,
            episode_length=self.cfg["episode_length"],
            skus=sku_states,
            last_step_reward=round(self._last_reward, 2),
            last_step_cost_breakdown={k: round(v, 2) for k, v in self._last_cost_breakdown.items()},
            budget_cap=self.cfg["budget_cap"],
            message=self._build_message(stockouts),
        )
 
    def _live_score(self) -> float:
        episode = self._build_episode_dict(stockouts={})
        return grade(self.task_name, episode)
 
    def _build_episode_dict(self, stockouts: Dict[str, int]) -> Dict[str, Any]:
        return {
            "task": self.task_name,
            "total_cost": self._total_cost,
            "steps": self._step_trace,
            "orders": self._order_trace,
            "budget_cap": self.cfg.get("budget_cap"),
        }
 
    # ------------------------------------------------------------------
    # OpenEnv interface
    # ------------------------------------------------------------------
 
    def reset(self, task: Optional[str] = None) -> SupplierObservation:
        if task and task in TASKS:
            self.task_name = task
            self.cfg = TASKS[task]
        self._rng = random.Random(self._seed)
        self._episode_id = str(uuid.uuid4())[:8]
        self._day = 1
        self._done = False
        self._last_reward = 0.0
        self._last_cost_breakdown = {}
        self._total_cost = 0.0
        self._procurement_spend = 0.0
        self._orders_placed = 0
        self._budget_violations = 0
        self._step_trace = []
        self._order_trace = []
        self._init_inventories()
        return self._build_observation(stockouts={})
 
    def step(self, action: SupplierAction) -> Tuple[SupplierObservation, float, bool, Dict]:
        if self._done:
            raise RuntimeError("Episode is done. Call reset() first.")
 
        cost_breakdown: Dict[str, float] = {
            "holding": 0.0,
            "stockout": 0.0,
            "procurement": 0.0,
            "order_fixed": 0.0,
            "budget_penalty": 0.0,
        }
 
        # --- 1. Receive any arriving orders ---
        for inv in self._inventories.values():
            inv.receive_arrivals()
 
        # --- 2. Process agent's order decisions ---
        orders_by_sku = {ol.sku_id: ol for ol in action.orders if ol.quantity > 0}
 
        for sku_id, order_line in orders_by_sku.items():
            if sku_id not in self._inventories:
                continue
            inv = self._inventories[sku_id]
            sku = inv.sku
 
            # Validate supplier belongs to this SKU
            valid_ids = {s.supplier_id for s in sku.suppliers}
            if order_line.supplier_id not in valid_ids:
                continue  # ignore invalid supplier silently
 
            supplier = next(s for s in sku.suppliers if s.supplier_id == order_line.supplier_id)
            qty = order_line.quantity
 
            # Budget cap check (hard task)
            order_spend = supplier.unit_cost * qty
            budget_violated = False
            if self.cfg["budget_cap"] and order_spend > self.cfg["budget_cap"]:
                budget_violated = True
                self._budget_violations += 1
                cost_breakdown["budget_penalty"] += 25.0
                # Clamp qty to budget
                qty = int(self.cfg["budget_cap"] // supplier.unit_cost)
 
            actual_qty = inv.place_order(supplier, qty, self._rng)
            if actual_qty > 0:
                self._orders_placed += 1
                procurement = supplier.unit_cost * actual_qty
                self._procurement_spend += procurement
                cost_breakdown["procurement"] += procurement
                cost_breakdown["order_fixed"] += self.cfg["order_fixed_cost"]
 
                self._order_trace.append({
                    "day": self._day,
                    "sku_id": sku_id,
                    "supplier_id": supplier.supplier_id,
                    "unit_cost": supplier.unit_cost,
                    "quantity": actual_qty,
                    "spend": round(procurement, 2),
                    "budget_violated": budget_violated,
                })
 
        # --- 3. Consume demand for all active SKUs ---
        stockouts: Dict[str, int] = {}
        stockouts_today_by_sku: Dict[str, int] = {}
        any_pending = any(inv.pending_qty > 0 for inv in self._inventories.values())
 
        for sku_id, inv in self._inventories.items():
            _, stockout_units = inv.consume_demand(self._day)
            stockouts[sku_id] = stockout_units
            stockouts_today_by_sku[sku_id] = stockout_units
 
            # Holding cost on remaining stock
            cost_breakdown["holding"] += inv.sku.holding_cost * inv.stock
            # Stockout cost
            cost_breakdown["stockout"] += inv.sku.stockout_penalty * stockout_units
 
        # --- 4. Compute step reward ---
        step_cost = sum(cost_breakdown.values())
        reward = -step_cost
        self._total_cost += step_cost
        self._last_reward = reward
        self._last_cost_breakdown = cost_breakdown
 
        # --- 5. Record step for grader ---
        self._step_trace.append({
            "day": self._day,
            "stockouts_by_sku": stockouts_today_by_sku,
            "stockout_today": any(v > 0 for v in stockouts_today_by_sku.values()),
            "any_pending_order": any_pending,
            "cost": round(step_cost, 2),
        })
 
        # --- 6. Advance day ---
        self._day += 1
        done = self._day > self.cfg["episode_length"]
        self._done = done
 
        score = self._live_score()
        obs = self._build_observation(stockouts=stockouts)
        info = {
            "stockouts_by_sku": stockouts,
            "cost_breakdown": {k: round(v, 2) for k, v in cost_breakdown.items()},
            "score": score,
            "orders_placed_this_step": len([ol for ol in action.orders if ol.quantity > 0]),
        }
        return obs, round(reward, 2), done, info
 
    def state(self) -> SupplierState:
        return SupplierState(
            episode_id=self._episode_id,
            task=self.task_name,
            step_count=self._day - 1,
            episode_length=self.cfg["episode_length"],
            done=self._done,
            total_cost=round(self._total_cost, 2),
            total_procurement_spend=round(self._procurement_spend, 2),
            stockout_days_by_sku={
                sku_id: inv.stockout_days
                for sku_id, inv in self._inventories.items()
            },
            orders_placed=self._orders_placed,
            budget_violations=self._budget_violations,
            current_score=self._live_score(),
        )
 
    def metadata(self) -> Dict[str, Any]:
        return {
            "name": "supplier_order_env",
            "version": "2.0.0",
            "description": "Multi-SKU, multi-supplier inventory management for LLM agents.",
            "tasks": list(TASKS.keys()),
            "current_task": self.task_name,
            "skus": list(SKUS.keys()),
        }
 
    def close(self) -> None:
        pass