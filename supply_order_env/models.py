from __future__ import annotations
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Action
# ---------------------------------------------------------------------------

class OrderLine(BaseModel):
    """A single order decision: one SKU from one supplier."""
    sku_id: str = Field(description="SKU to order. One of: SKU-A, SKU-B, SKU-C.")
    supplier_id: str = Field(description="Supplier to order from (must be valid for that SKU).")
    quantity: int = Field(default=0, ge=0, le=2000, description="Units to order (0 = skip).")


class SupplierAction(BaseModel):
    """
    Agent action: a list of order lines, one per SKU the agent wants to order.
    Agent may order 0, 1, 2, or all 3 SKUs in a single step.
    Omitting a SKU means no order for that SKU this step.
    Only one order per SKU can be in transit at a time.
    """
    orders: List[OrderLine] = Field(
        default_factory=list,
        description="List of order lines. Empty list = do nothing today.",
    )


# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------

class SKUState(BaseModel):
    """Per-SKU inventory snapshot."""
    sku_id: str
    sku_name: str
    stock_level: int
    pending_order_qty: int
    days_to_arrival: int
    demand_forecast: float
    stockout_today: bool
    available_suppliers: List[Dict] = Field(
        description="List of supplier options with cost, lead time, MOQ, reliability."
    )


class SupplierObservation(BaseModel):
    """Full observation returned to the agent each step."""
    day: int
    episode_length: int
    skus: List[SKUState]
    last_step_reward: float
    last_step_cost_breakdown: Dict[str, float] = Field(
        description="Keys: holding, stockout, procurement, order_fixed, budget_penalty."
    )
    budget_cap: Optional[float] = Field(
        default=None,
        description="Max spend per order line (hard task only). None = no cap.",
    )
    message: str = Field(description="Natural language summary for LLM agents.")


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class SupplierState(BaseModel):
    """Full internal episode state — returned by state() endpoint."""
    episode_id: str
    task: str
    step_count: int
    episode_length: int
    done: bool
    total_cost: float
    total_procurement_spend: float
    stockout_days_by_sku: Dict[str, int]
    orders_placed: int
    budget_violations: int
    current_score: float = Field(description="Live grader score in (0, 1).")