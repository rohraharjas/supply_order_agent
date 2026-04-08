from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field


class SupplierAction(BaseModel):
    """Action taken by the agent: how many units to order."""
    order_quantity: int = Field(
        default=0,
        ge=0,
        le=500,
        description="Number of units to order from supplier (0 = no order).",
    )


class SupplierObservation(BaseModel):
    """What the agent sees after each step."""
    stock_level: int = Field(description="Current units on hand.")
    pending_order: int = Field(description="Units currently in transit.")
    days_to_arrival: int = Field(description="Days until pending order arrives (0 if none).")
    demand_forecast: float = Field(description="Rolling 3-day average demand.")
    day: int = Field(description="Current simulation day (1-indexed).")
    last_reward: float = Field(description="Reward received on the last step.")
    stockout_today: bool = Field(description="Whether demand exceeded stock today.")
    message: str = Field(description="Natural language summary for the agent.")


class SupplierState(BaseModel):
    """Full internal state — returned by state() endpoint."""
    episode_id: str
    task: str
    step_count: int
    total_cost: float
    stockout_days: int
    episode_length: int
    done: bool
    score: float = Field(description="Current grader score 0.0–1.0.")