"""
catalog.py — SKU and Supplier definitions for the Supplier Order Timing environment.

3 SKUs x 2-3 suppliers each. Realistic procurement tradeoffs:
  - Cheap supplier = longer/unreliable lead time
  - Premium supplier = fast + reliable but expensive
  - Local supplier = medium cost, short lead time, low MOQ
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class Supplier:
    supplier_id: str
    name: str
    unit_cost: float          # cost per unit ordered
    lead_time_min: int        # days (best case)
    lead_time_max: int        # days (worst case)
    reliability: float        # probability order arrives on time (vs delayed +2 days)
    moq: int                  # minimum order quantity
    max_order: int            # maximum units per order


@dataclass(frozen=True)
class SKU:
    sku_id: str
    name: str
    base_demand: float        # average daily demand
    demand_std: float         # std dev of daily demand
    seasonal: bool            # whether demand has seasonal pattern
    seasonal_amplitude: float # units of seasonal swing
    seasonal_period: int      # days for one full cycle
    holding_cost: float       # per unit per day
    stockout_penalty: float   # per unmet unit
    selling_price: float      # revenue per unit sold (used in profit scoring)
    suppliers: List[Supplier] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Supplier catalog
# ---------------------------------------------------------------------------

SUPPLIERS: Dict[str, Supplier] = {
    # --- SKU-A suppliers ---
    "SUP-A1": Supplier(
        supplier_id="SUP-A1",
        name="GlobalBulk Ltd",
        unit_cost=4.50,
        lead_time_min=5,
        lead_time_max=10,
        reliability=0.75,     # 25% chance of +2 day delay
        moq=100,
        max_order=1000,
    ),
    "SUP-A2": Supplier(
        supplier_id="SUP-A2",
        name="FastTrack Supplies",
        unit_cost=6.80,
        lead_time_min=2,
        lead_time_max=4,
        reliability=0.97,
        moq=20,
        max_order=500,
    ),
    "SUP-A3": Supplier(
        supplier_id="SUP-A3",
        name="LocalDepot Co",
        unit_cost=5.90,
        lead_time_min=1,
        lead_time_max=3,
        reliability=0.90,
        moq=50,
        max_order=300,
    ),
    # --- SKU-B suppliers ---
    "SUP-B1": Supplier(
        supplier_id="SUP-B1",
        name="EcoSource Partners",
        unit_cost=12.00,
        lead_time_min=7,
        lead_time_max=14,
        reliability=0.70,
        moq=50,
        max_order=500,
    ),
    "SUP-B2": Supplier(
        supplier_id="SUP-B2",
        name="PremiumDirect Inc",
        unit_cost=18.50,
        lead_time_min=2,
        lead_time_max=3,
        reliability=0.99,
        moq=10,
        max_order=200,
    ),
    # --- SKU-C suppliers ---
    "SUP-C1": Supplier(
        supplier_id="SUP-C1",
        name="SeasonalWholesale",
        unit_cost=3.20,
        lead_time_min=6,
        lead_time_max=12,
        reliability=0.65,     # least reliable — but very cheap
        moq=200,
        max_order=2000,
    ),
    "SUP-C2": Supplier(
        supplier_id="SUP-C2",
        name="RegionalHub Ltd",
        unit_cost=5.10,
        lead_time_min=3,
        lead_time_max=6,
        reliability=0.88,
        moq=100,
        max_order=800,
    ),
    "SUP-C3": Supplier(
        supplier_id="SUP-C3",
        name="ExpressGlobal",
        unit_cost=7.90,
        lead_time_min=1,
        lead_time_max=2,
        reliability=0.98,
        moq=20,
        max_order=400,
    ),
}


# ---------------------------------------------------------------------------
# SKU catalog
# ---------------------------------------------------------------------------

SKUS: Dict[str, SKU] = {
    "SKU-A": SKU(
        sku_id="SKU-A",
        name="Standard Widget (fast-mover)",
        base_demand=25.0,
        demand_std=5.0,
        seasonal=False,
        seasonal_amplitude=0.0,
        seasonal_period=30,
        holding_cost=0.10,
        stockout_penalty=5.00,
        selling_price=12.00,
        suppliers=[SUPPLIERS["SUP-A1"], SUPPLIERS["SUP-A2"], SUPPLIERS["SUP-A3"]],
    ),
    "SKU-B": SKU(
        sku_id="SKU-B",
        name="Premium Component (slow-mover)",
        base_demand=8.0,
        demand_std=3.0,
        seasonal=False,
        seasonal_amplitude=0.0,
        seasonal_period=30,
        holding_cost=0.40,       # expensive to hold — high unit value
        stockout_penalty=15.00,  # high stockout cost — critical component
        selling_price=35.00,
        suppliers=[SUPPLIERS["SUP-B1"], SUPPLIERS["SUP-B2"]],
    ),
    "SKU-C": SKU(
        sku_id="SKU-C",
        name="Seasonal Goods (demand spikes)",
        base_demand=15.0,
        demand_std=4.0,
        seasonal=True,
        seasonal_amplitude=12.0,
        seasonal_period=30,      # monthly seasonal cycle
        holding_cost=0.08,
        stockout_penalty=4.00,
        selling_price=9.00,
        suppliers=[SUPPLIERS["SUP-C1"], SUPPLIERS["SUP-C2"], SUPPLIERS["SUP-C3"]],
    ),
}


def get_sku(sku_id: str) -> SKU:
    if sku_id not in SKUS:
        raise ValueError(f"Unknown SKU '{sku_id}'. Valid: {list(SKUS.keys())}")
    return SKUS[sku_id]


def get_supplier(supplier_id: str) -> Supplier:
    if supplier_id not in SUPPLIERS:
        raise ValueError(f"Unknown supplier '{supplier_id}'. Valid: {list(SUPPLIERS.keys())}")
    return SUPPLIERS[supplier_id]


def suppliers_for_sku(sku_id: str) -> List[Supplier]:
    return get_sku(sku_id).suppliers