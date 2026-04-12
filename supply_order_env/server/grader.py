"""
grader.py — Deterministic, normalized graders for all tasks.

Scores are strictly in the open interval (0, 1):
  - Never returns exactly 0.0 (clipped to MIN_SCORE)
  - Never returns exactly 1.0 (clipped to MAX_SCORE)
  - Normalized against a rational baseline policy so a naive agent
    scores around 0.3–0.4 and a strong agent scores 0.8–0.9.

Each grader takes the full episode trace and returns a float in (0, 1).
"""

from __future__ import annotations
from typing import List, Dict, Any

MIN_SCORE = 0.01
MAX_SCORE = 0.99


def _clip(score: float) -> float:
    """Ensure score is strictly in (0, 1)."""
    return max(MIN_SCORE, min(MAX_SCORE, round(score, 4)))


def _normalise(raw: float, worst: float, best: float) -> float:
    """
    Linear normalisation: worst → MIN_SCORE, best → MAX_SCORE.
    raw can be a cost (lower=better) or a profit (higher=better).
    Pass worst > best for cost-based metrics.
    """
    if worst == best:
        return 0.5
    norm = (raw - worst) / (best - worst)
    return _clip(norm * (MAX_SCORE - MIN_SCORE) + MIN_SCORE)


# ---------------------------------------------------------------------------
# Baseline costs (rational fixed-policy benchmark, empirically estimated)
# Used to anchor normalisation so scores are meaningful relative to a naive agent.
# ---------------------------------------------------------------------------

# Easy task: single SKU-A, order 100 from SUP-A2 when stock < 40
EASY_BASELINE_COST = 420.0     # naive agent ~this cost over 14 days
EASY_WORST_COST    = 1200.0    # agent that never orders
EASY_BEST_COST     = 120.0     # near-optimal

# Medium task: 3 SKUs, order from cheapest supplier when stock < 2× daily demand
MEDIUM_BASELINE_COST = 3800.0
MEDIUM_WORST_COST    = 12000.0
MEDIUM_BEST_COST     = 1200.0

# Hard task: 3 SKUs, seasonal + budget cap + supplier reliability pressure
HARD_BASELINE_COST = 9500.0
HARD_WORST_COST    = 28000.0
HARD_BEST_COST     = 3500.0


def grade_easy(episode: Dict[str, Any]) -> float:
    """
    Easy task grader — single SKU-A, 14-day episode.

    Metrics:
      - Total procurement + holding + stockout cost (60%)
      - Stockout rate: fraction of days with unmet demand (40%)

    Normalised against worst (never order) and best (optimal policy).
    Score in (0, 1).
    """
    steps: List[Dict] = episode.get("steps", [])
    if not steps:
        return MIN_SCORE

    total_cost  = episode.get("total_cost", 0.0)
    n_days      = len(steps)
    stockout_days = sum(1 for s in steps if s.get("stockout_today", False))
    stockout_rate = stockout_days / max(1, n_days)

    # Cost sub-score
    cost_score = _normalise(total_cost, EASY_WORST_COST, EASY_BEST_COST)

    # Stockout sub-score: 0 stockouts → MAX_SCORE, all days stockout → MIN_SCORE
    stockout_score = _clip(MAX_SCORE - stockout_rate * (MAX_SCORE - MIN_SCORE))

    combined = 0.60 * cost_score + 0.40 * stockout_score
    return _clip(combined)


def grade_medium(episode: Dict[str, Any]) -> float:
    """
    Medium task grader — 3 SKUs, 30-day episode.

    Metrics:
      - Total cost across all SKUs (50%)
      - Weighted stockout rate (stockout_penalty weighted, 30%)
      - Supplier cost efficiency: did agent pick cheaper suppliers? (20%)

    Score in (0, 1).
    """
    steps: List[Dict] = episode.get("steps", [])
    if not steps:
        return MIN_SCORE

    total_cost   = episode.get("total_cost", 0.0)
    n_days       = len(steps)

    # Weighted stockout: weight by SKU stockout penalty
    penalty_weights = {"SKU-A": 5.0, "SKU-B": 15.0, "SKU-C": 4.0}
    total_weight = sum(penalty_weights.values())
    weighted_stockout = 0.0
    for s in steps:
        sku_stockouts = s.get("stockouts_by_sku", {})
        for sku_id, units in sku_stockouts.items():
            if units > 0:
                weighted_stockout += penalty_weights.get(sku_id, 5.0) / total_weight
    stockout_score_raw = weighted_stockout / max(1, n_days)
    stockout_score = _clip(MAX_SCORE - stockout_score_raw * (MAX_SCORE - MIN_SCORE))

    # Supplier cost efficiency: compare spend against cheapest-available baseline
    orders = episode.get("orders", [])
    overspend_ratio = 0.0
    if orders:
        cheapest_costs = {"SKU-A": 4.50, "SKU-B": 12.00, "SKU-C": 3.20}  # cheapest supplier/unit
        actual_spend  = sum(o.get("unit_cost", 0) * o.get("quantity", 0) for o in orders)
        cheapest_spend = sum(
            cheapest_costs.get(o.get("sku_id", "SKU-A"), 5.0) * o.get("quantity", 0)
            for o in orders
        )
        if cheapest_spend > 0:
            overspend_ratio = max(0.0, (actual_spend - cheapest_spend) / cheapest_spend)
    supplier_score = _clip(MAX_SCORE - min(overspend_ratio, 1.0) * (MAX_SCORE - MIN_SCORE))

    cost_score = _normalise(total_cost, MEDIUM_WORST_COST, MEDIUM_BEST_COST)
    combined = 0.50 * cost_score + 0.30 * stockout_score + 0.20 * supplier_score
    return _clip(combined)


def grade_hard(episode: Dict[str, Any]) -> float:
    """
    Hard task grader — 3 SKUs, 60-day episode, seasonal demand + budget cap.

    Metrics:
      - Total cost (40%)
      - Weighted stockout rate (25%)
      - Budget compliance: fraction of orders within cap (20%)
      - Lead time anticipation: did agent order early enough during demand peaks? (15%)

    Score in (0, 1).
    """
    steps: List[Dict] = episode.get("steps", [])
    if not steps:
        return MIN_SCORE

    total_cost = episode.get("total_cost", 0.0)
    n_days     = len(steps)

    # Cost sub-score
    cost_score = _normalise(total_cost, HARD_WORST_COST, HARD_BEST_COST)

    # Weighted stockout (same as medium but over 60 days)
    penalty_weights = {"SKU-A": 5.0, "SKU-B": 15.0, "SKU-C": 4.0}
    total_weight = sum(penalty_weights.values())
    weighted_stockout = 0.0
    for s in steps:
        sku_stockouts = s.get("stockouts_by_sku", {})
        for sku_id, units in sku_stockouts.items():
            if units > 0:
                weighted_stockout += penalty_weights.get(sku_id, 5.0) / total_weight
    stockout_score_raw = weighted_stockout / max(1, n_days)
    stockout_score = _clip(MAX_SCORE - stockout_score_raw * (MAX_SCORE - MIN_SCORE))

    # Budget compliance
    orders = episode.get("orders", [])
    budget_cap = episode.get("budget_cap") or 500.0
    budget_violations = sum(
        1 for o in orders
        if o.get("unit_cost", 0) * o.get("quantity", 0) > budget_cap
    )
    violation_rate = budget_violations / max(1, len(orders)) if orders else 0.0
    budget_score = _clip(MAX_SCORE - violation_rate * (MAX_SCORE - MIN_SCORE))

    # Lead time anticipation: penalise stockouts that happened AFTER a long lead time
    # (agent should have ordered earlier). Simple proxy: stockout on day where
    # pending_order was 0 → agent failed to anticipate.
    late_order_days = sum(
        1 for s in steps
        if any(s.get("stockouts_by_sku", {}).values())
        and s.get("any_pending_order", False) is False
    )
    anticipation_score = _clip(MAX_SCORE - (late_order_days / max(1, n_days)) * (MAX_SCORE - MIN_SCORE))

    combined = (
        0.40 * cost_score
        + 0.25 * stockout_score
        + 0.20 * budget_score
        + 0.15 * anticipation_score
    )
    return _clip(combined)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

GRADERS = {
    "easy":   grade_easy,
    "medium": grade_medium,
    "hard":   grade_hard,
}


def grade(task: str, episode: Dict[str, Any]) -> float:
    """Grade an episode for the given task. Returns float in (0, 1)."""
    if task not in GRADERS:
        raise ValueError(f"Unknown task '{task}'. Valid: {list(GRADERS.keys())}")
    return GRADERS[task](episode)