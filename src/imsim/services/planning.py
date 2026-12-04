from __future__ import annotations

import math
from dataclasses import asdict
from typing import NamedTuple

from ..models import GlobalSettings, InventoryItem, SimulationState


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    try:
        return numerator / denominator if denominator not in (0, 0.0, None) else default
    except Exception:
        return default


def _normalized_day_basis(day_basis: float | int | None) -> float:
    return max(1.0, float(day_basis or 30.0))


def daily_usage_from_monthly(usage_rate: float, day_basis: float | int) -> float:
    return safe_div(usage_rate, _normalized_day_basis(day_basis), 0.0)


def lead_time_demand(usage_rate: float, lead_time_days: float, day_basis: float | int) -> float:
    return usage_rate * (lead_time_days / _normalized_day_basis(day_basis))


def review_cycle_demand(
    usage_rate: float,
    review_cycle_days: float,
    day_basis: float | int,
) -> float:
    return usage_rate * (review_cycle_days / _normalized_day_basis(day_basis))


def effective_review_cycle(global_settings: GlobalSettings) -> int:
    return int(global_settings.review_cycle_override_days or global_settings.review_cycle_days)


def safety_stock_qty(
    usage_rate: float,
    lead_time_days: float,
    safety_allowance: float,
    day_basis: float | int,
) -> float:
    return lead_time_demand(usage_rate, lead_time_days, day_basis) * safety_allowance


def critical_point_qty(usage_rate: float, lead_time_days: float, day_basis: float | int) -> float:
    return lead_time_demand(usage_rate, lead_time_days, day_basis)


def calculate_op(
    usage_rate: float,
    lead_time_days: float,
    safety_allowance: float,
    day_basis: float | int = 30,
) -> float:
    return lead_time_demand(usage_rate, lead_time_days, day_basis) + safety_stock_qty(
        usage_rate,
        lead_time_days,
        safety_allowance,
        day_basis,
    )


def calculate_lp(usage_rate: float, global_settings: GlobalSettings, op: float) -> float:
    return op + review_cycle_demand(
        usage_rate,
        effective_review_cycle(global_settings),
        global_settings.day_basis,
    )


def calculate_eoq(usage_rate: float, item_cost: float, global_settings: GlobalSettings) -> float:
    annual_demand = usage_rate * 12.0
    annual_holding_cost = max(1e-9, item_cost * global_settings.carrying_cost_rate)
    return math.sqrt(
        (2.0 * annual_demand * global_settings.replenishment_cost) / annual_holding_cost
    )


def calculate_oq(eoq: float, usage_rate: float, global_settings: GlobalSettings) -> float:
    review_cycle_qty = review_cycle_demand(
        usage_rate,
        effective_review_cycle(global_settings),
        global_settings.day_basis,
    )
    annual_cap = usage_rate * 12.0
    return max(review_cycle_qty, min(eoq, annual_cap))


def round_up_to_pack(qty: float, pack: float) -> float:
    pack = max(1.0, float(pack))
    return math.ceil(max(0.0, qty) / pack) * pack


def round_down_to_pack(qty: float, pack: float) -> float:
    pack = max(1.0, float(pack))
    return math.floor(max(0.0, qty) / pack) * pack


def round_to_pack(qty: float, pack: float) -> float:
    pack = max(1.0, float(pack))
    return round(max(0.0, qty) / pack) * pack


def calculate_soq(item: InventoryItem) -> float:
    if item.pna > item.lp:
        return 0.0
    if item.op < item.pna <= item.lp:
        return round_up_to_pack(item.oq, item.standard_pack)
    return round_up_to_pack(item.oq + max(0.0, item.op - item.pna), item.standard_pack)


def calculate_surplus_line(lp: float, oq: float) -> float:
    return lp + oq


def calculate_critical_point(
    usage_rate: float,
    lead_time_days: float,
    day_basis: float | int = 30,
) -> float:
    return critical_point_qty(usage_rate, lead_time_days, day_basis)


def item_on_order(item: InventoryItem) -> float:
    return sum(receipt.qty for receipt in item.pipeline)


def compute_item_pna(item: InventoryItem) -> float:
    return float(item.on_hand) + float(item_on_order(item)) - float(item.backorder)


def update_planning_fields(item: InventoryItem, global_settings: GlobalSettings) -> InventoryItem:
    item.pna = compute_item_pna(item)
    item.daily_usage_rate = daily_usage_from_monthly(item.usage_rate, global_settings.day_basis)
    item.surplus_line = calculate_surplus_line(item.lp, item.oq)
    item.cp = critical_point_qty(item.usage_rate, item.lead_time, global_settings.day_basis)
    item.soq = calculate_soq(item)
    item.proposed_pna = item.pna + item.soq
    item.pna_days = safe_div(item.pna, item.daily_usage_rate, 0.0)
    item.pna_days_from_op = safe_div(item.pna - item.op, item.daily_usage_rate, 0.0)
    item.proposed_pna_days_from_op = safe_div(
        item.proposed_pna - item.op, item.daily_usage_rate, 0.0
    )
    item.no_pna_days_from_op = safe_div(0.0 - item.op, item.daily_usage_rate, 0.0)
    item.ats_days_to_stockout = safe_div(item.on_hand, item.daily_usage_rate, 0.0)
    item.ats_days_from_op = safe_div(item.on_hand - item.op, item.daily_usage_rate, 0.0)
    return item


def ensure_item_physical_defaults(
    item: InventoryItem, global_settings: GlobalSettings
) -> InventoryItem:
    if item.on_hand <= 0 and item.pna > 0:
        item.on_hand = round_to_pack(item.pna, item.standard_pack)
    if item.op <= 0:
        item.op = calculate_op(
            item.usage_rate,
            item.lead_time,
            item.safety_allowance,
            global_settings.day_basis,
        )
    if item.lp <= 0:
        item.lp = calculate_lp(item.usage_rate, global_settings, item.op)
    if item.eoq <= 0:
        item.eoq = calculate_eoq(item.usage_rate, item.item_cost, global_settings)
    if item.oq <= 0:
        item.oq = calculate_oq(item.eoq, item.usage_rate, global_settings)
    if item.op_base_raw <= 0:
        item.op_base_raw = item.op
    return update_planning_fields(item, global_settings)


def create_inventory_item(
    usage_rate: float,
    lead_time: float,
    item_cost: float,
    pna: float,
    safety_allowance: float,
    standard_pack: float,
    global_settings: GlobalSettings,
    hits_per_month: float,
) -> InventoryItem:
    item = InventoryItem(
        usage_rate=max(0.0, float(usage_rate)),
        lead_time=max(0.0, float(lead_time)),
        item_cost=max(0.0, float(item_cost)),
        safety_allowance=max(0.0, float(safety_allowance)),
        standard_pack=max(1.0, float(standard_pack)),
        hits_per_month=max(0.01, float(hits_per_month)),
        on_hand=round_to_pack(max(0.0, float(pna)), max(1.0, float(standard_pack))),
    )
    item.daily_usage_rate = daily_usage_from_monthly(item.usage_rate, global_settings.day_basis)
    item.op = calculate_op(
        item.usage_rate,
        item.lead_time,
        item.safety_allowance,
        global_settings.day_basis,
    )
    item.lp = calculate_lp(item.usage_rate, global_settings, item.op)
    item.eoq = calculate_eoq(item.usage_rate, item.item_cost, global_settings)
    item.oq = calculate_oq(item.eoq, item.usage_rate, global_settings)
    item.op_base_raw = item.op
    return update_planning_fields(item, global_settings)


def update_global_settings(
    current_settings: GlobalSettings,
    review_cycle: int,
    replenishment_cost: float,
    carrying_cost_rate: float,
    stockout_penalty: float,
    expedite_rate: float,
    gross_margin: float,
) -> GlobalSettings:
    current_settings.review_cycle_days = int(review_cycle)
    current_settings.replenishment_cost = float(replenishment_cost)
    current_settings.carrying_cost_rate = float(carrying_cost_rate)
    current_settings.stockout_penalty = float(stockout_penalty)
    current_settings.expedite_rate = float(expedite_rate)
    current_settings.gross_margin = float(gross_margin)
    return current_settings


def update_settings_related_values(
    item: InventoryItem, global_settings: GlobalSettings
) -> InventoryItem:
    item.lp = calculate_lp(item.usage_rate, global_settings, item.op)
    item.eoq = calculate_eoq(item.usage_rate, item.item_cost, global_settings)
    item.oq = calculate_oq(item.eoq, item.usage_rate, global_settings)
    return update_planning_fields(item, global_settings)


class ProjectedOrderSummary(NamedTuple):
    total_qty: float
    line_count: int
    total_lp: float
    total_cost: float


def project_order_summary(
    state: SimulationState, *, review_cycle_days: int
) -> ProjectedOrderSummary:
    """Preview the suggested order if the review cycle were changed.

    Works on copies of the settings and items, so the session is not changed.
    """
    settings = GlobalSettings.from_dict(asdict(state.global_settings))
    settings.review_cycle_days = int(review_cycle_days)
    settings.review_cycle_override_days = None
    total_qty = 0.0
    line_count = 0
    total_lp = 0.0
    total_cost = 0.0
    for source in state.items:
        item = InventoryItem.from_dict(source.to_dict())
        update_settings_related_values(item, settings)
        total_qty += item.soq
        total_lp += item.lp
        total_cost += item.soq * item.item_cost
        if item.soq > 0:
            line_count += 1
    return ProjectedOrderSummary(total_qty, line_count, total_lp, total_cost)
