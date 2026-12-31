from __future__ import annotations

import math
from dataclasses import asdict
from typing import NamedTuple

from ..models import AsqSettings, GlobalSettings, InventoryItem, SimulationState, UsageRate


def safe_div(numerator: float, denominator: float) -> float:
    """Divide, returning 0.0 when the result is undefined (such as zero usage)."""
    try:
        return numerator / denominator
    except Exception:
        return 0.0


def drop_float_error(quantity: float) -> float:
    """Round to a millionth of a unit, so a quantity that should be 119 isn't 118.99999999999999.

    Ordering compares PNA with OP and LP and rounds up to packs. Without this, noise in
    the last digit can skip an order or add a pack.
    """
    return round(quantity, 6)


def daily_hit_rate(hits_per_month: float, days_per_month: float) -> float:
    """Order lines per day. Hits count orders, so they are not a UsageRate."""
    return hits_per_month / days_per_month


def effective_review_cycle(global_settings: GlobalSettings) -> int:
    return int(global_settings.review_cycle_override_days or global_settings.review_cycle_days)


def planning_review_cycle_days(global_settings: GlobalSettings) -> float:
    """The review cycle as CSD plans with it: rounded to hundredths of a month.

    A 10-day cycle is 0.36 of a 28-day month, so it plans for 10.08 days. CSD does
    not round lead time this way.
    """
    months = round(effective_review_cycle(global_settings) / global_settings.days_per_month, 2)
    return months * global_settings.days_per_month


def safety_stock_qty(
    daily_usage_rate: UsageRate, lead_time_days: float, safety_allowance: float
) -> float:
    return daily_usage_rate.usage(lead_time_days) * safety_allowance


def critical_point_qty(daily_usage_rate: UsageRate, lead_time_days: float) -> float:
    return drop_float_error(daily_usage_rate.usage(lead_time_days))


def calculate_op(
    daily_usage_rate: UsageRate, lead_time_days: float, safety_allowance: float
) -> float:
    safety_stock = safety_stock_qty(daily_usage_rate, lead_time_days, safety_allowance)
    return drop_float_error(daily_usage_rate.usage(lead_time_days) + safety_stock)


def asq_can_raise_op(item: InventoryItem, asq_settings: AsqSettings) -> bool:
    """True when ASQ is on, has enough hits, and is higher than the raw OP."""
    return (
        asq_settings.enabled
        and item.asq_last_hits >= max(1, asq_settings.min_hits)
        and item.asq_last_value > item.op_base_raw
    )


def asq_raise_value(item: InventoryItem) -> float:
    """What raising OP to ASQ would add to inventory, in dollars."""
    return (item.asq_last_value - item.op_base_raw) * item.item_cost


def asq_exceeds_max_diff(item: InventoryItem, asq_settings: AsqSettings) -> bool:
    """True when the raise costs more than Max $ Diff. Zero means no limit."""
    return 0 < asq_settings.max_amount_diff < asq_raise_value(item)


def update_order_point(item: InventoryItem, asq_settings: AsqSettings) -> None:
    """Recalculate the raw OP, then use ASQ only if it is higher and within the limits.

    Starting from the raw OP each time lets an earlier ASQ increase go away again.
    """
    item.op_base_raw = calculate_op(item.daily_usage_rate, item.lead_time, item.safety_allowance)
    if asq_can_raise_op(item, asq_settings) and not asq_exceeds_max_diff(item, asq_settings):
        item.op = float(round(item.asq_last_value, 3))
    else:
        item.op = item.op_base_raw


def calculate_lp(daily_usage_rate: UsageRate, global_settings: GlobalSettings, op: float) -> float:
    review_cycle_usage = daily_usage_rate.usage(planning_review_cycle_days(global_settings))
    return drop_float_error(op + review_cycle_usage)


def calculate_eoq(monthly_usage: float, item_cost: float, global_settings: GlobalSettings) -> float:
    annual_demand = monthly_usage * 12.0
    annual_holding_cost = max(1e-9, item_cost * global_settings.carrying_cost_rate)
    return math.sqrt(
        (2.0 * annual_demand * global_settings.replenishment_cost) / annual_holding_cost
    )


def calculate_oq(eoq: float, monthly_usage: float) -> float:
    """EOQ, capped at a year of usage. A long review cycle does not raise it."""
    return min(eoq, monthly_usage * 12.0)


def round_up_to_pack(qty: float, pack: float) -> float:
    pack = max(1.0, float(pack))
    return math.ceil(drop_float_error(max(0.0, qty) / pack)) * pack


def round_down_to_pack(qty: float, pack: float) -> float:
    pack = max(1.0, float(pack))
    return math.floor(drop_float_error(max(0.0, qty) / pack)) * pack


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
    return drop_float_error(lp + oq)


def item_on_order(item: InventoryItem) -> float:
    return sum(receipt.qty for receipt in item.pipeline)


def compute_item_pna(item: InventoryItem) -> float:
    return drop_float_error(
        float(item.on_hand) + float(item_on_order(item)) - float(item.backorder)
    )


def update_planning_fields(item: InventoryItem, global_settings: GlobalSettings) -> InventoryItem:
    daily_usage = item.daily_usage_rate.daily()
    item.pna = compute_item_pna(item)
    item.surplus_line = calculate_surplus_line(item.lp, item.oq)
    item.cp = critical_point_qty(item.daily_usage_rate, item.lead_time)
    item.soq = calculate_soq(item)
    item.proposed_pna = item.pna + item.soq
    item.pna_days = safe_div(item.pna, daily_usage)
    item.pna_days_from_op = safe_div(item.pna - item.op, daily_usage)
    item.proposed_pna_days_from_op = safe_div(item.proposed_pna - item.op, daily_usage)
    item.no_pna_days_from_op = safe_div(0.0 - item.op, daily_usage)
    item.ats_days_to_stockout = safe_div(item.on_hand, daily_usage)
    item.ats_days_from_op = safe_div(item.on_hand - item.op, daily_usage)
    return item


def ensure_item_physical_defaults(
    item: InventoryItem, global_settings: GlobalSettings
) -> InventoryItem:
    if item.on_hand <= 0 and item.pna > 0:
        item.on_hand = round_to_pack(item.pna, item.standard_pack)
    if item.op <= 0:
        item.op = calculate_op(item.daily_usage_rate, item.lead_time, item.safety_allowance)
    if item.lp <= 0:
        item.lp = calculate_lp(item.daily_usage_rate, global_settings, item.op)
    if item.eoq <= 0:
        item.eoq = calculate_eoq(item.monthly_usage, item.item_cost, global_settings)
    if item.oq <= 0:
        item.oq = calculate_oq(item.eoq, item.monthly_usage)
    if item.op_base_raw <= 0:
        item.op_base_raw = item.op
    return update_planning_fields(item, global_settings)


def create_inventory_item(
    monthly_usage: float,
    lead_time: float,
    item_cost: float,
    pna: float,
    safety_allowance: float,
    standard_pack: float,
    global_settings: GlobalSettings,
    hits_per_month: float,
) -> InventoryItem:
    monthly_usage = max(0.0, float(monthly_usage))
    item = InventoryItem(
        monthly_usage=monthly_usage,
        daily_usage_rate=UsageRate.from_monthly_usage(
            monthly_usage, global_settings.days_per_month
        ),
        lead_time=max(0.0, float(lead_time)),
        item_cost=max(0.0, float(item_cost)),
        safety_allowance=max(0.0, float(safety_allowance)),
        standard_pack=max(1.0, float(standard_pack)),
        hits_per_month=max(0.01, float(hits_per_month)),
        on_hand=round_to_pack(max(0.0, float(pna)), max(1.0, float(standard_pack))),
    )
    item.op = calculate_op(item.daily_usage_rate, item.lead_time, item.safety_allowance)
    item.lp = calculate_lp(item.daily_usage_rate, global_settings, item.op)
    item.eoq = calculate_eoq(item.monthly_usage, item.item_cost, global_settings)
    item.oq = calculate_oq(item.eoq, item.monthly_usage)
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
    update_order_point(item, global_settings.asq)
    item.lp = calculate_lp(item.daily_usage_rate, global_settings, item.op)
    item.eoq = calculate_eoq(item.monthly_usage, item.item_cost, global_settings)
    item.oq = calculate_oq(item.eoq, item.monthly_usage)
    return update_planning_fields(item, global_settings)


def change_days_per_month(state: SimulationState, days_per_month: float) -> None:
    """Set the days per month. Monthly usage stays; daily rates and order controls follow."""
    if days_per_month == state.global_settings.days_per_month:
        return
    state.global_settings.days_per_month = float(days_per_month)
    for item in state.items:
        item.daily_usage_rate = UsageRate.from_monthly_usage(
            item.monthly_usage, state.global_settings.days_per_month
        )
        update_settings_related_values(item, state.global_settings)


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
        item = InventoryItem.from_dict(source.to_dict(), settings.days_per_month)
        update_settings_related_values(item, settings)
        total_qty += item.soq
        total_lp += item.lp
        total_cost += item.soq * item.item_cost
        if item.soq > 0:
            line_count += 1
    return ProjectedOrderSummary(total_qty, line_count, total_lp, total_cost)
