from __future__ import annotations

from ..formatting import format_money
from ..models import (
    ASQ_USAGE_MONTHS,
    InventoryItem,
    MonthlySales,
    SimulationState,
    log_exception,
)
from .planning import (
    asq_can_raise_op,
    asq_exceeds_max_diff,
    asq_raise_value,
    safe_div,
    update_settings_related_values,
)

MAX_DIFF_EXCEEDED = "ASQ_MAX_DIFF_EXCEEDED"


def _close_month(item: InventoryItem) -> None:
    """Move the current month's sales into the item's history and start a new month."""
    month = MonthlySales(hits=item.asq_hits_period, usage=item.asq_usage_period)
    item.asq_history = [*item.asq_history, month][-ASQ_USAGE_MONTHS:]
    item.asq_hits_period = 0
    item.asq_usage_period = 0.0


def _measure_asq(item: InventoryItem) -> None:
    """Average units per order line over the latest usage months.

    The current month counts once it has sales, so ASQ can be applied before month-end.
    """
    months = list(item.asq_history)
    if item.asq_hits_period > 0:
        months.append(MonthlySales(hits=item.asq_hits_period, usage=item.asq_usage_period))
    months = months[-ASQ_USAGE_MONTHS:]
    item.asq_last_hits = sum(month.hits for month in months)
    item.asq_last_value = safe_div(sum(month.usage for month in months), item.asq_last_hits)


def _log_max_diff_exceeded(item: InventoryItem, state: SimulationState, item_index: int) -> None:
    already_logged = any(
        (record.day, record.item_index, record.code) == (state.day, item_index, MAX_DIFF_EXCEEDED)
        for record in state.exception_center
    )
    if already_logged:
        return
    log_exception(
        state,
        MAX_DIFF_EXCEEDED,
        (
            f"Skipped ASQ raise: +{format_money(asq_raise_value(item))} exceeds Max $ Diff "
            f"{format_money(state.global_settings.asq.max_amount_diff)}"
        ),
        item_index,
        item,
    )


def apply_asq_to_item(item: InventoryItem, state: SimulationState, item_index: int) -> bool:
    """Update the item's ASQ and order controls. Returns True if its OP went up or down."""
    previous_op = item.op
    _measure_asq(item)
    update_settings_related_values(item, state.global_settings)
    asq_settings = state.global_settings.asq
    if asq_can_raise_op(item, asq_settings) and asq_exceeds_max_diff(item, asq_settings):
        _log_max_diff_exceeded(item, state, item_index)
    if item.op == previous_op:
        return False
    item.asq_last_applied_day = int(state.day)
    return True


def apply_asq(state: SimulationState) -> int:
    """Apply ASQ to every item. Returns how many order points changed."""
    return sum(apply_asq_to_item(item, state, index) for index, item in enumerate(state.items))


def apply_asq_month_end(state: SimulationState) -> int:
    """Close the month for every item, then apply ASQ."""
    for item in state.items:
        _close_month(item)
    return apply_asq(state)
