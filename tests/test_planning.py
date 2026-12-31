from __future__ import annotations

import json
from dataclasses import asdict
from fractions import Fraction

import pytest

from imsim.models import (
    GlobalSettings,
    InventoryItem,
    MonthlySales,
    SimulationState,
    UsageRate,
)
from imsim.services.asq import apply_asq, apply_asq_month_end
from imsim.services.planning import (
    calculate_eoq,
    calculate_lp,
    calculate_op,
    calculate_oq,
    calculate_soq,
    calculate_surplus_line,
    change_days_per_month,
    create_inventory_item,
    critical_point_qty,
    daily_hit_rate,
    planning_review_cycle_days,
    project_order_summary,
    round_to_pack,
    round_up_to_pack,
    safe_div,
    safety_stock_qty,
    update_settings_related_values,
)
from imsim.services.simulation import tick_state


def test_safe_div_returns_zero_when_the_division_is_undefined():
    assert safe_div(10, 4) == 2.5
    assert safe_div(10, 0) == 0.0
    assert safe_div(10, 0.0) == 0.0


def test_pack_rounding():
    assert round_to_pack(13, 5) == 15
    assert round_up_to_pack(11, 5) == 15


def _csd_item(settings, *, usage=840, lead_time=14, safety=1.0, pna=0):
    return create_inventory_item(
        monthly_usage=usage,
        lead_time=lead_time,
        item_cost=7,
        pna=pna,
        safety_allowance=safety,
        standard_pack=1,
        global_settings=settings,
        hits_per_month=10,
    )


# Order controls read from a CSD test environment (#101). CSD shows whole units.
@pytest.mark.parametrize(
    ("lead_time", "review_cycle", "safety", "op", "lp", "cp"),
    [
        (14, 14, 1.00, 840, 1260, 420),
        (17, 10, 1.00, 1020, 1322, 510),  # 10 / 28 is used as 0.36
        (17, 42, 1.00, 1020, 2280, 510),
        (14, 14, 0.30, 546, 966, 420),
        (14, 14, 0.38, 580, 1000, 420),
    ],
)
def test_order_controls_match_csd(lead_time, review_cycle, safety, op, lp, cp):
    settings = GlobalSettings(review_cycle_days=review_cycle)

    item = _csd_item(settings, lead_time=lead_time, safety=safety)

    assert (round(item.op), round(item.lp), round(item.cp)) == (op, lp, cp)


def test_days_of_supply_matches_csd():
    item = _csd_item(GlobalSettings(), pna=7480)

    assert item.pna_days == pytest.approx(249.33, abs=0.01)


def test_eoq_matches_the_published_csd_example():
    settings = GlobalSettings(replenishment_cost=5, carrying_cost_rate=0.30)

    assert round(calculate_eoq(20, 7, settings)) == 34


def test_long_review_cycle_does_not_raise_order_quantity():
    short = _csd_item(GlobalSettings(review_cycle_days=14))
    long = _csd_item(GlobalSettings(review_cycle_days=42))

    # 42 days of demand is 1,260 units. CSD leaves the order quantity at EOQ.
    assert long.eoq < 1260
    assert long.oq == short.oq == long.eoq


def test_order_quantity_is_capped_at_a_year_of_usage():
    assert calculate_oq(eoq=500, monthly_usage=10) == 120
    assert calculate_oq(eoq=100, monthly_usage=10) == 100


def test_days_per_month_defaults_to_28():
    settings = GlobalSettings()

    assert settings.days_per_month == 28.0
    assert settings.asq.period_days == 28
    assert GlobalSettings.from_dict({}).days_per_month == 28.0
    assert GlobalSettings.from_dict({}).asq.period_days == 28


def test_days_per_month_is_validated_when_settings_are_created():
    assert GlobalSettings(days_per_month=None).days_per_month == 28.0
    assert GlobalSettings(days_per_month=0).days_per_month == 1.0
    assert GlobalSettings(days_per_month=30).days_per_month == 30.0


def test_saved_session_keeps_its_days_per_month_and_ignores_retired_overrides():
    saved = asdict(GlobalSettings(days_per_month=30))
    saved["lead_time_day_basis_override"] = 20
    saved["asq"]["day_basis_override"] = 20

    loaded = GlobalSettings.from_dict(saved)

    assert loaded.days_per_month == 30.0
    assert "lead_time_day_basis_override" not in asdict(loaded)


def test_usage_rate_converts_monthly_usage_once():
    rate = UsageRate.from_monthly_usage(56, 28)

    assert rate == UsageRate.from_daily_usage(2)
    assert rate.daily() == 2
    assert rate.usage(14) == 28
    assert rate.usage(2.5) == 5  # lead times aren't always whole days
    assert rate.usage(28) == 56  # back to monthly


def test_usage_rate_quantities():
    rate = UsageRate.from_daily_usage(2)

    assert safety_stock_qty(rate, 14, 0.5) == 14
    assert critical_point_qty(rate, 14) == 28


def test_item_exactly_on_its_line_point_is_ordered():
    item = create_inventory_item(
        monthly_usage=34,
        lead_time=42,
        item_cost=100,
        pna=119,
        safety_allowance=1.0,
        standard_pack=1,
        global_settings=GlobalSettings(),
        hits_per_month=5,
    )

    assert (item.op, item.lp) == (102, 119)
    assert item.soq == 20


@pytest.mark.parametrize("days_per_month", [28, 30])
def test_whole_number_thresholds_are_exact(days_per_month):
    settings = GlobalSettings(days_per_month=days_per_month)
    checked = 0
    for usage in range(1, 101):
        rate = UsageRate.from_monthly_usage(usage, days_per_month)
        for lead_time in range(1, 91):
            for safety_pct in (0, 25, 50, 100):
                exact_op = Fraction(usage * lead_time, days_per_month) * (
                    1 + Fraction(safety_pct, 100)
                )
                cycle_months = Fraction(round(14 / days_per_month * 100), 100)
                exact_lp = exact_op + usage * cycle_months
                op = calculate_op(rate, lead_time, safety_pct / 100)
                if exact_op.denominator == 1:
                    assert op == exact_op, (usage, lead_time, safety_pct)
                    checked += 1
                if exact_lp.denominator == 1:
                    assert calculate_lp(rate, settings, op) == exact_lp, (usage, lead_time)
                    checked += 1
    assert checked > 1000


def test_pack_rounding_ignores_float_error():
    assert round_up_to_pack(29.000000000000004, 1) == 29
    assert round_up_to_pack(29.001, 1) == 30


def test_daily_hit_rate_uses_days_per_month():
    assert daily_hit_rate(14, 28) == 0.5


def test_review_cycle_is_rounded_to_hundredths_of_a_month():
    # CSD treats 10 / 28 as 0.36 of a month. 840 a month for that long is 302.4.
    days = planning_review_cycle_days(GlobalSettings(review_cycle_days=10))

    assert days == pytest.approx(10.08)
    assert UsageRate.from_monthly_usage(840, 28).usage(days) == pytest.approx(302.4)
    assert planning_review_cycle_days(GlobalSettings(review_cycle_days=14)) == 14


def test_saved_session_rebuilds_the_rate_from_monthly_usage():
    state = SimulationState(global_settings=GlobalSettings(days_per_month=30))
    state.items.append(_csd_item(state.global_settings))
    saved = state.to_dict()
    assert "daily_usage_rate" not in saved["items"][0]

    item = SimulationState.from_dict(saved).items[0]

    assert item.monthly_usage == 840
    assert item.daily_usage_rate == UsageRate.from_monthly_usage(840, 30)


def test_session_saved_by_v1_2_2_keeps_its_usage_and_days_per_month():
    state = SimulationState(global_settings=GlobalSettings(days_per_month=30))
    state.items.append(_csd_item(state.global_settings))
    saved = state.to_dict()
    saved["global_settings"]["day_basis"] = saved["global_settings"].pop("days_per_month")
    saved["items"][0]["usage_rate"] = saved["items"][0].pop("monthly_usage")
    saved["items"][0]["daily_usage_rate"] = 28.0

    loaded = SimulationState.from_dict(saved)

    assert loaded.global_settings.days_per_month == 30
    assert loaded.items[0].monthly_usage == 840
    assert loaded.items[0].daily_usage_rate == UsageRate.from_monthly_usage(840, 30)


def test_changing_days_per_month_updates_every_order_control():
    state = SimulationState(global_settings=GlobalSettings(days_per_month=30))
    item = _csd_item(state.global_settings)
    state.items.append(item)

    change_days_per_month(state, 28)
    update_settings_related_values(item, state.global_settings)

    expected = _csd_item(GlobalSettings())
    assert item.monthly_usage == 840
    assert item.daily_usage_rate == expected.daily_usage_rate
    assert (item.op, item.lp, item.cp, item.op_base_raw) == (
        expected.op,
        expected.lp,
        expected.cp,
        expected.op_base_raw,
    )


def test_keeping_days_per_month_leaves_an_asq_raised_op_alone():
    state = SimulationState()
    item = _csd_item(state.global_settings)
    item.op = 5000.0
    state.items.append(item)

    change_days_per_month(state, 28)

    assert item.op == 5000.0


def test_asq_base_op_uses_the_session_days_per_month():
    state = SimulationState()
    item = _csd_item(state.global_settings, usage=56, safety=0.0, pna=10)
    state.items.append(item)
    item.asq_hits_period = 4
    item.asq_usage_period = 4.0

    apply_asq_month_end(state)

    assert item.op_base_raw == 28.0  # 56 * 14 / 28


def test_soq_and_pna_are_computed_for_new_item():
    settings = GlobalSettings(review_cycle_days=14, replenishment_cost=8, carrying_cost_rate=0.18)
    item = create_inventory_item(
        monthly_usage=30,
        lead_time=30,
        item_cost=20,
        pna=5,
        safety_allowance=0.5,
        standard_pack=5,
        global_settings=settings,
        hits_per_month=10,
    )
    assert item.pna == 5
    assert item.op > 0
    assert item.lp > item.op
    assert item.soq >= item.standard_pack


def test_review_cycle_override_recalculates_lp_but_not_order_quantity():
    settings = GlobalSettings(review_cycle_days=7, replenishment_cost=1, carrying_cost_rate=0.18)
    item = create_inventory_item(
        monthly_usage=60,
        lead_time=14,
        item_cost=20,
        pna=40,
        safety_allowance=0.2,
        standard_pack=5,
        global_settings=settings,
        hits_per_month=10,
    )
    default_lp = item.lp
    default_oq = item.oq

    settings.review_cycle_override_days = 14
    update_settings_related_values(item, settings)

    assert settings.review_cycle_days == 7
    assert item.lp > default_lp
    assert item.oq == default_oq


def test_project_order_summary_previews_without_changing_the_session():
    settings = GlobalSettings(review_cycle_days=7)
    item = create_inventory_item(
        monthly_usage=60,
        lead_time=14,
        item_cost=20,
        pna=40,
        safety_allowance=0.2,
        standard_pack=5,
        global_settings=settings,
        hits_per_month=10,
    )
    state = SimulationState(global_settings=settings, items=[item])
    before = item.to_dict()

    normal = project_order_summary(state, review_cycle_days=7)
    longer = project_order_summary(state, review_cycle_days=14)

    assert item.to_dict() == before
    assert settings.review_cycle_days == 7
    assert longer.total_lp > normal.total_lp
    assert longer.total_qty >= normal.total_qty
    assert normal.total_cost == normal.total_qty * item.item_cost


def test_surplus_line_uses_oq_not_eoq():
    assert calculate_surplus_line(40, 12) == 52


def test_soq_branch_logic_is_unchanged():
    settings = GlobalSettings(review_cycle_days=14, replenishment_cost=8, carrying_cost_rate=0.18)
    item = create_inventory_item(
        monthly_usage=30,
        lead_time=30,
        item_cost=20,
        pna=5,
        safety_allowance=0.5,
        standard_pack=5,
        global_settings=settings,
        hits_per_month=10,
    )
    item.op = 20
    item.lp = 30
    item.oq = 12

    item.pna = 31
    assert calculate_soq(item) == 0

    item.pna = 25
    assert calculate_soq(item) == 15

    item.pna = 18
    assert calculate_soq(item) == 15


def _asq_state(**settings) -> tuple[SimulationState, InventoryItem]:
    """One $10 item with a raw OP of 10: 20 a month, 14 days of lead time, no safety stock."""
    state = SimulationState()
    for name, value in settings.items():
        setattr(state.global_settings.asq, name, value)
    item = create_inventory_item(
        monthly_usage=20,
        lead_time=14,
        item_cost=10,
        pna=10,
        safety_allowance=0,
        standard_pack=1,
        global_settings=state.global_settings,
        hits_per_month=4,
    )
    assert item.op == item.op_base_raw == 10
    state.items.append(item)
    return state, item


def _finish_month(state: SimulationState, hits: int, usage: float) -> int:
    state.day += 28
    for item in state.items:
        item.asq_hits_period = hits
        item.asq_usage_period = usage
    return apply_asq_month_end(state)


def test_asq_month_end_raises_op_and_keeps_the_raw_op():
    state, item = _asq_state()

    assert _finish_month(state, hits=4, usage=80) == 1

    assert (item.op, item.op_base_raw) == (20, 10)
    assert item.lp == 20 + 10  # ASQ OP plus the normal 14-day review cycle
    assert (item.asq_hits_period, item.asq_usage_period) == (0, 0)


def test_asq_averages_up_to_six_months_of_sales():
    state, item = _asq_state()

    _finish_month(state, hits=1, usage=100)
    assert (item.asq_last_value, item.asq_last_hits) == (100, 1)
    for _ in range(5):
        _finish_month(state, hits=1, usage=20)
    assert (item.asq_last_value, item.asq_last_hits) == (200 / 6, 6)

    _finish_month(state, hits=1, usage=20)  # The first month drops out.
    assert (item.asq_last_value, item.asq_last_hits) == (20, 6)
    assert len(item.asq_history) == 6


def test_op_returns_to_the_raw_op_when_asq_no_longer_supports_it():
    state, item = _asq_state()
    _finish_month(state, hits=4, usage=80)
    assert item.op == 20

    assert _finish_month(state, hits=8, usage=52) == 1  # 132 / 12 = 11
    assert (item.op, item.lp) == (11, 21)
    assert _finish_month(state, hits=12, usage=60) == 1  # 192 / 24 = 8, below the raw OP
    assert (item.op, item.lp) == (10, 20)
    assert _finish_month(state, hits=12, usage=60) == 0


def test_asq_minimum_hits_count_the_whole_history():
    state, item = _asq_state(min_hits=3)

    assert _finish_month(state, hits=2, usage=40) == 0
    assert item.op == 10
    assert _finish_month(state, hits=1, usage=20) == 1
    assert item.op == 20


def test_asq_max_diff_skips_the_raise_and_logs_it_once_a_day():
    state, item = _asq_state(max_amount_diff=100)

    _finish_month(state, hits=4, usage=80)  # +10 units at $10 is exactly the limit
    assert item.op == 20
    assert state.exception_center == []

    _finish_month(state, hits=4, usage=160)  # 240 / 8 = 30, which adds $200
    assert item.op == 10
    apply_asq(state)
    assert [record.code for record in state.exception_center] == ["ASQ_MAX_DIFF_EXCEEDED"]


def test_applying_asq_now_counts_the_current_month_without_closing_it():
    state, item = _asq_state()
    _finish_month(state, hits=4, usage=40)
    item.asq_hits_period = 4
    item.asq_usage_period = 120.0

    assert apply_asq(state) == 1
    assert apply_asq(state) == 0

    assert item.op == 20  # 160 / 8
    assert (item.asq_hits_period, item.asq_usage_period) == (4, 120)
    assert len(item.asq_history) == 1


def test_changed_settings_recheck_the_latest_asq():
    state, item = _asq_state()
    _finish_month(state, hits=4, usage=80)
    settings = state.global_settings

    settings.asq.min_hits = 5
    update_settings_related_values(item, settings)
    assert item.op == 10

    settings.asq.min_hits = 3
    update_settings_related_values(item, settings)
    assert item.op == 20

    settings.asq.enabled = False
    update_settings_related_values(item, settings)
    assert item.op == 10


def test_changing_days_per_month_keeps_a_supported_asq_raise():
    state, item = _asq_state()
    _finish_month(state, hits=4, usage=80)

    change_days_per_month(state, 20)
    assert (item.op_base_raw, item.op) == (14, 20)

    change_days_per_month(state, 10)
    assert (item.op_base_raw, item.op) == (28, 28)


def test_asq_history_is_saved_with_the_session():
    state, item = _asq_state()
    _finish_month(state, hits=4, usage=80)

    loaded = SimulationState.from_dict(json.loads(json.dumps(state.to_dict()))).items[0]

    assert loaded.asq_history == [MonthlySales(hits=4, usage=80)]
    assert (loaded.asq_last_value, loaded.asq_last_hits) == (20, 4)
    assert (loaded.op, loaded.op_base_raw) == (20, 10)


def test_session_saved_before_asq_history_keeps_its_op_until_the_next_month_end():
    state, item = _asq_state()
    _finish_month(state, hits=4, usage=80)
    saved = state.to_dict()
    del saved["items"][0]["asq_history"], saved["items"][0]["asq_last_hits"]

    loaded = SimulationState.from_dict(saved)
    assert loaded.items[0].op == 20

    _finish_month(loaded, hits=4, usage=60)
    assert loaded.items[0].op == 15


def test_tick_state_updates_inventory_and_cost_buckets(monkeypatch):
    state = SimulationState()
    item = create_inventory_item(
        monthly_usage=30,
        lead_time=10,
        item_cost=50,
        pna=10,
        safety_allowance=0.2,
        standard_pack=1,
        global_settings=state.global_settings,
        hits_per_month=10,
    )
    state.items.append(item)
    state.is_initialized = True

    monkeypatch.setattr("imsim.services.simulation.simulate_daily_hits", lambda _daily_hit_rate: 1)
    monkeypatch.setattr("imsim.services.simulation.simulate_sales", lambda _avg, _pack: 12)

    summary = tick_state(state)

    assert summary["day"] == 2
    assert state.day == 2
    assert state.service_today.orders == 1
    assert state.service_today.units_shipped == 10
    assert state.service_today.units_backordered == 2
    assert state.costs.stockout > 0
    assert state.sales.cogs > 0
