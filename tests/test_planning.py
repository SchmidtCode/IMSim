from __future__ import annotations

from dataclasses import asdict

import pytest

from imsim.models import GlobalSettings, SimulationState
from imsim.services.asq import apply_asq_month_end
from imsim.services.planning import (
    calculate_soq,
    calculate_surplus_line,
    create_inventory_item,
    critical_point_qty,
    daily_usage_from_monthly,
    lead_time_demand,
    project_order_summary,
    review_cycle_demand,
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


def test_day_basis_defaults_to_30_for_every_area():
    settings = GlobalSettings()

    assert settings.day_basis == 30.0
    assert settings.daily_usage_day_basis == 30.0
    assert settings.lead_time_day_basis == 30.0
    assert settings.review_cycle_day_basis == 30.0
    assert settings.asq_day_basis == 30.0
    assert settings.has_day_basis_overrides is False


def test_day_basis_is_validated_when_settings_are_created():
    assert GlobalSettings(day_basis=None).day_basis == 30.0
    assert GlobalSettings(day_basis=0).day_basis == 1.0
    assert GlobalSettings(day_basis=28).day_basis == 28.0
    assert GlobalSettings(lead_time_day_basis_override="").lead_time_day_basis_override is None
    assert GlobalSettings(review_cycle_day_basis_override=0).review_cycle_day_basis == 1.0


def test_day_basis_overrides_apply_per_area():
    settings = GlobalSettings(day_basis=30, lead_time_day_basis_override=28)
    settings.asq.day_basis_override = 28

    assert settings.daily_usage_day_basis == 30.0
    assert settings.lead_time_day_basis == 28.0
    assert settings.review_cycle_day_basis == 30.0
    assert settings.asq_day_basis == 28
    assert settings.has_day_basis_overrides is True


def test_day_basis_overrides_survive_a_save_and_load():
    settings = GlobalSettings(day_basis=30, daily_usage_day_basis_override=28)
    settings.asq.day_basis_override = 28

    loaded = GlobalSettings.from_dict(asdict(settings))

    assert loaded.day_basis == 30.0
    assert loaded.daily_usage_day_basis == 28.0
    assert loaded.lead_time_day_basis == 30.0
    assert loaded.asq_day_basis == 28.0


def test_day_basis_helpers_use_the_basis_they_are_given():
    settings = GlobalSettings(day_basis=28, review_cycle_days=14)

    assert daily_usage_from_monthly(56, settings.daily_usage_day_basis) == 2
    assert lead_time_demand(56, 14, settings.lead_time_day_basis) == 28
    assert (
        review_cycle_demand(56, settings.review_cycle_days, settings.review_cycle_day_basis) == 28
    )
    assert safety_stock_qty(56, 14, 0.5, settings.lead_time_day_basis) == 14
    assert critical_point_qty(56, 14, settings.lead_time_day_basis) == 28


def test_planning_fields_use_each_area_basis():
    settings = GlobalSettings(
        day_basis=30,
        daily_usage_day_basis_override=28,
        lead_time_day_basis_override=20,
        review_cycle_day_basis_override=10,
    )
    item = create_inventory_item(
        usage_rate=56,
        lead_time=10,
        item_cost=20,
        pna=40,
        safety_allowance=0.0,
        standard_pack=1,
        global_settings=settings,
        hits_per_month=10,
    )

    assert item.daily_usage_rate == 2.0  # 56 / 28
    assert item.op == 28.0  # 56 * 10 / 20
    assert item.cp == 28.0
    assert item.lp == pytest.approx(28.0 + 56 * 14 / 10)


def test_asq_base_op_uses_the_session_asq_day_basis():
    state = SimulationState()
    state.global_settings.day_basis = 28
    item = create_inventory_item(
        usage_rate=56,
        lead_time=14,
        item_cost=100,
        pna=10,
        safety_allowance=0.0,
        standard_pack=1,
        global_settings=state.global_settings,
        hits_per_month=10,
    )
    state.items.append(item)
    item.asq_hits_period = 4
    item.asq_usage_period = 4.0

    apply_asq_month_end(state)

    assert item.op_base_raw == 28.0  # 56 * 14 / 28, not / 30


def test_soq_and_pna_are_computed_for_new_item():
    settings = GlobalSettings(review_cycle_days=14, replenishment_cost=8, carrying_cost_rate=0.18)
    item = create_inventory_item(
        usage_rate=30,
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


def test_review_cycle_override_recalculates_lp_and_soq_without_changing_default():
    settings = GlobalSettings(review_cycle_days=7, replenishment_cost=1, carrying_cost_rate=0.18)
    item = create_inventory_item(
        usage_rate=60,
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
    assert item.oq > default_oq


def test_project_order_summary_previews_without_changing_the_session():
    settings = GlobalSettings(review_cycle_days=7)
    item = create_inventory_item(
        usage_rate=60,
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
        usage_rate=30,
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


def test_asq_month_end_can_raise_op():
    state = SimulationState()
    state.items.append(
        create_inventory_item(
            usage_rate=40,
            lead_time=30,
            item_cost=100,
            pna=10,
            safety_allowance=0.1,
            standard_pack=1,
            global_settings=state.global_settings,
            hits_per_month=10,
        )
    )
    item = state.items[0]
    baseline = item.op
    item.asq_hits_period = 4
    item.asq_usage_period = baseline * 6
    summary = apply_asq_month_end(state)
    assert summary["changed"] == 1
    assert item.op > baseline
    assert item.asq_hits_period == 0


def test_tick_state_updates_inventory_and_cost_buckets(monkeypatch):
    state = SimulationState()
    item = create_inventory_item(
        usage_rate=30,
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
