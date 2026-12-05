from __future__ import annotations

import pytest

from imsim.ui.layout_dashboard import (
    SIM_MAX_UPDATES_PER_SECOND,
    SIM_SPEED_DEFAULT,
    SIM_SPEED_MAX,
    SIM_SPEED_MIN,
    SIM_SPEED_STEP,
    dashboard_shell,
    sim_pace,
    sim_speed_label,
    sim_speed_readout,
)


def _find(component, component_id):
    if getattr(component, "id", None) == component_id:
        return component
    children = getattr(component, "children", None)
    if children is None or isinstance(children, str):
        return None
    for child in children if isinstance(children, list | tuple) else [children]:
        found = _find(child, component_id)
        if found is not None:
            return found
    return None


def test_speed_slider_offers_speeds_below_half_a_tick():
    slider = _find(dashboard_shell(), "sim-speed-slider")

    assert slider.min == SIM_SPEED_MIN < 0.5
    assert slider.step == SIM_SPEED_STEP
    assert slider.value == SIM_SPEED_DEFAULT


def test_speed_labels_show_fractional_speeds_exactly():
    assert sim_speed_label(1.0) == "1 tick/sec"
    assert sim_speed_label(0.25) == "0.25 ticks/sec"
    assert sim_speed_label(0.75) == "0.75 ticks/sec"
    assert sim_speed_label(2.0) == "2 ticks/sec"


def test_slow_speeds_move_one_day_per_update():
    assert sim_pace(1.0) == {"days": 1, "interval_ms": 1000}
    assert sim_pace(0.25) == {"days": 1, "interval_ms": 4000}
    assert sim_pace(SIM_MAX_UPDATES_PER_SECOND) == {"days": 1, "interval_ms": 250}


def test_fast_speeds_batch_days_so_updates_stay_under_the_cap():
    assert sim_pace(6.0) == {"days": 2, "interval_ms": 333}
    assert sim_pace(4.25)["days"] == 2


@pytest.mark.parametrize(
    "speed",
    [
        SIM_SPEED_MIN + step * SIM_SPEED_STEP
        for step in range(int((SIM_SPEED_MAX - SIM_SPEED_MIN) / SIM_SPEED_STEP) + 1)
    ],
)
def test_every_slider_speed_keeps_its_simulated_rate(speed):
    pace = sim_pace(speed)
    updates_per_second = 1000.0 / pace["interval_ms"]

    assert updates_per_second <= SIM_MAX_UPDATES_PER_SECOND + 0.01
    assert pace["days"] * updates_per_second == pytest.approx(speed, rel=0.01)


def test_speed_readout_names_multi_day_steps():
    assert sim_speed_readout(2.0) == "2 ticks/sec"
    label, note = sim_speed_readout(6.0)
    assert label == "6 ticks/sec"
    assert note.children == "· 2 days per update"
    assert note.className == "speed-readout-note"
