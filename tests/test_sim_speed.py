from __future__ import annotations

from imsim.ui.layout_dashboard import (
    SIM_SPEED_DEFAULT,
    SIM_SPEED_MIN,
    SIM_SPEED_STEP,
    dashboard_shell,
    sim_speed_label,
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
