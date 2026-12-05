from __future__ import annotations

import pytest

from imsim.callbacks.training import dashboard_shell_class_name
from imsim.services.training import academy_levels, build_level_state, build_simulator_state
from imsim.ui.panels import build_kpi_strip

SIMULATOR_LAYOUT_LESSONS = {14, 15, 16, 19}


def _class_names(component) -> str:
    return " ".join(str(getattr(component, "className", "") or "").split())


def _contains_class(components, class_name: str) -> bool:
    stack = list(components)
    while stack:
        component = stack.pop()
        if class_name in _class_names(component).split():
            return True
        children = getattr(component, "children", None)
        if isinstance(children, list | tuple):
            stack.extend(children)
        elif children is not None and not isinstance(children, str):
            stack.append(children)
    return False


@pytest.mark.parametrize("level", academy_levels(), ids=lambda level: level.level_id)
def test_kpi_lessons_share_the_simulator_layout(level):
    state = build_level_state(level.level_id)
    expected = level.index in SIMULATOR_LAYOUT_LESSONS

    assert ("simulator-layout" in dashboard_shell_class_name(state).split()) is expected
    if expected:
        assert _contains_class(build_kpi_strip(state), "simulator-metrics")


def test_simulator_keeps_its_own_class_and_the_shared_layout():
    classes = dashboard_shell_class_name(build_simulator_state()).split()

    assert "simulator-dashboard" in classes
    assert "simulator-layout" in classes


def test_lesson_fill_gauge_uses_the_lesson_target():
    strip = build_kpi_strip(build_level_state("level-15"))

    assert "Target: 92%" in str(strip)
    assert "Target: 95%" in str(build_kpi_strip(build_simulator_state()))
