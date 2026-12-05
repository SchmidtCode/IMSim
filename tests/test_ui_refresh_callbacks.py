from __future__ import annotations

import dash
from dash_ag_grid import AgGrid

import imsim.ui.components as ui_components
from imsim.callbacks.simulation import (
    _inventory_table_update,
    _lesson_tick_session_revision,
    _requested_days,
    advance_days,
)
from imsim.callbacks.training import (
    _dashboard_layout_revision_update,
    dashboard_shell_class_name,
)
from imsim.services.simulation import place_purchase_orders
from imsim.services.training import build_level_state, build_simulator_state
from imsim.ui.layout_dashboard import SIM_MAX_DAYS_PER_UPDATE


def _walk_components(component):
    yield component
    children = getattr(component, "children", None)
    if children is None or isinstance(children, str):
        return
    if isinstance(children, (list, tuple)):
        for child in children:
            yield from _walk_components(child)
        return
    yield from _walk_components(children)


def _output_pairs(spec):
    outputs = spec["output"]
    if not isinstance(outputs, list):
        outputs = [outputs]
    return {(output.component_id, output.component_property) for output in outputs}


def _input_pairs(spec):
    return {(input_spec["id"], input_spec["property"]) for input_spec in spec["inputs"]}


def _runs_in_browser(spec):
    # Dash keeps a Python function only for server callbacks.
    return "callback" not in spec


def _find_callback(dash_app, required_outputs):
    required = set(required_outputs)
    for spec in dash_app.callback_map.values():
        if required.issubset(_output_pairs(spec)):
            return spec
    raise AssertionError(f"Callback with outputs {sorted(required)} not found")


def test_components_facade_exports_existing_ui_surface():
    expected = {
        "_grid_theme_class",
        "_plot_base_layout",
        "_plot_line",
        "_plot_marker",
        "_plot_marker_outline",
        "academy_level_card_children",
        "build_custom_order_grid",
        "build_exception_center",
        "build_inventory_figure",
        "build_inventory_rows",
        "build_inventory_table",
        "build_kpi_strip",
        "build_po_overview_grid",
        "github_footer_card",
        "inventory_graph_style",
        "refresh_inventory_figure",
        "service_card_children",
    }
    assert expected <= set(ui_components.__all__)
    assert all(hasattr(ui_components, name) for name in expected)


def test_layout_keeps_callback_target_ids(dash_app):
    component_ids = {
        getattr(component, "id", None)
        for component in _walk_components(dash_app.layout)
        if getattr(component, "id", None)
    }
    assert {
        "academy-menu-shell",
        "lesson-shell",
        "simulator-shell",
        "dashboard-shell",
        "academy-cheat-code-button",
        "reference-modal",
        "add-item-modal",
        "place-custom-order-modal",
        "po-overview-modal",
        "inventory-graph",
        "inventory-table-shell",
        "custom-order-grid",
        "po-overview-grid",
        "dashboard-layout-revision",
        "lesson-snapshot-open-store",
    } <= component_ids


def test_validation_layout_covers_all_callback_outputs(dash_app):
    validation_layout = dash_app.validation_layout or dash_app.layout
    component_ids = {
        getattr(component, "id", None)
        for component in _walk_components(validation_layout)
        if isinstance(getattr(component, "id", None), str)
    }
    output_ids = {
        component_id
        for spec in dash_app.callback_map.values()
        for component_id, _property in _output_pairs(spec)
        if isinstance(component_id, str)
    }

    assert output_ids - component_ids == set()


def test_dashboard_render_waits_for_dashboard_layout_revision(dash_app):
    spec = _find_callback(
        dash_app,
        [
            ("inventory-graph", "figure"),
            ("inventory-graph", "style"),
            ("kpi-strip", "children"),
            ("inventory-table-shell", "children"),
            ("exception-center-shell", "children"),
        ],
    )
    assert _input_pairs(spec) == {
        ("user-data-store", "data"),
        ("dashboard-layout-revision", "data"),
        ("dashboard-tick", "data"),
        ("theme-store", "data"),
    }


def test_running_lesson_tick_does_not_rebuild_training_shell():
    class RevisionContext:
        def next_session_revision(self, revision):
            return int(revision or 0) + 1

    ctx = RevisionContext()

    assert _lesson_tick_session_revision(False, 7, ctx) is dash.no_update
    assert _lesson_tick_session_revision(True, 7, ctx) == 8


def test_dashboard_tick_does_not_remount_inventory_grid():
    # Remounting the grid on a tick flashes default column widths and a horizontal
    # scrollbar for a frame, so ticks must leave the mounted grid alone in every view.
    state = build_level_state("level-3")
    simulator_state = build_simulator_state()

    initial_table = _inventory_table_update(state, "light", "dashboard-layout-revision")
    initial_simulator_table = _inventory_table_update(
        simulator_state, "light", "dashboard-layout-revision"
    )
    lesson_tick = _inventory_table_update(state, "light", "dashboard-tick")
    simulator_tick = _inventory_table_update(simulator_state, "light", "dashboard-tick")

    assert isinstance(initial_table, AgGrid)
    assert isinstance(initial_simulator_table, AgGrid)
    assert lesson_tick is dash.no_update
    assert simulator_tick is dash.no_update


def test_inventory_grid_rows_refresh_on_dashboard_tick(dash_app):
    spec = _find_callback(dash_app, [("inventory-table-grid", "rowData")])

    assert _input_pairs(spec) == {("dashboard-tick", "data")}


def test_tick_updates_controls_and_dashboard_in_one_response(dash_app):
    # A tick used to bump dashboard-tick and redraw in a second request. Both now
    # come back together, so the day label and the panels always show the same day.
    spec = _find_callback(
        dash_app,
        [
            ("day-display", "children"),
            ("sim-status", "children"),
            ("start-button", "children"),
            ("start-button", "className"),
            ("start-button", "disabled"),
            ("lesson-compact-summary", "children"),
            ("interval-component", "disabled"),
            ("inventory-graph", "figure"),
            ("service-card", "children"),
            ("kpi-strip", "children"),
            ("exception-center-shell", "children"),
            ("inventory-rows-store", "data"),
            ("tick-ack", "data"),
        ],
    )
    assert _input_pairs(spec) == {("tick-request", "data")}
    assert ("dashboard-tick", "data") not in _output_pairs(spec)


def test_interval_only_reaches_the_server_through_the_clock_gate(dash_app):
    interval_listeners = [
        spec
        for spec in dash_app.callback_map.values()
        if ("interval-component", "n_intervals") in _input_pairs(spec)
    ]
    assert [_output_pairs(spec) for spec in interval_listeners] == [{("tick-request", "data")}]
    assert all(_runs_in_browser(spec) for spec in interval_listeners)

    ack_listeners = [
        spec
        for spec in dash_app.callback_map.values()
        if ("tick-ack", "data") in _input_pairs(spec)
    ]
    assert [_output_pairs(spec) for spec in ack_listeners] == [{("tick-clock-sink", "data")}]


def test_tick_rows_reach_the_grid_without_a_server_round_trip(dash_app):
    spec = _find_callback(dash_app, [("inventory-table-grid", "rowData")])
    rows_from_store = [
        spec
        for spec in dash_app.callback_map.values()
        if _input_pairs(spec) == {("inventory-rows-store", "data")}
    ]
    assert spec
    assert len(rows_from_store) == 1
    assert _output_pairs(rows_from_store[0]) == {("inventory-table-grid", "rowData")}
    assert _runs_in_browser(rows_from_store[0])


def test_advance_days_runs_each_requested_day():
    state = build_simulator_state()
    state.is_initialized = True
    start_day = state.day

    advance_days(state, 3)

    assert state.day == start_day + 3
    assert state.is_initialized


def test_advance_days_stops_when_the_lesson_ends():
    state = build_level_state("level-1")
    state.is_initialized = True
    state.training.lesson_status = "running"

    advance_days(state, 10_000)

    assert state.training.lesson_status in {"passed", "failed"}
    assert not state.is_initialized
    final_day = state.day
    advance_days(state, 5)
    assert state.day == final_day


def test_requested_days_are_clamped_to_the_fastest_pace():
    assert _requested_days({"days": 2}) == 2
    assert _requested_days({}) == 1
    assert _requested_days({"days": "x"}) == 1
    assert _requested_days({"days": 0}) == 1
    assert _requested_days({"days": 500}) == SIM_MAX_DAYS_PER_UPDATE


def test_training_shell_render_listens_to_session_revision(dash_app):
    spec = _find_callback(
        dash_app,
        [
            ("academy-menu-shell", "style"),
            ("lesson-shell", "style"),
            ("dashboard-shell", "className"),
            ("interval-component", "disabled"),
            ("dashboard-layout-revision", "data"),
        ],
    )
    assert _input_pairs(spec) == {
        ("user-data-store", "data"),
        ("session-revision", "data"),
    }


def test_dashboard_layout_revision_ignores_start_only_changes():
    class RevisionContext:
        def next_session_revision(self, revision):
            return int(revision or 0) + 1

    ctx = RevisionContext()
    state = build_level_state("level-3")
    initial_revision = _dashboard_layout_revision_update(state, 0, ctx)

    state.is_initialized = True
    state.training.lesson_status = "running"

    assert _dashboard_layout_revision_update(state, initial_revision, ctx) is dash.no_update

    state.day = 2
    assert _dashboard_layout_revision_update(state, initial_revision, ctx) is dash.no_update

    state.global_settings.review_cycle_days += 1
    changed_revision = _dashboard_layout_revision_update(state, initial_revision, ctx)
    assert changed_revision["revision"] == initial_revision["revision"] + 1


def test_dashboard_layout_revision_ignores_guided_order_data_changes():
    class RevisionContext:
        def next_session_revision(self, revision):
            return int(revision or 0) + 1

    ctx = RevisionContext()
    state = build_level_state("level-3")
    initial_revision = _dashboard_layout_revision_update(state, 0, ctx)

    place_purchase_orders(state)
    state.training.guided_orders_placed += 1

    assert _dashboard_layout_revision_update(state, initial_revision, ctx) is dash.no_update


def test_page_lifecycle_changes_refresh_session_state(dash_app):
    assert any(
        ("page-lifecycle-store", "data") in _input_pairs(spec)
        and ("session-revision", "data") in _output_pairs(spec)
        for spec in dash_app.callback_map.values()
    )


def test_academy_navigation_wires_final_lesson_button(dash_app):
    assert any(
        ("academy-level-19-button", "n_clicks") in _input_pairs(spec)
        for spec in dash_app.callback_map.values()
    )


def test_academy_navigation_resets_scroll_and_snapshot_state(dash_app):
    spec = _find_callback(
        dash_app,
        [
            ("session-revision", "data"),
            ("asq-apply-feedback", "children"),
            ("view-scroll-store", "data"),
            ("lesson-snapshot-open-store", "data"),
        ],
    )
    assert ("academy-simulator-button", "n_clicks") in _input_pairs(spec)
    assert ("return-to-menu-button", "n_clicks") in _input_pairs(spec)


def test_scroll_reset_only_listens_for_navigation_tokens(dash_app):
    spec = _find_callback(
        dash_app,
        [
            ("view-scroll-sink", "data"),
        ],
    )
    assert _input_pairs(spec) == {("view-scroll-store", "data")}


def test_dashboard_shell_class_names_follow_lesson_variants():
    assert "lesson-layout-workspace-basic" in dashboard_shell_class_name(
        build_level_state("level-3")
    )
    assert "lesson-layout-workspace-signal" in dashboard_shell_class_name(
        build_level_state("level-10")
    )
    assert "lesson-layout-workspace-advanced" in dashboard_shell_class_name(
        build_level_state("level-15")
    )
    assert "lesson-layout-workspace-certification" in dashboard_shell_class_name(
        build_level_state("level-19")
    )


def test_theme_callback_updates_control_modal_content_classes(dash_app):
    spec = _find_callback(
        dash_app,
        [
            ("lesson-intro-modal", "content_class_name"),
            ("reference-modal", "content_class_name"),
            ("add-item-modal", "content_class_name"),
            ("place-custom-order-modal", "content_class_name"),
            ("po-overview-modal", "content_class_name"),
        ],
    )
    assert _input_pairs(spec) == {("theme-store", "data")}


def test_reference_modal_toggle_is_wired(dash_app):
    spec = _find_callback(
        dash_app,
        [
            ("reference-modal", "is_open"),
        ],
    )
    assert _input_pairs(spec) == {
        ("academy-reference-button", "n_clicks"),
        ("experience-reference-button", "n_clicks"),
        ("reference-modal-close", "n_clicks"),
    }


def test_unlock_all_button_updates_progress(dash_app):
    matches = [
        spec
        for spec in dash_app.callback_map.values()
        if ("session-revision", "data") in _output_pairs(spec)
        and _input_pairs(spec) == {("academy-cheat-code-button", "n_clicks")}
    ]
    assert matches


def test_randomize_button_populates_manual_item_fields(dash_app):
    spec = _find_callback(
        dash_app,
        [
            ("usage-rate-input", "value"),
            ("lead-time-input", "value"),
            ("item-cost-input", "value"),
            ("pna-input", "value"),
            ("safety-allowance-input", "value"),
            ("standard-pack-input", "value"),
            ("hits-per-month-input", "value"),
        ],
    )
    assert _input_pairs(spec) == {("randomize-button", "n_clicks")}


def test_state_changes_emit_session_revision(dash_app):
    cases = [
        [
            ("dashboard-tick", "data"),
            ("session-revision", "data"),
            ("asq-apply-feedback", "children"),
        ],
        [
            ("session-revision", "data"),
            ("asq-apply-feedback", "children"),
            ("lesson-snapshot-open-store", "data"),
        ],
        [
            ("session-revision", "data"),
            ("inventory-table-grid", "rowData"),
        ],
        [
            ("session-revision", "data"),
            ("add-item-error", "children"),
        ],
        [("session-revision", "data"), ("update-params-conf", "children")],
        [
            ("review-cycle-override-feedback", "children"),
            ("session-revision", "data"),
        ],
        [("session-revision", "data"), ("upload-feedback", "children")],
        [
            ("custom-order-grid", "rowData"),
            ("custom-order-grid", "columnDefs"),
            ("session-revision", "data"),
        ],
        [
            ("po-overview-grid", "rowData"),
            ("po-overview-grid", "columnDefs"),
            ("po-overview-grid", "selectedRows"),
            ("session-revision", "data"),
        ],
    ]

    for required_outputs in cases:
        spec = _find_callback(dash_app, required_outputs)
        assert ("session-revision", "data") in _output_pairs(spec)
