from __future__ import annotations

import dash
import dash_bootstrap_components as dbc
from dash import ClientsideFunction, Input, Output, State
from dash import ctx as dash_ctx
from dash.exceptions import PreventUpdate

from ..models import default_state
from ..services.simulation import tick_state
from ..services.training import active_level, build_level_state, build_simulator_state
from ..ui.components import (
    build_exception_center,
    build_inventory_table,
    build_kpi_strip,
    costs_card_children,
    inventory_graph_style,
    lesson_compact_summary_children,
    refresh_inventory_figure,
    sales_card_children,
    service_card_children,
)
from ..ui.grids import build_inventory_rows
from ..ui.layout_dashboard import SIM_MAX_DAYS_PER_UPDATE, sim_pace, sim_speed_readout
from .common import CallbackRegistrarContext


def _day_label(state) -> str:
    level = active_level(state)
    return f"Day {state.day} / {level.day_window + 1}" if level else f"Day {state.day}"


def _status_label(state) -> str:
    if state.is_initialized:
        return "Status: Running"
    if state.training.lesson_status == "passed":
        return "Status: Lesson complete"
    if state.training.lesson_status == "failed":
        return "Status: Lesson failed"
    return "Status: Ready" if state.training.current_view != "main_menu" else "Status: Academy menu"


def _start_button_view(state, ctx: CallbackRegistrarContext) -> tuple[str, str, bool]:
    terminal = ctx.lesson_terminal(state)
    label, class_name = ctx.start_button_state(
        state,
        running=state.is_initialized,
        disabled=terminal,
        resumable=(
            not state.is_initialized
            and state.day > 1
            and state.training.current_view != "main_menu"
            and not terminal
        ),
    )
    return label, class_name, terminal


def _lesson_tick_session_revision(lesson_terminal: bool, session_revision, ctx):
    if lesson_terminal:
        return ctx.next_session_revision(session_revision)
    return dash.no_update


def _inventory_table_update(state, triggered_id):
    # A day tick only changes row values, so the mounted grid keeps its layout and
    # refresh_inventory_rows swaps the rows in. Rebuilding the grid here remounts it,
    # and AG Grid paints one frame at default column widths with a horizontal
    # scrollbar before sizeToFit and the auto page size settle. Only rebuild when
    # the grid has nothing mounted yet.
    if triggered_id == "dashboard-tick" and state.items:
        return dash.no_update
    # Lessons and the simulator configure the grid differently (autoHeight versus a
    # fixed height with auto page size). Since Dash 4.5 a returned grid with the same
    # id is updated in place, and AG Grid keeps the lesson's measured body height, so
    # the simulator showed only a few rows per page. Remount it as Dash 4.4 did.
    return dash.remount(build_inventory_table(state))


def advance_days(state, days: int) -> int:
    """Tick ``days`` simulated days, stopping early when a lesson ends.

    Returns how many order points ASQ month-end changed along the way.
    """
    asq_changed = 0
    for _ in range(days):
        summary = tick_state(state)
        asq_changed += summary["asq_changed"]
        if summary.get("lesson_completed"):
            state.is_initialized = False
            break
    return asq_changed


def _requested_days(tick_request) -> int:
    try:
        days = int(tick_request.get("days") or 1)
    except TypeError, ValueError:
        days = 1
    return min(SIM_MAX_DAYS_PER_UPDATE, max(1, days))


def _snapshot_open_state(snapshot_open_data) -> bool:
    return bool(
        snapshot_open_data.get("open")
        if isinstance(snapshot_open_data, dict)
        else snapshot_open_data
    )


def register_simulation_callbacks(ctx: CallbackRegistrarContext) -> None:
    app = ctx.app

    @app.callback(
        [
            Output("day-display", "children"),
            Output("inventory-graph", "figure"),
            Output("inventory-graph", "style"),
            Output("service-card", "children"),
            Output("costs-card", "children"),
            Output("sales-card", "children"),
            Output("kpi-strip", "children"),
            Output("inventory-table-shell", "children"),
            Output("exception-center-shell", "children"),
        ],
        Input("user-data-store", "data"),
        Input("dashboard-layout-revision", "data"),
        Input("dashboard-tick", "data"),
        Input("theme-store", "data"),
        State("inventory-graph", "figure"),
        State("lesson-snapshot-open-store", "data"),
        prevent_initial_call="initial_duplicate",
        # The figure State makes the request ~13 KB; gzip it in the browser.
        compress_payload=True,
    )
    def render_dashboard(
        client_data,
        _dashboard_layout_revision,
        _dashboard_tick,
        theme,
        current_figure,
        snapshot_open_data,
    ):
        session_id = (client_data or {}).get("uuid")
        state = ctx.repository.get_or_create(session_id) if session_id else default_state()
        theme_name = ctx.theme_name(theme)
        return (
            _day_label(state),
            refresh_inventory_figure(state, theme_name, current_figure),
            inventory_graph_style(state),
            service_card_children(state, _snapshot_open_state(snapshot_open_data)),
            costs_card_children(state),
            sales_card_children(state),
            build_kpi_strip(state),
            _inventory_table_update(state, dash_ctx.triggered_id),
            build_exception_center(state),
        )

    @app.callback(
        Output("inventory-table-grid", "rowData"),
        Input("dashboard-tick", "data"),
        State("user-data-store", "data"),
        prevent_initial_call=True,
    )
    def refresh_inventory_rows(_dashboard_tick, client_data):
        state = ctx.current_state(client_data)
        if not state.items:
            raise PreventUpdate
        return build_inventory_rows(state)

    # The browser asks for one update at a time (assets/sim_clock.js): the
    # interval fires, the gate sends tick-request, and the next request waits for
    # tick-ack. Without the gate, overlapping requests made Dash discard redraws.
    app.clientside_callback(
        ClientsideFunction(namespace="imsimSimClock", function_name="onInterval"),
        Output("tick-request", "data"),
        Input("interval-component", "n_intervals"),
        State("sim-pace", "data"),
        State("interval-component", "disabled"),
        prevent_initial_call=True,
    )
    app.clientside_callback(
        ClientsideFunction(namespace="imsimSimClock", function_name="onAck"),
        Output("tick-clock-sink", "data"),
        Input("tick-ack", "data"),
        State("sim-pace", "data"),
        State("interval-component", "disabled"),
        prevent_initial_call=True,
    )
    # The grid only exists once a lesson or the simulator has rendered it, so the
    # tick hands its rows to a store and the browser copies them in.
    app.clientside_callback(
        """
        function(rows) {
          return rows ? rows : window.dash_clientside.no_update;
        }
        """,
        Output("inventory-table-grid", "rowData", allow_duplicate=True),
        Input("inventory-rows-store", "data"),
        prevent_initial_call=True,
    )

    @app.callback(
        [
            Output("day-display", "children", allow_duplicate=True),
            Output("sim-status", "children", allow_duplicate=True),
            Output("start-button", "children", allow_duplicate=True),
            Output("start-button", "className", allow_duplicate=True),
            Output("start-button", "disabled", allow_duplicate=True),
            Output("lesson-compact-summary", "children", allow_duplicate=True),
            Output("session-revision", "data", allow_duplicate=True),
            Output("asq-apply-feedback", "children", allow_duplicate=True),
            Output("interval-component", "disabled", allow_duplicate=True),
            Output("inventory-graph", "figure", allow_duplicate=True),
            Output("service-card", "children", allow_duplicate=True),
            Output("costs-card", "children", allow_duplicate=True),
            Output("sales-card", "children", allow_duplicate=True),
            Output("kpi-strip", "children", allow_duplicate=True),
            Output("exception-center-shell", "children", allow_duplicate=True),
            Output("inventory-rows-store", "data"),
            Output("tick-ack", "data"),
        ],
        Input("tick-request", "data"),
        State("user-data-store", "data"),
        State("session-revision", "data"),
        State("theme-store", "data"),
        State("inventory-graph", "figure"),
        State("lesson-snapshot-open-store", "data"),
        prevent_initial_call=True,
        # Every tick sends the current figure (~11 KB) so the server can patch it.
        # Dash 4.5 gzips requests over 5 KB in the browser before sending them.
        compress_payload=True,
    )
    def advance_simulation(
        tick_request,
        client_data,
        session_revision,
        theme,
        current_figure,
        snapshot_open_data,
    ):
        """Advance the requested days and return the whole dashboard in one response.

        Every exit answers on tick-ack so the browser's clock can send the next
        request; ``running`` tells it whether to keep going.
        """
        if not isinstance(tick_request, dict):
            raise PreventUpdate
        seq = tick_request.get("seq")
        output_count = len(dash_ctx.outputs_list)

        def ack_only(running: bool):
            return (*([dash.no_update] * (output_count - 1)), {"seq": seq, "running": running})

        session_id = (client_data or {}).get("uuid")
        if not session_id:
            return ack_only(False)
        try:
            session_id, state = ctx.require_session(client_data)
        except PreventUpdate:
            return ack_only(False)
        if not state.items:
            return ack_only(False)

        asq_changed = 0
        if state.is_initialized:
            asq_changed = advance_days(state, _requested_days(tick_request))
            try:
                ctx.persist_state(session_id, state)
            except PreventUpdate:
                # Another process saved this session first. Drop this update; the
                # next request reloads the saved state.
                return ack_only(True)
        elif not ctx.lesson_terminal(state):
            return ack_only(False)
        # A request that was already on its way when the lesson ended lands here.
        # Return the terminal UI again without advancing or saving the session.
        feedback = dash.no_update
        if asq_changed:
            feedback = dbc.Alert(
                f"ASQ month-end changed the order point of {asq_changed} item(s).",
                color="info",
                duration=4000,
            )
        start_label, start_class, start_disabled = _start_button_view(state, ctx)
        in_lesson = state.training.current_view != "simulator"
        theme_name = ctx.theme_name(theme)
        return (
            _day_label(state),
            _status_label(state),
            start_label,
            start_class,
            start_disabled,
            lesson_compact_summary_children(state) if in_lesson else dash.no_update,
            (
                _lesson_tick_session_revision(ctx.lesson_terminal(state), session_revision, ctx)
                if in_lesson
                else dash.no_update
            ),
            feedback,
            not state.is_initialized,
            refresh_inventory_figure(state, theme_name, current_figure),
            service_card_children(state, _snapshot_open_state(snapshot_open_data)),
            costs_card_children(state),
            sales_card_children(state),
            build_kpi_strip(state),
            build_exception_center(state),
            build_inventory_rows(state),
            {"seq": seq, "running": state.is_initialized},
        )

    @app.callback(
        Output("session-revision", "data", allow_duplicate=True),
        Input("start-button", "n_clicks"),
        State("user-data-store", "data"),
        State("session-revision", "data"),
        prevent_initial_call=True,
    )
    def toggle_simulation(n_clicks, client_data, session_revision):
        if not n_clicks:
            raise PreventUpdate
        session_id, state = ctx.require_session(client_data)
        if (
            state.training.current_view == "main_menu"
            or not state.items
            or ctx.lesson_terminal(state)
        ):
            raise PreventUpdate
        state.is_initialized = not state.is_initialized
        if state.is_initialized and state.training.current_view == "lesson":
            state.training.lesson_status = "running"
        ctx.persist_state(session_id, state)
        return ctx.next_session_revision(session_revision)

    @app.callback(
        [
            Output("session-revision", "data", allow_duplicate=True),
            Output("asq-apply-feedback", "children", allow_duplicate=True),
            Output("lesson-snapshot-open-store", "data", allow_duplicate=True),
            Output("dashboard-tick", "data", allow_duplicate=True),
        ],
        Input("reset-button", "n_clicks"),
        State("user-data-store", "data"),
        State("session-revision", "data"),
        State("dashboard-tick", "data"),
        prevent_initial_call=True,
    )
    def reset_simulation(n_clicks, client_data, session_revision, dashboard_tick):
        if not n_clicks:
            raise PreventUpdate
        session_id = (client_data or {}).get("uuid", "__bootstrap__")
        current = (
            ctx.repository.get_or_create(session_id)
            if session_id != "__bootstrap__"
            else default_state()
        )
        if current.training.current_view == "lesson" and current.training.active_level_id:
            state = build_level_state(current.training.active_level_id, current.training)
        elif current.training.current_view == "simulator":
            state = build_simulator_state(current.training)
        else:
            from ..services.training import reset_progress_state

            state = reset_progress_state()
        ctx.carry_revision(state, current)
        if session_id != "__bootstrap__":
            ctx.persist_state(session_id, state)
        return (
            ctx.next_session_revision(session_revision),
            dash.no_update,
            {"open": False},
            ctx.next_session_revision(dashboard_tick),
        )

    @app.callback(
        [
            Output("interval-component", "interval"),
            Output("sim-pace", "data"),
            Output("sim-speed-readout", "children"),
        ],
        Input("sim-speed-slider", "value"),
    )
    def set_sim_speed(ticks_per_second):
        if ticks_per_second is None:
            raise PreventUpdate
        pace = sim_pace(ticks_per_second)
        return pace["interval_ms"], pace, sim_speed_readout(ticks_per_second)
