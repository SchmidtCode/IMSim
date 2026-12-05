from __future__ import annotations

import dash
import dash_bootstrap_components as dbc
from dash import Input, Output, State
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
from ..ui.layout_dashboard import SIM_SPEED_MAX, SIM_SPEED_MIN, sim_speed_label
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


def _inventory_table_update(state, theme_name: str, triggered_id):
    # A day tick only changes row values, so the mounted grid keeps its layout and
    # refresh_inventory_rows swaps the rows in. Rebuilding the grid here remounts it,
    # and AG Grid paints one frame at default column widths with a horizontal
    # scrollbar before sizeToFit and the auto page size settle. Only rebuild when
    # the grid has nothing mounted yet.
    if triggered_id == "dashboard-tick" and state.items:
        return dash.no_update
    return build_inventory_table(state, theme_name)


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
            _inventory_table_update(state, theme_name, dash_ctx.triggered_id),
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

    @app.callback(
        [
            Output("day-display", "children", allow_duplicate=True),
            Output("sim-status", "children", allow_duplicate=True),
            Output("start-button", "children", allow_duplicate=True),
            Output("start-button", "className", allow_duplicate=True),
            Output("start-button", "disabled", allow_duplicate=True),
            Output("lesson-compact-summary", "children", allow_duplicate=True),
            Output("dashboard-tick", "data", allow_duplicate=True),
            Output("session-revision", "data", allow_duplicate=True),
            Output("asq-apply-feedback", "children", allow_duplicate=True),
            Output("interval-component", "disabled", allow_duplicate=True),
        ],
        Input("interval-component", "n_intervals"),
        State("user-data-store", "data"),
        State("dashboard-tick", "data"),
        State("session-revision", "data"),
        prevent_initial_call=True,
    )
    def update_on_interval(n_intervals, client_data, dashboard_tick, session_revision):
        if not n_intervals:
            raise PreventUpdate
        session_id, state = ctx.require_session(client_data)
        if not state.items:
            raise PreventUpdate

        asq_changed = 0
        if state.is_initialized:
            summary = tick_state(state)
            if summary.get("lesson_completed"):
                state.is_initialized = False
            ctx.persist_state(session_id, state)
            asq_changed = summary["asq_changed"]
        elif not ctx.lesson_terminal(state):
            raise PreventUpdate
        # A newer interval request can supersede the response that first completed the lesson.
        # Return the terminal UI again without advancing or saving the session.
        feedback = dash.no_update
        if asq_changed:
            feedback = dbc.Alert(
                f"ASQ month-end applied on {asq_changed} item(s).",
                color="info",
                duration=4000,
            )
        next_tick = ctx.next_session_revision(dashboard_tick)
        interval_disabled = not state.is_initialized
        start_label, start_class, start_disabled = _start_button_view(state, ctx)
        immediate_ui = (
            _day_label(state),
            _status_label(state),
            start_label,
            start_class,
            start_disabled,
        )
        compact_summary = (
            dash.no_update
            if state.training.current_view == "simulator"
            else lesson_compact_summary_children(state)
        )
        if state.training.current_view == "simulator":
            return (
                *immediate_ui,
                compact_summary,
                next_tick,
                dash.no_update,
                feedback,
                interval_disabled,
            )
        return (
            *immediate_ui,
            compact_summary,
            next_tick,
            _lesson_tick_session_revision(ctx.lesson_terminal(state), session_revision, ctx),
            feedback,
            interval_disabled,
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
            Output("sim-speed-readout", "children"),
        ],
        Input("sim-speed-slider", "value"),
    )
    def set_sim_speed(ticks_per_second):
        if ticks_per_second is None:
            raise PreventUpdate
        ticks_per_second = min(SIM_SPEED_MAX, max(SIM_SPEED_MIN, float(ticks_per_second)))
        interval_ms = int(round(1000.0 / ticks_per_second))
        return interval_ms, sim_speed_label(ticks_per_second)
