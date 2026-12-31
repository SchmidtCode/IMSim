from __future__ import annotations

import json
import time

import dash
import dash_bootstrap_components as dbc
from dash import Input, Output, State, html
from dash.exceptions import PreventUpdate

from ..services.maintenance import MAINTENANCE_POLL_ACTIVE_MS, MAINTENANCE_POLL_IDLE_MS
from ..services.maintenance_state import MaintenanceState
from .common import CallbackRegistrarContext


def _restart_notice(state: MaintenanceState) -> html.Div:
    return html.Div(
        dbc.Card(
            dbc.CardBody(
                [
                    html.Strong(state.message),
                    html.Div(
                        "Your progress is saved. This page reloads when IMSim is back.",
                        className="small text-muted",
                    ),
                ]
            ),
            className="maintenance-card maintenance-card-restart",
        ),
        role="status",
    )


def _shutdown_notice(state: MaintenanceState, remaining: float) -> dbc.Card:
    mins = int(remaining // 60)
    secs = int(remaining % 60)
    return dbc.Card(
        dbc.CardBody(
            [
                html.Div(
                    [
                        html.Strong(state.message),
                        html.Span(f" shutting down in {mins:02d}:{secs:02d}", className="ms-2"),
                    ]
                ),
                html.Small(
                    "Sessions are auto-saved and simulation pauses in the final minute.",
                    className="text-muted",
                ),
            ]
        ),
        className="maintenance-card",
    )


def register_maintenance_callbacks(ctx: CallbackRegistrarContext) -> None:
    app = ctx.app

    # "theme-preference-store" keeps the user's explicit choice in localStorage.
    # Without one, the theme follows the operating system (see assets/theme.js).
    app.clientside_callback(
        """
        function (preference, systemTheme) {
            if (window.imsimTheme) {
                return window.imsimTheme.resolve(preference, systemTheme);
            }
            return preference === "dark" ? "dark" : "light";
        }
        """,
        Output("theme-store", "data"),
        Input("theme-preference-store", "data"),
        Input("system-theme-store", "data"),
    )

    @app.callback(
        Output("theme-preference-store", "data"),
        Input("theme-toggle", "n_clicks"),
        Input("academy-theme-toggle", "n_clicks"),
        State("theme-store", "data"),
        prevent_initial_call=True,
    )
    def toggle_theme(_simulator_clicks, _academy_clicks, current_theme):
        return "dark" if current_theme != "dark" else "light"

    toggle_class = ctx.button_class("ghost", "theme-toggle-button button-sm")
    theme_classes = {
        theme: {
            "app": f"imsim-theme theme-{theme}",
            "toggleLabel": "Light Mode" if theme == "dark" else "Dark Mode",
            "modalSuffix": " theme-dark" if theme == "dark" else "",
        }
        for theme in ("light", "dark")
    }
    # Runs in the browser so a stored or system dark theme applies without a server round trip.
    app.clientside_callback(
        f"""
        function (theme) {{
            var current = theme === "dark" ? "dark" : "light";
            var classes = {json.dumps(theme_classes)}[current];
            var toggleClass = {json.dumps(toggle_class)};
            var suffix = classes.modalSuffix;
            document.documentElement.setAttribute("data-imsim-theme", current);
            return [
                classes.app,
                current,
                classes.toggleLabel,
                toggleClass,
                classes.toggleLabel,
                toggleClass,
                "lesson-intro-content" + suffix,
                "imsim-modal-content" + suffix,
                "imsim-modal-content" + suffix,
                "imsim-modal-content custom-order-modal-content" + suffix,
                "imsim-modal-content" + suffix
            ];
        }}
        """,
        [
            Output("app-theme", "className"),
            Output("app-theme", "data-bs-theme"),
            Output("theme-toggle", "children"),
            Output("theme-toggle", "className"),
            Output("academy-theme-toggle", "children"),
            Output("academy-theme-toggle", "className"),
            Output("lesson-intro-modal", "content_class_name"),
            Output("reference-modal", "content_class_name"),
            Output("add-item-modal", "content_class_name"),
            Output("place-custom-order-modal", "content_class_name"),
            Output("po-overview-modal", "content_class_name"),
        ],
        Input("theme-store", "data"),
    )

    @app.callback(
        Output("reference-modal", "is_open"),
        Input("academy-reference-button", "n_clicks"),
        Input("experience-reference-button", "n_clicks"),
        Input("reference-modal-close", "n_clicks"),
        State("reference-modal", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_reference_modal(
        academy_clicks,
        experience_clicks,
        close_clicks,
        is_open,
    ):
        triggered = dash.ctx.triggered_id
        if triggered in {
            "academy-reference-button",
            "experience-reference-button",
        } and any([academy_clicks, experience_clicks]):
            return True
        if triggered == "reference-modal-close" and close_clicks:
            return False
        return is_open

    @app.callback(
        Output("gh-footer-store", "data"),
        Input("gh-footer-hide", "n_clicks"),
        Input("gh-footer-show", "n_clicks"),
        prevent_initial_call=True,
    )
    def toggle_footer(hide_clicks, show_clicks):
        if dash.ctx.triggered_id == "gh-footer-show" and show_clicks:
            return True
        if dash.ctx.triggered_id == "gh-footer-hide" and hide_clicks:
            return False
        raise PreventUpdate

    @app.callback(
        Output("gh-footer", "style"),
        Output("gh-footer-show", "style"),
        Input("gh-footer-store", "data"),
    )
    def set_footer_visibility(is_visible):
        if is_visible is False:
            return {"display": "none"}, {}
        return {}, {"display": "none"}

    @app.callback(
        [
            Output("maintenance-banner", "children"),
            Output("sim-status", "children", allow_duplicate=True),
            Output("interval-component", "disabled", allow_duplicate=True),
            Output("start-button", "children", allow_duplicate=True),
            Output("start-button", "className", allow_duplicate=True),
            Output("start-button", "disabled", allow_duplicate=True),
            Output("shutdown-poll", "interval"),
            Output("maintenance-locked", "data"),
        ],
        Input("shutdown-poll", "n_intervals"),
        State("shutdown-poll", "interval"),
        prevent_initial_call=True,
    )
    def maintenance_heartbeat(_n, current_interval):
        state = ctx.maintenance.heartbeat()
        interval = MAINTENANCE_POLL_ACTIVE_MS if state.active else MAINTENANCE_POLL_IDLE_MS
        interval_update = dash.no_update if interval == current_interval else interval
        if not state.active:
            return (
                html.Div(),
                dash.no_update,
                dash.no_update,
                dash.no_update,
                dash.no_update,
                dash.no_update,
                interval_update,
                False,
            )
        remaining = max(0.0, state.at - time.time())
        banner = _restart_notice(state) if state.restarting else _shutdown_notice(state, remaining)
        if state.restarting or remaining <= 60:
            return (
                banner,
                "Status: Paused (maintenance)",
                True,
                "Disabled for Maintenance",
                ctx.button_class("secondary", "button-pill"),
                True,
                interval_update,
                True,
            )
        return (
            banner,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            interval_update,
            dash.no_update,
        )

    # When a lock ends, reload: that unlocks the page and, after an update, loads the
    # new version. Requests fail while the server is down, so this waits until it's back.
    app.clientside_callback(
        """
        function (locked) {
            if (locked) {
                window.imsimMaintenanceLocked = true;
            } else if (window.imsimMaintenanceLocked) {
                window.imsimMaintenanceLocked = false;
                window.location.reload();
            }
            return window.dash_clientside.no_update;
        }
        """,
        Output("maintenance-reload-sink", "data"),
        Input("maintenance-locked", "data"),
    )
