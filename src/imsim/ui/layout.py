from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import dcc, html

from ..config import IMSimConfig
from ..models import default_state
from ..services.maintenance import MAINTENANCE_POLL_IDLE_MS
from .components import github_footer_card
from .layout_academy import (
    academy_menu_shell,
    lesson_shell,
    reference_modal,
)
from .layout_dashboard import SIM_SPEED_DEFAULT, dashboard_shell, sim_pace
from .layout_modals import add_item_modal, custom_order_modal, po_overview_modal


def _stores_and_intervals(config: IMSimConfig) -> list:
    return [
        dcc.Store(id="user-data-store", storage_type="local", data={}),
        dcc.Store(id="page-load", data=0),
        dcc.Store(id="gh-footer-store", storage_type="local", data=False),
        dcc.Store(id="upload-preview-data"),
        # Explicit light/dark choice, kept across visits. Empty means follow the OS.
        dcc.Store(id="theme-preference-store", storage_type="local", data=None),
        dcc.Store(id="system-theme-store", data=None),
        # The theme in effect for this page, resolved in the browser.
        dcc.Store(id="theme-store", data="light"),
        dcc.Store(id="session-revision", data=0),
        dcc.Store(id="dashboard-layout-revision", data=0),
        dcc.Store(id="dashboard-tick", data=0),
        dcc.Store(id="lesson-snapshot-open-store", data={"open": False}),
        dcc.Store(id="view-scroll-store"),
        dcc.Store(id="view-scroll-sink"),
        dcc.Store(id="page-lifecycle-store", data={"active": True, "reason": "initial"}),
        # The simulation clock. A clientside gate (assets/sim_clock.js) turns its
        # fires into tick-request, one at a time; the server answers on tick-ack.
        dcc.Interval(
            id="interval-component",
            interval=sim_pace(SIM_SPEED_DEFAULT)["interval_ms"],
            disabled=True,
        ),
        dcc.Store(id="sim-pace", data=sim_pace(SIM_SPEED_DEFAULT)),
        dcc.Store(id="tick-request"),
        dcc.Store(id="tick-ack"),
        dcc.Store(id="tick-clock-sink"),
        dcc.Store(id="inventory-rows-store"),
        dcc.Interval(
            id="shutdown-poll",
            interval=MAINTENANCE_POLL_IDLE_MS,
            n_intervals=0,
            disabled=not config.maintenance_enabled,
        ),
        html.Div(id="maintenance-banner"),
        # True while maintenance locks the page. The page reloads when that ends.
        dcc.Store(id="maintenance-locked", data=False),
        dcc.Store(id="maintenance-reload-sink"),
    ]


def build_layout(config: IMSimConfig):
    initial_state = default_state()
    return html.Div(
        dbc.Container(
            [
                *_stores_and_intervals(config),
                academy_menu_shell(initial_state),
                lesson_shell(),
                reference_modal(),
                dashboard_shell(),
                add_item_modal(),
                custom_order_modal(),
                po_overview_modal(),
                github_footer_card(config.github_url),
                html.Button(
                    "Show GitHub card",
                    id="gh-footer-show",
                    n_clicks=0,
                    className="imsim-button button-secondary footer-restore",
                    style={"display": "none"},
                    **{"aria-controls": "gh-footer"},
                ),
            ],
            fluid=True,
            # The page's one main landmark, for screen reader navigation.
            tag="main",
            className="imsim-shell py-4",
        ),
        id="app-theme",
        className="imsim-theme theme-light",
        **{"data-bs-theme": "light"},
    )
