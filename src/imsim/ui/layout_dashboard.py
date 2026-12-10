from __future__ import annotations

import math
from typing import Any

import dash_bootstrap_components as dbc
from dash import dcc, html

from .primitives import (
    action_button,
    hero_card,
    number_field,
    optional_id,
    review_cycle_override_control,
    shell_card,
    toggle_field,
)

# Ticks per second. The floor allows one simulated day every four seconds.
SIM_SPEED_MIN = 0.25
SIM_SPEED_MAX = 6.0
SIM_SPEED_STEP = 0.25
SIM_SPEED_DEFAULT = 1.0


# The dashboard redraws at most this many times per second. Faster speeds move
# several days per redraw, so every update is the same size and the browser never
# falls behind the server.
SIM_MAX_UPDATES_PER_SECOND = 4.0


def clamp_sim_speed(ticks_per_second: float) -> float:
    return min(SIM_SPEED_MAX, max(SIM_SPEED_MIN, float(ticks_per_second)))


def sim_pace(ticks_per_second: float) -> dict[str, int]:
    """How a speed is delivered: whole days per update and the time between updates.

    Up to ``SIM_MAX_UPDATES_PER_SECOND`` every update is one day. Above it, the
    days per update grow with the speed, and the gap stretches to match, so the
    simulated rate stays exact while the redraw rate stays between half the cap
    and the cap.
    """
    ticks_per_second = clamp_sim_speed(ticks_per_second)
    days = max(1, math.ceil(ticks_per_second / SIM_MAX_UPDATES_PER_SECOND - 1e-9))
    return {"days": days, "interval_ms": int(round(1000.0 * days / ticks_per_second))}


def sim_speed_label(ticks_per_second: float) -> str:
    if abs(ticks_per_second - 1.0) < 1e-9:
        return "1 tick/sec"
    return f"{ticks_per_second:g} ticks/sec"


def sim_speed_readout(ticks_per_second: float) -> str | list:
    days = sim_pace(ticks_per_second)["days"]
    label = sim_speed_label(clamp_sim_speed(ticks_per_second))
    if days == 1:
        return label
    return [label, html.Span(f"· {days} days per update", className="speed-readout-note")]


SIM_MAX_DAYS_PER_UPDATE = sim_pace(SIM_SPEED_MAX)["days"]


_GRAPH_CONFIG = {
    "responsive": True,
    "displaylogo": False,
    "showSendToCloud": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "toggleSpikelines"],
}

_POLICY_CONTROLS = (
    ("number", "Review Cycle", "review-cycle-input", {"value": 14, "min_value": 1}),
    ("number", "R-Cost", "r-cost-input", {"value": 8, "min_value": 0, "step": 0.01}),
    (
        "number",
        "K-Cost %",
        "k-cost-input",
        {"value": 18, "min_value": 0, "step": 0.1},
    ),
    (
        "number",
        "Stockout $/unit",
        "stockout-penalty-input",
        {"value": 5, "min_value": 0, "step": 0.01},
    ),
    (
        "number",
        "Expedite %/day",
        "expedite-rate-input",
        {"value": 3, "min_value": 0, "step": 0.1},
    ),
    (
        "number",
        "GM %",
        "gm-input",
        {"value": 15, "min_value": 0, "max_value": 99, "step": 0.1},
    ),
    (
        "number",
        "Realization %",
        "realization-input",
        {"value": 100, "min_value": 50, "max_value": 100, "step": 0.1},
    ),
)

_ASQ_CONTROLS = (
    ("toggle", "Enable ASQ OP adjuster", "asq-enabled", {"enabled": True}),
    ("number", "Min Hits", "asq-min-hits", {"value": 3, "min_value": 0}),
    (
        "number",
        "Max $ Diff",
        "asq-max-diff",
        {"value": 2500, "min_value": 0, "step": 0.01},
    ),
    ("number", "Period Days", "asq-period-days", {"value": 30, "min_value": 1}),
    (
        "number",
        "Days per month",
        "asq-day-basis-input",
        {"min_value": 1, "step": 1, "placeholder": "Default"},
    ),
    (
        "toggle",
        "Include transfers in ASQ",
        "asq-include-transfers",
        {"enabled": False},
    ),
)


def _control(kind: str, label: str, component_id: str, props: dict[str, Any]) -> html.Div:
    if kind == "toggle":
        return toggle_field(label, component_id, class_name="mb-2", **props)
    return number_field(label, component_id, class_name="mb-2", **props)


def _controls(definitions: tuple[tuple[str, str, str, dict[str, Any]], ...]) -> list[html.Div]:
    return [
        _control(kind, label, component_id, props)
        for kind, label, component_id, props in definitions
    ]


def _dashboard_panel(
    panel_id: str,
    children: list[Any],
    *,
    card_class_name: str = "dashboard-panel-card",
) -> html.Div:
    return html.Div(
        shell_card(children, class_name=card_class_name),
        id=panel_id,
        className="dashboard-panel",
    )


def _wrapped_action(
    label: str,
    component_id: str,
    variant: str,
    wrapper_id: str,
    *,
    class_name: str = "button-block mb-2",
) -> html.Div:
    return html.Div(
        action_button(label, component_id, variant, class_name=class_name),
        id=wrapper_id,
    )


def _command_rail_panel() -> html.Div:
    return _dashboard_panel(
        "actions-panel",
        [
            html.H3("Operations", className="panel-title"),
            html.Div(
                [
                    _wrapped_action(
                        "Place Guided Reorder",
                        "po-button",
                        "primary",
                        "guided-po-wrap",
                    ),
                    _wrapped_action(
                        "Custom Order",
                        "place-custom-order-button",
                        "secondary",
                        "custom-order-wrap",
                    ),
                    _wrapped_action(
                        "PO Overview",
                        "po-overview-button",
                        "secondary",
                        "po-overview-wrap",
                    ),
                    _wrapped_action(
                        "Add / Import Items",
                        "add-item-button",
                        "light",
                        "add-item-wrap",
                        class_name="button-block",
                    ),
                    review_cycle_override_control(),
                ]
            ),
        ],
    )


_DAY_BASIS_OVERRIDE_CONTROLS = (
    (
        "number",
        "Daily usage days/month",
        "daily-usage-day-basis-input",
        {"min_value": 1, "step": 1, "placeholder": "Default"},
    ),
    (
        "number",
        "Lead time demand days/month",
        "lead-time-day-basis-input",
        {"min_value": 1, "step": 1, "placeholder": "Default"},
    ),
    (
        "number",
        "Review cycle demand days/month",
        "review-cycle-day-basis-input",
        {"min_value": 1, "step": 1, "placeholder": "Default"},
    ),
)


def _day_basis_controls() -> html.Div:
    return html.Div(
        [
            number_field(
                "Days per month",
                "day-basis-input",
                value=30,
                min_value=1,
                step=1,
                class_name="mb-2",
            ),
            html.Div(
                "Leave an area blank to use the default days per month.",
                className="helper-copy mb-2",
            ),
            *_controls(_DAY_BASIS_OVERRIDE_CONTROLS),
        ],
        id="day-basis-shell",
    )


def _auto_po_controls() -> html.Div:
    return html.Div(
        [
            html.Div(
                (
                    "Unlocked reward: auto purchase orders are a sandbox cheat and "
                    "stay off by default."
                ),
                id="advanced-sandbox-copy",
                className="helper-copy mb-2",
            ),
            toggle_field(
                "Auto purchase orders",
                "auto-po-enabled",
                enabled=False,
                class_name="mb-3",
            ),
        ],
        id="auto-po-shell",
    )


def _asq_controls() -> html.Details:
    return html.Details(
        [
            html.Summary("ASQ Adjuster Settings"),
            *_controls(_ASQ_CONTROLS),
            action_button("Apply ASQ Now", "apply-asq-button", "info", class_name="button-block"),
        ],
        id="asq-controls-shell",
        className="policy-settings",
        open=False,
    )


def _policy_panel() -> html.Div:
    return _dashboard_panel(
        "policy-panel",
        [
            html.Details(
                [
                    html.Summary("Global Parameters"),
                    *_controls(_POLICY_CONTROLS),
                    _day_basis_controls(),
                    _auto_po_controls(),
                    html.Div(id="update-params-conf", className="mt-3"),
                    action_button(
                        "Apply Changes",
                        "update-params-button",
                        "primary",
                        class_name="button-block mt-2",
                    ),
                ],
                open=False,
                className="policy-settings",
            ),
            _asq_controls(),
        ],
    )


def _session_panel() -> html.Div:
    return _dashboard_panel(
        "session-panel",
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                "Day: 1",
                                id="day-display",
                                className="status-value",
                            ),
                            html.Div(
                                id="lesson-compact-summary", className="lesson-compact-summary"
                            ),
                            html.Div(
                                "Status: Paused",
                                id="sim-status",
                                className="status-copy",
                            ),
                        ],
                        className="session-primary-block",
                    ),
                    html.Div(
                        [
                            html.Div(
                                "Simulation speed",
                                className="panel-title",
                            ),
                            html.Div(
                                sim_speed_readout(SIM_SPEED_DEFAULT),
                                id="sim-speed-readout",
                                className="speed-readout",
                            ),
                            dcc.Slider(
                                id="sim-speed-slider",
                                min=SIM_SPEED_MIN,
                                max=SIM_SPEED_MAX,
                                step=SIM_SPEED_STEP,
                                value=SIM_SPEED_DEFAULT,
                                marks=None,
                                updatemode="drag",
                                allow_direct_input=False,
                                className="sim-speed-slider",
                            ),
                        ],
                        className="session-speed-block",
                    ),
                ],
                className="session-metrics-grid",
            ),
            html.Div(id="asq-apply-feedback", className="mt-3"),
        ],
        card_class_name="dashboard-panel-card session-card mt-3",
    )


def _graph_panel() -> html.Div:
    return _dashboard_panel(
        "graph-panel",
        [
            html.Div("Signal map", className="panel-label"),
            html.H3(
                "Inventory Signal Map",
                className="panel-title",
                id="graph-panel-title",
            ),
            dcc.Graph(
                id="inventory-graph",
                figure={},
                className="inventory-graph",
                config=_GRAPH_CONFIG,
                responsive=True,
            ),
        ],
    )


def _metric_col(
    *,
    panel_id: str,
    title: str,
    card_id: str,
    title_id: str | None = None,
) -> dbc.Col:
    return dbc.Col(
        shell_card(
            [
                html.Div(
                    title,
                    className="panel-title-small",
                    **optional_id(title_id),
                ),
                html.Div(id=card_id),
            ],
            class_name="dashboard-panel-card h-100",
        ),
        id=panel_id,
        className="dashboard-panel",
        md=4,
    )


def _detail_col(
    *,
    panel_id: str,
    label: str,
    title: str,
    body_id: str,
    lg: int,
    title_id: str | None = None,
) -> dbc.Col:
    return dbc.Col(
        shell_card(
            [
                html.H3(title, className="panel-title", **optional_id(title_id)),
                html.Div(id=body_id),
            ],
            class_name="dashboard-panel-card h-100",
        ),
        id=panel_id,
        className="dashboard-panel",
        lg=lg,
    )


def dashboard_shell() -> html.Div:
    return html.Div(
        [
            hero_card(
                kicker="Inventory Management Training",
                kicker_id="experience-kicker",
                title="Lesson workspace",
                title_id="experience-title",
                copy=(
                    "Adjust the live controls, read the signals, and close the objective window."
                ),
                copy_id="experience-copy",
                left_lg=6,
                actions_lg=6,
                actions=[
                    action_button(
                        "Start Lesson",
                        "start-button",
                        "success",
                        class_name="button-pill",
                    ),
                    action_button(
                        "Restart Lesson",
                        "reset-button",
                        "secondary",
                        class_name="button-pill",
                    ),
                    html.Div(
                        action_button(
                            "Return to Academy",
                            "return-to-menu-button",
                            "secondary",
                            class_name="button-pill",
                        ),
                        id="lesson-return-wrap",
                    ),
                    html.Div(
                        action_button(
                            "Return to Academy",
                            "simulator-return-button",
                            "secondary",
                            class_name="button-pill",
                        ),
                        id="simulator-shell",
                        style={"display": "none"},
                    ),
                    html.Div(
                        [
                            action_button(
                                "Dark mode",
                                "theme-toggle",
                                "ghost",
                                class_name="theme-toggle-button button-sm",
                            ),
                            action_button(
                                "Reference",
                                "experience-reference-button",
                                "ghost",
                                class_name="button-pill",
                            ),
                        ],
                        className="workspace-tools",
                    ),
                ],
                class_name="hero-banner-card experience-banner-card",
            ),
            html.Div(id="kpi-strip", className="dashboard-kpi-strip"),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            _command_rail_panel(),
                            _policy_panel(),
                            _session_panel(),
                        ],
                        xl=3,
                        className="control-rail-column dashboard-rail-column",
                    ),
                    dbc.Col(
                        [
                            _graph_panel(),
                            dbc.Row(
                                [
                                    _metric_col(
                                        panel_id="service-panel",
                                        title="Service",
                                        title_id="service-panel-title",
                                        card_id="service-card",
                                    ),
                                    _metric_col(
                                        panel_id="costs-panel",
                                        title="Costs",
                                        card_id="costs-card",
                                    ),
                                    _metric_col(
                                        panel_id="sales-panel",
                                        title="Sales",
                                        card_id="sales-card",
                                    ),
                                ],
                                className="g-3 dashboard-insights-row",
                            ),
                            dbc.Row(
                                [
                                    _detail_col(
                                        panel_id="inventory-panel",
                                        label="Inventory",
                                        title="Inventory planner",
                                        title_id="inventory-panel-title",
                                        body_id="inventory-table-shell",
                                        lg=7,
                                    ),
                                    _detail_col(
                                        panel_id="exceptions-panel",
                                        label="Exceptions",
                                        title="Exception Center",
                                        body_id="exception-center-shell",
                                        lg=5,
                                    ),
                                ],
                                className="g-3 dashboard-detail-row",
                            ),
                        ],
                        xl=9,
                        className="dashboard-main-column",
                    ),
                ],
                className="g-3 dashboard-main-layout",
            ),
            html.Button(
                "Next lesson",
                id="next-lesson-button",
                hidden=True,
                className="imsim-button button-primary button-pill next-lesson",
            ),
        ],
        id="dashboard-shell",
        className="dashboard-shell",
        style={"display": "none"},
    )
