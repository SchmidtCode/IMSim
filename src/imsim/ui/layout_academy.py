from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import html

from ..models import SimulationState
from ..services.training import academy_levels
from .academy_components import (
    academy_level_card_children,
    reference_modal_children,
    simulator_unlock_children,
)
from .primitives import action_button, hero_row, shell_card


def _academy_lesson_row(level_index: int, initial_state: SimulationState) -> html.Li:
    # The row keeps a static class: callbacks replace its children, and CSS reads
    # the row's state from the state label inside it.
    return html.Li(
        html.Div(
            academy_level_card_children(level_index, initial_state),
            id=f"academy-level-{level_index}-card",
            className="academy-card academy-lesson-row",
        )
    )


def _simulator_col(initial_state: SimulationState) -> dbc.Col:
    return dbc.Col(
        html.Div(
            [
                html.Div(
                    simulator_unlock_children(initial_state),
                    id="academy-simulator-card",
                    className="academy-card-status-block",
                ),
                action_button(
                    "Open simulator" if initial_state.training.simulator_unlocked else "Locked",
                    "academy-simulator-button",
                    "secondary",
                    disabled=not initial_state.training.simulator_unlocked,
                    class_name="button-sm",
                ),
            ],
            className="academy-simulator-panel",
        ),
        lg=4,
        md=5,
    )


def _lesson_detail_col(label: str, component_id: str, *, lg: int) -> dbc.Col:
    return dbc.Col(
        shell_card(
            [
                html.Div(label, className="panel-label"),
                html.Div(id=component_id),
            ],
            class_name="lesson-detail-card h-100",
        ),
        lg=lg,
    )


def academy_menu_shell(initial_state: SimulationState) -> html.Div:
    return html.Div(
        [
            shell_card(
                [
                    hero_row(
                        kicker="Inventory management training",
                        title="IMSim Academy",
                        copy=(
                            "Learn replenishment one decision at a time: 19 guided lessons, "
                            "then a free-play simulator."
                        ),
                        actions=[
                            action_button(
                                "Unlock all lessons",
                                "academy-cheat-code-button",
                                "link",
                                class_name="button-sm",
                            ),
                            action_button(
                                "Reset progress",
                                "academy-reset-progress-button",
                                "quiet-danger",
                                class_name="button-sm",
                            ),
                            action_button(
                                "Dark mode",
                                "academy-theme-toggle",
                                "ghost",
                                class_name="theme-toggle-button button-sm",
                            ),
                            action_button(
                                "Reference",
                                "academy-reference-button",
                                "secondary",
                                class_name="button-sm",
                            ),
                        ],
                        left_lg=6,
                        actions_lg=6,
                    ),
                    html.Div(id="academy-result-banner"),
                    dbc.Row(
                        [
                            dbc.Col(
                                html.Div(
                                    id="academy-progress-summary", className="academy-progress"
                                ),
                                md=7,
                                lg=8,
                            ),
                            _simulator_col(initial_state),
                        ],
                        className="g-3 align-items-end academy-overview",
                    ),
                    html.Ol(
                        [
                            _academy_lesson_row(level.index, initial_state)
                            for level in academy_levels()
                        ],
                        className="academy-lesson-list",
                        **{"aria-label": "Lessons"},
                    ),
                ],
                class_name="academy-shell mb-4",
            )
        ],
        id="academy-menu-shell",
    )


def lesson_shell() -> html.Div:
    return html.Div(
        [
            dbc.Modal(
                [
                    dbc.ModalHeader(
                        [
                            html.Div(
                                [
                                    html.Div(
                                        "Lesson",
                                        id="lesson-intro-kicker",
                                        className="hero-kicker",
                                    ),
                                    html.H2(
                                        "Academy Lesson",
                                        id="lesson-title",
                                        className="lesson-intro-title",
                                    ),
                                    html.P(
                                        "Start a lesson from the academy menu.",
                                        id="lesson-copy",
                                        className="lesson-intro-copy",
                                    ),
                                ]
                            ),
                        ],
                        close_button=True,
                        class_name="lesson-intro-header",
                    ),
                    dbc.ModalBody(
                        [
                            dbc.Row(
                                [
                                    _lesson_detail_col(
                                        "Tutorial",
                                        "lesson-tutorial",
                                        lg=8,
                                    ),
                                    _lesson_detail_col(
                                        "Objectives",
                                        "lesson-objectives",
                                        lg=4,
                                    ),
                                ],
                                className="g-3 lesson-intro-grid",
                            ),
                            html.Div(
                                id="lesson-locked",
                                className="lesson-locked-cache",
                            ),
                        ],
                        class_name="lesson-intro-body",
                    ),
                    dbc.ModalFooter(
                        action_button(
                            "Go to lesson",
                            "lesson-intro-dismiss-button",
                            "primary",
                        ),
                        class_name="lesson-intro-footer",
                    ),
                ],
                id="lesson-intro-modal",
                labelledby="lesson-title",
                is_open=False,
                centered=True,
                scrollable=True,
                size="xl",
                class_name="lesson-intro-modal",
                dialog_class_name="lesson-intro-dialog",
                content_class_name="lesson-intro-content",
                backdrop_class_name="lesson-intro-backdrop",
            )
        ],
        id="lesson-shell",
        style={"display": "none"},
    )


def reference_modal() -> dbc.Modal:
    return dbc.Modal(
        dbc.ModalBody(
            [
                html.H2("Reference", id="reference-title", className="visually-hidden"),
                html.Button(
                    id="reference-modal-close",
                    className="btn-close reference-close",
                    **{"aria-label": "Close reference"},
                ),
                *reference_modal_children(),
            ]
        ),
        id="reference-modal",
        is_open=False,
        centered=True,
        scrollable=True,
        size="xl",
        labelledby="reference-title",
        content_class_name="imsim-modal-content",
    )
