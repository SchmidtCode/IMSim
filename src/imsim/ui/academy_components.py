from __future__ import annotations

from dataclasses import asdict

import dash_bootstrap_components as dbc
from dash import html

from ..models import GlobalSettings, InventoryItem, SimulationState
from ..services.planning import format_money, item_on_order, update_gs_related_values
from ..services.training import (
    academy_level_status,
    academy_levels,
    active_level,
    evaluate_active_lesson,
    fill_rate,
    lesson_days_remaining,
    next_playable_lesson,
)
from .panels import _lesson_snapshot_disclosure, _lesson_snapshot_table

# Grouped the way a planner reads a stock card: position, demand, levels, quantities.
_GLOSSARY_GROUPS = (
    (
        "Stock position",
        (
            (
                "PNA",
                "Projected net available: the position replenishment decisions use. "
                "On hand \u2212 reserved \u2212 committed \u2212 backordered + on order "
                "+ received.",
            ),
            (
                "On hand",
                "Physical stock in the warehouse, before future receipts or unfilled demand.",
            ),
            ("ATS", "Available to sell: on-hand stock that can ship today."),
            ("On order", "Quantity ordered from the supplier but not yet received."),
            ("Backorder", "Demand that could not be filled from available stock."),
        ),
    ),
    (
        "Demand and timing",
        (
            ("Usage rate", "Monthly demand the simulator draws from."),
            ("Daily usage", "Usage rate \u00f7 day basis."),
            ("Hits", "How many order lines ask for the item each month."),
            ("Lead time", "Days between placing an order and receiving it."),
        ),
    ),
    (
        "Reorder levels",
        (
            ("OP", "Order point: the PNA level where replenishment should begin."),
            (
                "Safety stock",
                "Extra stock that covers normal swings in demand or lead time.",
            ),
            (
                "LP",
                "Line point: a higher threshold that decides which other items on the "
                "same product line ride along on a line review.",
            ),
            ("Critical point", "An urgent threshold below normal protection."),
            ("Surplus threshold", "LP + OQ. Stock above it counts as short-term overstock."),
        ),
    ),
    (
        "Order quantities",
        (
            ("OQ", "Order quantity: the practical amount to buy when an item reorders."),
            (
                "EOQ",
                "Economic order quantity: balances the cost of ordering against the cost "
                "of carrying stock.",
            ),
            (
                "SOQ",
                "Suggested order quantity: what the simulator recommends after PNA, OP, "
                "LP, OQ and standard pack rounding.",
            ),
            ("Standard pack", "The supplier's pack size; suggested buys round up to it."),
            (
                "ASQ",
                "Average sales quantity: units per hit. When one typical order is larger "
                "than the OP, the ASQ adjuster raises the OP to cover it.",
            ),
        ),
    ),
    (
        "Service",
        (("Fill rate", "Share of stock lines filled completely, with no stockout."),),
    ),
)


def display_formula(formula: str) -> str:
    """Typeset a plain-text formula with real operators for display."""
    return formula.replace(" x ", " \u00d7 ").replace(" - ", " \u2212 ").replace(" / ", " \u00f7 ")


def days_remaining_text(days: int) -> str:
    return f"{days} day remaining" if days == 1 else f"{days} days remaining"


def _compact_lesson_pill_text(row: str) -> str:
    replacements = (
        ("Current fill rate: ", "Fill rate: "),
        ("Current after-overhead GM: ", "After-OH GM: "),
        ("After-overhead GM: ", "After-OH GM: "),
        ("Items closing at or above OP: ", "At or above OP: "),
        ("Close with PNA at or above OP: ", "PNA at or above OP: "),
        ("Reorder triggered after PNA fell below OP: ", "Below-OP reorder: "),
        ("Guided reorders used: ", "Guided reorders: "),
        ("Manual custom orders used: ", "Custom orders: "),
        ("Parameter updates used: ", "Policy updates: "),
        ("On-order inventory: ", "On order: "),
        ("Avg inventory value: ", "Avg inv value: "),
        ("Items at or below critical point: ", "At or below CP: "),
        ("Items above surplus threshold: ", "Above surplus: "),
        ("Backorder at close: ", "Close backorder: "),
    )
    for old, new in replacements:
        if row.startswith(old):
            return row.replace(old, new, 1)
    return row


def _lesson_uses_day_basis(level) -> bool:
    day_basis_phrase = "day basis"
    return day_basis_phrase in level.formula.casefold() or any(
        day_basis_phrase in step.casefold() for step in level.tutorial_steps
    )


def _lesson_day_basis_helper(state: SimulationState) -> html.Div:
    return html.Div(
        f"Simulator simplified month: {state.global_settings.day_basis} days",
        className="helper-copy mb-2",
    )


def _lesson_secondary_note(
    title: str,
    hint: str,
    copy: str,
) -> html.Details:
    return _lesson_snapshot_disclosure(
        html.Div(copy, className="helper-copy mb-0"),
        label=title,
        hint=hint,
    )


def _lesson_secondary_notes(level) -> list[html.Details]:
    notes: list[html.Details] = []
    if level.advanced_note:
        notes.append(
            _lesson_secondary_note(
                "Advanced note",
                "Optional deeper context",
                level.advanced_note,
            )
        )
    if level.csd_mapping_note:
        notes.append(
            _lesson_secondary_note(
                "CSD mapping",
                "Optional system mapping",
                level.csd_mapping_note,
            )
        )
    return notes


def _projected_line_summary(
    state: SimulationState,
    *,
    review_cycle: int,
) -> tuple[float, int, float, float]:
    settings = GlobalSettings.from_dict(asdict(state.global_settings))
    settings.r_cycle = int(review_cycle)
    settings.review_cycle_override_days = None
    total_soq = 0.0
    line_count = 0
    total_lp = 0.0
    total_cost = 0.0
    for source in state.items:
        item = InventoryItem.from_dict(source.to_dict())
        update_gs_related_values(item, settings)
        total_soq += item.soq
        total_lp += item.lp
        total_cost += item.soq * item.item_cost
        if item.soq > 0:
            line_count += 1
    return total_soq, line_count, total_lp, total_cost


def _emergency_replenishment_panel(state: SimulationState, level) -> html.Div:
    normal_cycle = int(level.win_conditions.get("emergency_normal_review_cycle", 7))
    emergency_cycle = int(level.win_conditions.get("emergency_review_cycle_min", 14))
    normal_qty, normal_lines, normal_lp, normal_cost = _projected_line_summary(
        state, review_cycle=normal_cycle
    )
    emergency_qty, emergency_lines, emergency_lp, emergency_cost = _projected_line_summary(
        state, review_cycle=emergency_cycle
    )
    return html.Div(
        [
            html.Div(
                (
                    "A bridge buy is a temporary timing decision. Raising review cycle "
                    "days makes the recommendation look farther ahead, which can bring "
                    "near-line-point items into the same PO. Use it to cover the gap, "
                    "then return to the regular cadence."
                ),
                className="helper-copy mb-2",
            ),
            _lesson_snapshot_table(
                "Before and after RRAR",
                ("Control", "Normal buy", "Emergency buy"),
                (
                    ("Review cycle", f"{normal_cycle} days", f"{emergency_cycle} days"),
                    ("Included lines", str(normal_lines), str(emergency_lines)),
                    ("Line point total", f"{normal_lp:.1f}", f"{emergency_lp:.1f}"),
                    ("Suggested qty", f"{normal_qty:.1f}", f"{emergency_qty:.1f}"),
                    ("Extended cost", format_money(normal_cost), format_money(emergency_cost)),
                    ("Tradeoff", "Standard line coverage", "Higher bridge coverage"),
                ),
            ),
            _lesson_snapshot_table(
                "Demand Center header",
                ("Buyer", "Vendor", "Warehouse", "PLine", "Target", "Merge"),
                (
                    (
                        "RSC",
                        "100 - Apex Electrical",
                        "MAIN",
                        "ELEC",
                        "$7,500",
                        "Review after accept",
                    ),
                ),
            ),
        ],
        className="lesson-snapshot-stack",
    )


def _reference_group(title: str, entries) -> html.Section:
    return html.Section(
        [
            html.H3(title, className="reference-group-title"),
            html.Dl(
                [
                    html.Div([html.Dt(term), html.Dd(definition)], className="reference-entry")
                    for term, definition in entries
                ],
                className="reference-entry-list",
            ),
        ],
        className="reference-group",
    )


def reference_modal_children() -> list:
    glossary = html.Div(
        [_reference_group(title, entries) for title, entries in _GLOSSARY_GROUPS],
        className="reference-panel",
    )
    csd_mapping = html.Div(
        [
            html.Div(
                (
                    "IMSim is an independent inventory management training project. It is "
                    "not a CSD screen, an Infor tool, or official ERP training."
                ),
                className="helper-copy mb-3",
            ),
            html.Ul(
                [
                    html.Li(
                        "CSD users may recognize concepts from Product Warehouse Product "
                        "Setup ordering controls, Demand Center/RRAR workflows, Product "
                        "Inquiry - Replenishment, and surplus reporting."
                    ),
                    html.Li(
                        "Exact behavior depends on company setup, product line setup, "
                        "order method, warehouse and product controls, security, and "
                        "customizations."
                    ),
                    html.Li(
                        "The simulator keeps its SOQ and exception logic intentionally "
                        "simple so the lessons stay teachable and comparable."
                    ),
                ],
                className="lesson-copy-list",
            ),
        ],
        className="reference-panel",
    )
    return [
        dbc.Tabs(
            [
                dbc.Tab(glossary, label="Glossary", tab_id="glossary"),
                dbc.Tab(csd_mapping, label="CSD mapping", tab_id="csd-mapping"),
            ],
            id="reference-tabs",
            active_tab="glossary",
            class_name="reference-tabs",
        )
    ]


def academy_progress_children(state: SimulationState) -> list:
    levels = academy_levels()
    total_levels = len(levels)
    completed = len(state.training.completed_levels)
    current = next_playable_lesson(state.training)
    steps = []
    for level in levels:
        status = academy_level_status(state.training, level)
        if status == "completed":
            step_class = "academy-track-step is-completed"
        elif current is not None and level.index == current.index:
            step_class = "academy-track-step is-next"
        else:
            step_class = "academy-track-step"
        steps.append(html.Span(className=step_class))
    up_next_label = "Up next" if current else "Certificate complete"
    return [
        html.Div(
            [
                html.Div(
                    [f"{completed}/{total_levels}", html.Small("lessons complete")],
                    className="academy-progress-count",
                ),
                html.Div(
                    [
                        html.Span(up_next_label, className="panel-label"),
                        html.Button(
                            f"Lesson {current.index}: {current.title}",
                            id="academy-up-next",
                            n_clicks=0,
                            className="academy-next-action",
                        )
                        if current
                        else html.Span(f"All {total_levels} lessons passed"),
                    ],
                    className="academy-next",
                ),
            ],
            className="academy-progress-head",
        ),
        html.Div(
            steps,
            className="academy-track",
            style={"--steps": str(total_levels)},
            role="img",
            **{"aria-label": f"{completed} of {total_levels} lessons complete"},
        ),
    ]


def academy_result_children(state: SimulationState):
    if not state.training.last_result_title and not state.training.last_result_message:
        return html.Div()
    tone = "success" if state.training.lesson_status == "passed" else "warning"
    return dbc.Alert(
        [
            html.Strong(state.training.last_result_title or "Academy update"),
            html.Div(state.training.last_result_message),
        ],
        color=tone,
        class_name="academy-result-alert",
    )


def lesson_tutorial_children(state: SimulationState) -> list:
    level = active_level(state)
    if level is None:
        return [dbc.Alert("Select a lesson from the academy menu.", color="secondary")]
    framing = []
    day_basis_helper = [_lesson_day_basis_helper(state)] if _lesson_uses_day_basis(level) else []
    secondary_notes = _lesson_secondary_notes(level)
    if level.teaching_goal:
        framing.append(html.Div(level.teaching_goal, className="helper-copy mb-2"))
    if level.index == 2 and state.items:
        item = state.items[0]
        on_order = item_on_order(item)
        reserved = 0.0
        committed = 0.0
        received = 0.0
        return [
            *framing,
            html.Div(display_formula(level.formula), className="lesson-formula-chip"),
            html.Div(
                (
                    "This lesson keeps Reserved, Committed, and Received at 0 so the "
                    "purchasing view stays simple."
                ),
                className="helper-copy mb-2",
            ),
            html.Div(
                display_formula(
                    "Current PNA = "
                    f"{item.on_hand:.1f} - {reserved:.1f} - {committed:.1f} - "
                    f"{item.backorder:.1f} + {on_order:.1f} + {received:.1f} = {item.pna:.1f}"
                ),
                className="lesson-formula-chip",
            ),
            html.Ul([html.Li(step) for step in level.tutorial_steps], className="lesson-copy-list"),
            *secondary_notes,
        ]
    if level.index == 18 and state.items:
        return [
            *framing,
            html.Div(display_formula(level.formula), className="lesson-formula-chip"),
            _emergency_replenishment_panel(state, level),
            html.Ul([html.Li(step) for step in level.tutorial_steps], className="lesson-copy-list"),
            *secondary_notes,
        ]
    return [
        *framing,
        html.Div(display_formula(level.formula), className="lesson-formula-chip"),
        *day_basis_helper,
        html.Ul([html.Li(step) for step in level.tutorial_steps], className="lesson-copy-list"),
        *secondary_notes,
    ]


def lesson_objective_children(state: SimulationState) -> list:
    level = active_level(state)
    if level is None:
        return [dbc.Alert("No active lesson.", color="secondary")]
    evaluation = evaluate_active_lesson(state)
    headline = days_remaining_text(lesson_days_remaining(state))
    if evaluation is not None and evaluation.completed:
        headline = "Lesson window closed"
    rows = list(evaluation.metric_rows if evaluation is not None else ())
    if "fill_rate_min" in level.win_conditions:
        fill = fill_rate(state)
        fill_value = "\u2014" if fill is None else f"{fill * 100:.1f}%"
        rows.insert(0, f"Current fill rate: {fill_value}")
    children: list = []
    if state.training.lesson_status in {"passed", "failed"} and (
        state.training.last_result_title or state.training.last_result_message
    ):
        children.append(
            dbc.Alert(
                [
                    html.Strong(state.training.last_result_title or "Lesson update"),
                    html.Div(state.training.last_result_message),
                ],
                color="success" if state.training.lesson_status == "passed" else "warning",
                class_name="academy-result-alert",
            )
        )
    children.extend(
        [
            html.Div(headline, className="lesson-objective-headline"),
            html.Div(
                [
                    html.Span(
                        row,
                        className="lesson-compact-pill lesson-compact-pill-strong",
                    )
                    for row in rows
                ],
                className="lesson-copy-list lesson-compact-inline",
            ),
        ]
    )
    return children


def lesson_locked_children(state: SimulationState) -> list:
    level = active_level(state)
    if level is None:
        return [dbc.Alert("No active lesson.", color="secondary")]
    return [
        html.Ul(
            [html.Li(row) for row in level.locked_features],
            className="lesson-copy-list lesson-locked-list",
        )
    ]


def lesson_compact_summary_children(state: SimulationState) -> list:
    level = active_level(state)
    if level is None:
        return []
    evaluation = evaluate_active_lesson(state)
    headline = (
        "Lesson window closed"
        if evaluation is not None and evaluation.completed
        else days_remaining_text(lesson_days_remaining(state))
    )
    objective_rows = [
        _compact_lesson_pill_text(row)
        for row in list(evaluation.metric_rows if evaluation is not None else ())
    ]
    return [
        html.Div("Objectives", className="panel-title"),
        html.Div(
            [
                html.Span(headline, className="lesson-compact-pill lesson-compact-pill-strong"),
                *[
                    html.Span(row, className="lesson-compact-pill lesson-compact-pill-strong")
                    for row in objective_rows
                ],
            ],
            className="lesson-compact-inline"
            + (" goals-met" if evaluation and evaluation.passed else ""),
        ),
    ]


def _level_state(level, state: SimulationState) -> tuple[str, bool]:
    status = academy_level_status(state.training, level)
    current = next_playable_lesson(state.training)
    is_next = status != "locked" and current is not None and current.index == level.index
    return status, is_next


def academy_level_card_children(level_index: int, state: SimulationState) -> list:
    level = academy_levels()[level_index - 1]
    status, is_next = _level_state(level, state)
    if status == "locked":
        button_label, variant = "Locked", "ghost"
    elif status == "completed":
        button_label, variant = "Replay", "secondary"
    else:
        button_label, variant = "Start lesson", "primary" if is_next else "secondary"
    if is_next:
        state_label, state_class = "Up next", "is-next"
    elif status == "completed":
        state_label, state_class = "Completed", "is-completed"
    elif status == "locked":
        state_label, state_class = "Locked", "is-locked"
    else:
        state_label, state_class = "Open", "is-open"
    return [
        html.Span(str(level.index), className="academy-lesson-num", **{"aria-hidden": "true"}),
        html.Div(
            [
                html.H2(level.title, className="academy-card-title"),
                html.P(level.summary, className="academy-card-copy"),
            ],
            className="academy-lesson-main",
        ),
        html.Div(display_formula(level.formula), className="academy-card-formula"),
        html.Span(state_label, className=f"academy-lesson-state {state_class}"),
        html.Button(
            button_label,
            id=f"academy-level-{level.index}-button",
            n_clicks=0,
            className=f"imsim-button button-{variant} button-sm",
            disabled=status == "locked",
            title=f"Lesson {level.index}: {level.title}",
        ),
    ]


def simulator_unlock_children(state: SimulationState) -> list:
    unlocked = state.training.simulator_unlocked
    return [
        html.Div(
            html.H2("Simulator", className="academy-card-title"),
            className="academy-card-header",
        ),
        html.P(
            "Run any item set with your own policy, lead times and imports."
            if unlocked
            else "Unlocks after all 19 lessons: free play with imports and policy controls.",
            className="academy-card-copy",
        ),
    ]
