from __future__ import annotations

from collections.abc import Callable

import dash_bootstrap_components as dbc
from dash import html

from ..formatting import format_money, format_percent
from ..models import InventoryItem, SimulationState
from ..services.planning import item_on_order
from ..services.training import (
    active_layout_variant,
    active_level,
    lesson_days_remaining,
    uses_simulator_layout,
    visible_columns,
)


def _lesson_snapshot_table(
    label: str, headers: tuple[str, ...], rows: tuple[tuple[str, ...], ...]
) -> html.Div:
    return html.Div(
        [
            html.Div(label, className="panel-title-small"),
            html.Table(
                [
                    html.Thead(html.Tr([html.Th(header) for header in headers])),
                    html.Tbody([html.Tr([html.Td(value) for value in row]) for row in rows]),
                ],
                className="lesson-service-table",
            ),
        ],
        className="lesson-snapshot-block",
    )


LESSON_SNAPSHOT_TITLE = "Lesson Snapshot"


def _stat_list(*groups: tuple[tuple[str, str], ...]) -> html.Dl:
    """Label/value rows that each stay on one line, so the card height never
    depends on how wide the numbers are. Sentence-style lines rewrap as values
    grow or shrink, which shifts the whole dashboard on every simulated day."""
    rows = []
    for group_index, group in enumerate(groups):
        for row_index, (label, value) in enumerate(group):
            class_name = "stat-row"
            if group_index and not row_index:
                class_name += " stat-row-group-start"
            rows.append(
                html.Div([html.Dt(label, title=label), html.Dd(value)], className=class_name)
            )
    return html.Dl(rows, className="stat-list")


def _disclosure(
    body: html.Div,
    *,
    label: str,
    hint: str,
    label_class_name: str | None = None,
    open_by_default: bool = False,
    element_id: str | None = None,
) -> html.Details:
    props: dict[str, object] = {"className": "lesson-snapshot-disclosure"}
    if element_id is not None:
        props["id"] = element_id
    if open_by_default:
        props["open"] = True
    label_props = {"className": label_class_name} if label_class_name else {}
    return html.Details(
        [
            html.Summary(
                [
                    html.Span(label, **label_props),
                    html.Span(hint, className="lesson-disclosure-hint"),
                ],
                className="lesson-disclosure-summary",
            ),
            html.Div(body, className="lesson-disclosure-body"),
        ],
        **props,
    )


def _lesson_snapshot_disclosure(
    body: html.Div,
    *,
    hint: str,
    open_by_default: bool = False,
) -> html.Details:
    """The collapsible Lesson Snapshot. Its summary doubles as the card title.

    Only this disclosure carries the ``lesson-snapshot-disclosure`` id, which
    ``assets/lesson_snapshot.js`` uses to remember whether it is open.
    """
    return _disclosure(
        body,
        label=LESSON_SNAPSHOT_TITLE,
        hint=hint,
        label_class_name="panel-title",
        open_by_default=open_by_default,
        element_id="lesson-snapshot-disclosure",
    )


def _lesson_item_snapshot_columns(level_index: int) -> tuple[str, ...]:
    return {
        1: ("item", "on_hand", "daily_usage", "backorder"),
        2: ("item", "on_hand", "on_order", "backorder", "pna"),
        3: ("item", "on_hand", "daily_usage", "backorder"),
        4: ("item", "monthly_usage", "hits_per_month", "on_hand"),
        5: ("item", "monthly_usage", "daily_usage", "on_hand"),
        6: ("item", "on_hand", "on_order", "lead_time", "pna"),
        7: ("item", "on_hand", "on_order", "backorder", "pna"),
        8: ("item", "on_hand", "monthly_usage", "op", "days_to_op"),
        9: ("item", "safety_allowance", "op", "on_hand"),
        10: ("item", "pna", "op", "safety_allowance", "soq"),
        11: ("item", "hits_per_month", "monthly_usage", "pna"),
        12: ("item", "pna", "op", "lp", "soq"),
        13: ("item", "pna", "op", "lp", "soq"),
        14: ("item", "item_cost", "pna", "soq"),
        15: ("item", "eoq", "oq", "pna", "op"),
        16: ("item", "pna", "oq", "standard_pack", "soq"),
        17: ("item", "pna", "cp", "surplus_line"),
        18: ("item", "pna", "op", "lp", "soq", "on_order"),
        19: ("item", "pna", "op", "lp", "soq"),
    }.get(level_index, ("item", "on_hand", "on_order", "backorder"))


_LESSON_ITEM_SNAPSHOT_LABELS = {
    "item": "Item",
    "on_hand": "On Hand",
    "daily_usage": "Daily Usage",
    "monthly_usage": "Usage",
    "lead_time": "Lead Time",
    "hits_per_month": "Hits",
    "item_cost": "Cost",
    "on_order": "On Order",
    "backorder": "Backorder",
    "pna": "PNA",
    "op": "OP",
    "lp": "LP",
    "eoq": "EOQ",
    "oq": "OQ",
    "soq": "SOQ",
    "standard_pack": "Pack",
    "safety_allowance": "Safety %",
    "cp": "CP",
    "surplus_line": "Surplus threshold",
    "days_to_op": "Days to OP",
}

_LESSON_ITEM_SNAPSHOT_FORMATTERS: dict[str, Callable[[int, InventoryItem], str]] = {
    "item": lambda index, _item: str(index),
    "on_hand": lambda _index, item: f"{item.on_hand:.1f}",
    "daily_usage": lambda _index, item: f"{item.daily_usage_rate.daily():.1f}",
    "monthly_usage": lambda _index, item: f"{item.monthly_usage:.1f}",
    "lead_time": lambda _index, item: f"{item.lead_time:.1f}",
    "hits_per_month": lambda _index, item: f"{item.hits_per_month:.1f}",
    "item_cost": lambda _index, item: format_money(item.item_cost),
    "on_order": lambda _index, item: f"{item_on_order(item):.1f}",
    "backorder": lambda _index, item: f"{item.backorder:.1f}",
    "pna": lambda _index, item: f"{item.pna:.1f}",
    "op": lambda _index, item: f"{item.op:.1f}",
    "lp": lambda _index, item: f"{item.lp:.1f}",
    "eoq": lambda _index, item: f"{item.eoq:.1f}",
    "oq": lambda _index, item: f"{item.oq:.1f}",
    "soq": lambda _index, item: f"{item.soq:.1f}",
    "standard_pack": lambda _index, item: f"{item.standard_pack:.1f}",
    "safety_allowance": lambda _index, item: f"{item.safety_allowance * 100.0:.1f}%",
    "cp": lambda _index, item: f"{item.cp:.1f}",
    "surplus_line": lambda _index, item: f"{item.surplus_line:.1f}",
    "days_to_op": lambda _index, item: f"{item.ats_days_from_op:.1f}",
}


def _lesson_item_snapshot_value(column: str, index: int, item: InventoryItem) -> str:
    try:
        return _LESSON_ITEM_SNAPSHOT_FORMATTERS[column](index, item)
    except KeyError as exc:
        raise ValueError(f"Unsupported lesson snapshot column: {column}") from exc


def _lesson_item_snapshot_block(level_index: int, items: list[InventoryItem]) -> html.Div:
    columns = _lesson_item_snapshot_columns(level_index)
    return _lesson_snapshot_table(
        "Inventory",
        tuple(_LESSON_ITEM_SNAPSHOT_LABELS[column] for column in columns),
        tuple(
            tuple(_lesson_item_snapshot_value(column, index, item) for column in columns)
            for index, item in enumerate(items, start=1)
        ),
    )


def _lesson_position_snapshot_block(state: SimulationState) -> html.Div:
    variant = active_layout_variant(state)
    on_order = sum(item_on_order(item) for item in state.items)
    backorder = sum(item.backorder for item in state.items)
    if variant == "workspace_basic":
        at_or_below_op = sum(1 for item in state.items if item.on_hand <= item.op)
        rows = (
            (
                f"{sum(item.on_hand for item in state.items):.1f}",
                f"{on_order:.1f}",
                f"{backorder:.1f}",
                f"{at_or_below_op}/{len(state.items)}",
            ),
        )
        return _lesson_snapshot_table(
            "Position",
            ("Available", "On Order", "Backorder", "At/Below OP"),
            rows,
        )
    at_or_below_op = sum(1 for item in state.items if item.pna <= item.op)
    rows = (
        (
            f"{sum(item.pna for item in state.items):.1f}",
            f"{on_order:.1f}",
            f"{backorder:.1f}",
            f"{at_or_below_op}/{len(state.items)}",
        ),
    )
    return _lesson_snapshot_table(
        "Position",
        ("PNA", "On Order", "Backorder", "At/Below OP"),
        rows,
    )


def _compact_number(text: str) -> str:
    if text.endswith(".0%"):
        return text[:-3] + "%"
    if text.endswith(".0"):
        return text[:-2]
    return text


def _lesson_numbers_block(state: SimulationState) -> html.Div:
    """The lesson's inventory columns as a plain table, shown in the phone landscape layout."""
    columns = visible_columns(state)
    return html.Div(
        html.Table(
            [
                html.Thead(
                    html.Tr([html.Th(_LESSON_ITEM_SNAPSHOT_LABELS[column]) for column in columns])
                ),
                html.Tbody(
                    [
                        html.Tr(
                            [
                                html.Td(
                                    _compact_number(
                                        _lesson_item_snapshot_value(column, index, item)
                                    )
                                )
                                for column in columns
                            ]
                        )
                        for index, item in enumerate(state.items, start=1)
                    ]
                ),
            ],
            className="lesson-numbers-table",
        ),
        className="lesson-landscape-numbers",
    )


def service_card_children(state: SimulationState, snapshot_open: bool = False) -> list:
    children = _service_card_sections(state, snapshot_open)
    if active_level(state) is not None and state.items:
        return [*children, _lesson_numbers_block(state)]
    return children


def _service_card_sections(state: SimulationState, snapshot_open: bool) -> list:
    level = active_level(state)
    today = state.service_today
    totals = state.service_totals
    ats = sum(item.on_hand for item in state.items)
    on_order = sum(item_on_order(item) for item in state.items)
    backorder = sum(item.backorder for item in state.items)
    fill_today = (
        None if today.orders == 0 else 100.0 * (today.orders - today.orders_stockout) / today.orders
    )
    fill_total = (
        None
        if totals.orders == 0
        else 100.0 * (totals.orders - totals.orders_stockout) / totals.orders
    )
    if level is not None and level.index == 1 and state.items:
        item = state.items[0]
        status = "Depleted" if item.on_hand <= 0 else "Available"
        return [
            html.H3(LESSON_SNAPSHOT_TITLE, className="panel-title"),
            html.Div(
                [
                    _lesson_snapshot_table(
                        "Service",
                        ("On Hand", "Daily Usage", "Backorder", "Status"),
                        (
                            (
                                f"{item.on_hand:.1f} units",
                                f"{item.daily_usage_rate.daily():.1f} units/day",
                                f"{item.backorder:.1f} units",
                                status,
                            ),
                        ),
                    ),
                    _lesson_snapshot_table(
                        "Inventory",
                        ("Item", "On Hand", "Daily Usage", "Backorder"),
                        (
                            (
                                "1",
                                f"{item.on_hand:.0f}",
                                f"{item.daily_usage_rate.daily():.0f}",
                                f"{item.backorder:.0f}",
                            ),
                        ),
                    ),
                ],
                className="lesson-snapshot-stack",
            ),
        ]
    if level is not None and level.index == 2 and state.items:
        item = state.items[0]
        pna_at_or_above_op = sum(1 for candidate in state.items if candidate.pna >= candidate.op)
        reorder_target = int(level.win_conditions.get("guided_order_below_op_min", 1))
        snapshot_body = html.Div(
            [
                _lesson_snapshot_table(
                    "PNA Position",
                    ("On Hand", "On Order", "Backorder", "PNA", "OP"),
                    (
                        (
                            f"{item.on_hand:.1f}",
                            f"{item_on_order(item):.1f}",
                            f"{item.backorder:.1f}",
                            f"{item.pna:.1f}",
                            f"{item.op:.1f}",
                        ),
                    ),
                ),
                _lesson_snapshot_table(
                    "Goal Check",
                    ("Close PNA >= OP", "Below-OP Reorders", "Days Left"),
                    (
                        (
                            f"{pna_at_or_above_op}/{len(state.items)}",
                            f"{state.training.guided_orders_below_op}/{reorder_target}",
                            str(lesson_days_remaining(state)),
                        ),
                    ),
                ),
            ],
            className="lesson-snapshot-grid",
        )
        return [
            _lesson_snapshot_disclosure(
                snapshot_body,
                hint="PNA and goal status",
                open_by_default=snapshot_open,
            )
        ]
    if level is not None and level.index == 3 and state.items:
        snapshot_body = html.Div(
            [
                html.Div(
                    [
                        _lesson_snapshot_table(
                            "Service",
                            ("Orders", "Stockouts", "Today Fill", "Total Fill", "Zero Available"),
                            (
                                (
                                    str(today.orders),
                                    str(today.orders_stockout),
                                    format_percent(fill_today),
                                    format_percent(fill_total),
                                    str(today.zero_on_hand_hits),
                                ),
                            ),
                        ),
                        _lesson_position_snapshot_block(state),
                    ],
                    className="lesson-snapshot-grid",
                ),
                _lesson_item_snapshot_block(level.index, state.items),
            ],
            className="lesson-snapshot-stack",
        )
        return [
            _lesson_snapshot_disclosure(
                snapshot_body,
                hint="Service and order-point status",
                open_by_default=snapshot_open,
            )
        ]
    if level is not None and state.items:
        top_blocks = [
            _lesson_snapshot_table(
                "Service",
                ("Orders", "Stockouts", "Today Fill", "Total Fill", "Zero Available"),
                (
                    (
                        str(today.orders),
                        str(today.orders_stockout),
                        format_percent(fill_today),
                        format_percent(fill_total),
                        str(today.zero_on_hand_hits),
                    ),
                ),
            ),
            _lesson_position_snapshot_block(state),
        ]
        return [
            _lesson_snapshot_disclosure(
                html.Div(
                    [
                        html.Div(top_blocks, className="lesson-snapshot-grid"),
                        _lesson_item_snapshot_block(level.index, state.items),
                    ],
                    className="lesson-snapshot-stack",
                ),
                hint="Service, position, and item status",
                open_by_default=snapshot_open,
            )
        ]

    return [
        _stat_list(
            (
                ("Orders today", str(today.orders)),
                ("Stockouts today", str(today.orders_stockout)),
                ("Zero-available hits today", str(today.zero_on_hand_hits)),
            ),
            (
                ("Fill rate, cumulative", format_percent(fill_total)),
                ("Fill rate, today", format_percent(fill_today)),
            ),
            (
                ("Available", f"{int(ats):,}"),
                ("On order", f"{int(on_order):,}"),
                ("Backorder", f"{int(backorder):,}"),
            ),
        )
    ]


def costs_card_children(state: SimulationState) -> list:
    costs = state.costs
    total = costs.ordering + costs.holding + costs.stockout + costs.expedite
    return [
        _stat_list(
            (("Inventory overhead", format_money(total)),),
            (
                ("Ordering", format_money(costs.ordering)),
                ("Holding", format_money(costs.holding)),
                ("Stockout", format_money(costs.stockout)),
                ("Expedite", format_money(costs.expedite)),
            ),
            (("Receipts booked", format_money(costs.purchases)),),
        )
    ]


def sales_card_children(state: SimulationState) -> list:
    sales = state.sales
    costs = state.costs
    gross = sales.revenue - sales.cogs
    gross_pct = None if sales.revenue <= 0 else 100.0 * gross / sales.revenue
    after_overhead = gross - costs.total
    after_pct = None if sales.revenue <= 0 else 100.0 * after_overhead / sales.revenue

    return [
        _stat_list(
            (("Sales", format_money(sales.revenue)),),
            (
                ("COGS", format_money(sales.cogs)),
                ("Gross margin", format_money(gross)),
                ("Gross margin %", format_percent(gross_pct)),
            ),
            (
                ("After overhead", format_money(after_overhead)),
                ("After overhead %", format_percent(after_pct)),
            ),
        )
    ]


def _kpi_card(title: str, value: str, tone: str, subtitle: str) -> dbc.Card:
    return dbc.Card(
        dbc.CardBody(
            [
                html.Div(title, className="metric-label"),
                html.Div(value, className="metric-value"),
                html.Div(subtitle, className="metric-subtitle"),
            ]
        ),
        className=f"metric-card metric-{tone}",
    )


def _last_30_day_counts(state: SimulationState) -> tuple[int, int] | None:
    totals = state.service_totals
    # The clock starts on day 1, before the first demand is processed.
    if state.day <= 31:
        return totals.orders, totals.orders_stockout
    cutoff = state.day - 30
    for point in reversed(state.history):
        if point.day > cutoff:
            continue
        if (
            point.day == cutoff
            and point.cumulative_orders is not None
            and point.cumulative_stockouts is not None
        ):
            return (
                totals.orders - point.cumulative_orders,
                totals.orders_stockout - point.cumulative_stockouts,
            )
        break
    return None  # Older saves have inventory history without daily order totals.


_DEFAULT_FILL_RATE_TARGET = 0.95


def _fill_rate_target(state: SimulationState) -> float:
    level = active_level(state)
    if level is None:
        return _DEFAULT_FILL_RATE_TARGET
    return float(level.win_conditions.get("fill_rate_min", _DEFAULT_FILL_RATE_TARGET))


def _service_gauge(rate: float | None, period: str, empty_label: str, target: float):
    target_label = f"Target: {target:.0%}"
    return html.Div(
        [
            html.Div(
                html.Strong("—" if rate is None else f"{rate:.1%}"),
                className="fill-gauge",
                style={
                    "--fill-angle": f"{180 * (rate or 0)}deg",
                    "--target-angle": f"{180 * target}deg",
                },
            ),
            html.Small(
                target_label if rate is not None else f"{empty_label} · {target_label}",
                className="helper-copy",
            ),
        ],
        className=f"fill-period fill-{period}",
    )


def build_kpi_strip(state: SimulationState) -> list:
    revenue = state.sales.revenue
    gross = revenue - state.sales.cogs
    avg_inventory = state.analytics.inv_value_daysum / max(1, state.day)
    fill_rate = (
        None
        if state.service_totals.orders == 0
        else (state.service_totals.orders - state.service_totals.orders_stockout)
        / state.service_totals.orders
    )
    turns = None if avg_inventory <= 0 else state.sales.cogs / avg_inventory
    gmroi = None if avg_inventory <= 0 else gross / avg_inventory
    after_overhead = gross - state.costs.total
    after_pct = None if revenue <= 0 else after_overhead / revenue

    def format_fraction_percent(value: float | None) -> str:
        return "—" if value is None else f"{value * 100:.1f}%"

    def format_ratio(value: float | None) -> str:
        return "—" if value is None else f"{value:.2f}"

    kpis = (
        ("Day", f"{state.day}", "neutral", "Simulation clock"),
        (
            "Fill Rate",
            format_fraction_percent(fill_rate),
            "good" if (fill_rate or 0) >= 0.95 else "warn",
            "Cumulative service",
        ),
        (
            "After-Overhead GM",
            format_fraction_percent(after_pct),
            "good" if (after_pct or 0) >= 0.15 else "warn",
            format_money(after_overhead),
        ),
        ("Avg Inventory", format_money(avg_inventory), "neutral", "Daily midpoint cost"),
        ("Turns", format_ratio(turns), "neutral", "COGS / avg inventory"),
        ("GMROI", format_ratio(gmroi), "neutral", "Gross margin return"),
    )
    if uses_simulator_layout(state):
        target = _fill_rate_target(state)
        counts = _last_30_day_counts(state)
        rolling_rate = 1 - counts[1] / counts[0] if counts and counts[0] else None
        return [
            html.Div(
                [
                    html.Div(
                        [
                            html.Div("Fill rate", className="metric-label"),
                            dbc.RadioItems(
                                id="fill-rate-period",
                                options=[
                                    {"label": "Cumulative", "value": "all"},
                                    {"label": "Last 30 days", "value": "rolling"},
                                ],
                                value="all",
                                persistence=True,
                                persistence_type="session",
                                class_name="fill-toggle",
                            ),
                            _service_gauge(fill_rate, "all", "No orders yet", target),
                            _service_gauge(
                                rolling_rate,
                                "rolling",
                                "No orders in this period"
                                if counts is not None
                                else "Collecting 30-day history",
                                target,
                            ),
                        ],
                        className="metric-card fill-card",
                    ),
                    *[_kpi_card(*kpi) for kpi in kpis[2:]],
                ],
                className="simulator-metrics",
            )
        ]
    return [
        dbc.Row(
            [dbc.Col(_kpi_card(*kpi), md=6, xl=2) for kpi in kpis],
            className="g-3",
        )
    ]


def build_exception_center(state: SimulationState):
    if not state.exception_center:
        return dbc.Alert("No ASQ exceptions recorded.", color="secondary")
    cards = []
    for exception in list(reversed(state.exception_center[-6:])):
        cards.append(
            dbc.Card(
                dbc.CardBody(
                    [
                        html.Div(
                            [
                                html.Strong(exception.code),
                                html.Span(f" • Day {exception.day}", className="ms-2 text-muted"),
                            ]
                        ),
                        html.Div(exception.message, className="mt-2"),
                        html.Small(
                            (
                                f"Item {exception.item_index + 1} • "
                                f"OP {exception.op:.2f} • ASQ {exception.asq:.2f}"
                            ),
                            className="text-muted",
                        ),
                    ]
                ),
                className="exception-card",
            )
        )
    return html.Div(cards, className="exception-stack")


def github_footer_card(github_url: str) -> html.Div:
    return html.Div(
        dbc.Card(
            dbc.CardBody(
                [
                    html.Div("IMSim", className="footer-title"),
                    html.Small(
                        [
                            "Project source on ",
                            html.A(
                                "GitHub",
                                href=github_url,
                                target="_blank",
                                rel="noopener noreferrer",
                            ),
                        ]
                    ),
                    html.Small(
                        "Independent open-source inventory management training project.",
                        className="d-block mt-2",
                    ),
                    html.Small(
                        ("Not affiliated with, endorsed by, sponsored by, or supported by Infor."),
                        className="d-block",
                    ),
                    " ",
                    html.Button(
                        "Hide",
                        id="gh-footer-hide",
                        n_clicks=0,
                        className="imsim-button button-link footer-hide",
                    ),
                ]
            ),
            className="footer-card",
        ),
        id="gh-footer",
    )
