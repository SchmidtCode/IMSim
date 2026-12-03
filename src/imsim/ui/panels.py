from __future__ import annotations

from collections.abc import Callable

import dash_bootstrap_components as dbc
from dash import html

from ..models import InventoryItem, SimulationState
from ..services.planning import format_money, item_on_order
from ..services.training import (
    active_layout_variant,
    active_level,
    lesson_days_remaining,
    uses_simulator_layout,
)


def _lesson_snapshot_table(
    label: str, headers: tuple[str, ...], rows: tuple[tuple[str, ...], ...]
) -> html.Div:
    return html.Div(
        [
            html.Div(label, className="panel-title"),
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


def _lesson_snapshot_disclosure(
    body: html.Div,
    *,
    label: str = "Show snapshot details",
    hint: str = "Status and goal details",
    open_by_default: bool = False,
) -> html.Details:
    props: dict[str, object] = {
        "id": "lesson-snapshot-disclosure",
        "className": "lesson-snapshot-disclosure",
    }
    if open_by_default:
        props["open"] = True
    return html.Details(
        [
            html.Summary(
                [
                    html.Span(label),
                    html.Span(hint, className="lesson-disclosure-hint"),
                ],
                className="lesson-disclosure-summary",
            ),
            html.Div(body, className="lesson-disclosure-body"),
        ],
        **props,
    )


def _format_pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}%"


def _format_units(value: float) -> str:
    return f"{value:,.0f}"


def _metric_list(rows: list[tuple[str, str]], *, total_label: str | None = None) -> html.Dl:
    """Label/value rows with right-aligned tabular figures."""
    return html.Dl(
        [
            html.Div(
                [html.Dt(label), html.Dd(value)],
                className="metric-row is-total" if label == total_label else "metric-row",
            )
            for label, value in rows
        ],
        className="metric-list",
    )


def _lesson_item_snapshot_columns(level_index: int) -> tuple[str, ...]:
    return {
        1: ("item", "on_hand", "daily_usage", "backorder"),
        2: ("item", "on_hand", "on_order", "backorder", "pna"),
        3: ("item", "on_hand", "daily_usage", "backorder"),
        4: ("item", "usage_rate", "hits_per_month", "on_hand"),
        5: ("item", "usage_rate", "daily_usage", "on_hand"),
        6: ("item", "on_hand", "on_order", "lead_time", "pna"),
        7: ("item", "on_hand", "on_order", "backorder", "pna"),
        8: ("item", "on_hand", "usage_rate", "op", "days_to_op"),
        9: ("item", "safety_allowance", "op", "on_hand"),
        10: ("item", "pna", "op", "safety_allowance", "soq"),
        11: ("item", "hits_per_month", "usage_rate", "pna"),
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
    "on_hand": "On hand",
    "daily_usage": "Daily usage",
    "usage_rate": "Usage",
    "lead_time": "Lead time",
    "hits_per_month": "Hits",
    "item_cost": "Cost",
    "on_order": "On order",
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
    "daily_usage": lambda _index, item: f"{item.daily_ur:.1f}",
    "usage_rate": lambda _index, item: f"{item.usage_rate:.1f}",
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
    "days_to_op": lambda _index, item: f"{item.ats_days_frm_op:.1f}",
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
            ("Available", "On order", "Backorder", "At or below OP"),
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
        ("PNA", "On order", "Backorder", "At or below OP"),
        rows,
    )


def service_card_children(state: SimulationState, snapshot_open: bool = False) -> list:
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
            html.Div(
                [
                    _lesson_snapshot_table(
                        "Service",
                        ("On hand", "Daily usage", "Backorder", "Status"),
                        (
                            (
                                f"{item.on_hand:.1f} units",
                                f"{item.daily_ur:.1f} units/day",
                                f"{item.backorder:.1f} units",
                                status,
                            ),
                        ),
                    ),
                    _lesson_snapshot_table(
                        "Inventory",
                        ("Item", "On hand", "Daily usage", "Backorder"),
                        (
                            (
                                "1",
                                f"{item.on_hand:.1f}",
                                f"{item.daily_ur:.1f}",
                                f"{item.backorder:.1f}",
                            ),
                        ),
                    ),
                ],
                className="lesson-snapshot-stack",
            )
        ]
    if level is not None and level.index == 2 and state.items:
        item = state.items[0]
        pna_at_or_above_op = sum(1 for candidate in state.items if candidate.pna >= candidate.op)
        reorder_target = int(level.win_conditions.get("guided_order_below_op_min", 1))
        snapshot_body = html.Div(
            [
                _lesson_snapshot_table(
                    "PNA position",
                    ("On hand", "On order", "Backorder", "PNA", "OP"),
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
                    "Goal check",
                    ("Close PNA ≥ OP", "Below-OP reorders", "Days left"),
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
                            ("Orders", "Stockouts", "Fill today", "Fill total", "Zero available"),
                            (
                                (
                                    str(today.orders),
                                    str(today.orders_stockout),
                                    _format_pct(fill_today),
                                    _format_pct(fill_total),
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
                ("Orders", "Stockouts", "Fill today", "Fill total", "Zero available"),
                (
                    (
                        str(today.orders),
                        str(today.orders_stockout),
                        _format_pct(fill_today),
                        _format_pct(fill_total),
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
        _metric_list(
            [
                ("Fill rate, cumulative", _format_pct(fill_total)),
                ("Fill rate, today", _format_pct(fill_today)),
                ("Orders today", f"{today.orders:,}"),
                ("Stockouts today", f"{today.orders_stockout:,}"),
                ("Zero-available hits today", f"{today.zero_on_hand_hits:,}"),
                ("Available units", _format_units(ats)),
                ("On order units", _format_units(on_order)),
                ("Backorder units", _format_units(backorder)),
            ],
            total_label="Fill rate, cumulative",
        )
    ]


def costs_card_children(state: SimulationState) -> list:
    costs = state.costs
    total = costs.ordering + costs.holding + costs.stockout + costs.expedite
    return [
        _metric_list(
            [
                ("Inventory overhead", format_money(total)),
                ("Ordering", format_money(costs.ordering)),
                ("Holding", format_money(costs.holding)),
                ("Stockout", format_money(costs.stockout)),
                ("Expedite", format_money(costs.expedite)),
                ("Receipts booked", format_money(costs.purchases)),
            ],
            total_label="Inventory overhead",
        )
    ]


def sales_card_children(state: SimulationState) -> list:
    sales = state.sales
    costs = state.costs
    gross = sales.revenue - sales.cogs
    gross_pct = None if sales.revenue <= 0 else 100.0 * gross / sales.revenue
    after_overhead = gross - costs.total
    after_pct = None if sales.revenue <= 0 else 100.0 * after_overhead / sales.revenue

    def fmt(value: float | None) -> str:
        return "—" if value is None else f"{value:.1f}%"

    return [
        _metric_list(
            [
                ("Sales", format_money(sales.revenue)),
                ("COGS", format_money(sales.cogs)),
                ("Gross margin", format_money(gross)),
                ("Gross margin %", fmt(gross_pct)),
                ("After overhead", format_money(after_overhead)),
                ("After overhead %", fmt(after_pct)),
            ],
            total_label="After overhead",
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
    """Fill rate as a bullet bar: the figure, a bar, and a tick at the target."""
    target_label = f"Target: {target:.0%}"
    below = rate is not None and rate < target
    return html.Div(
        [
            html.Div(
                [
                    html.Strong("—" if rate is None else f"{rate:.1%}"),
                    html.Div(
                        [
                            html.Span(className="fill-bar-value"),
                            html.Span(className="fill-bar-target", title=target_label),
                        ],
                        className="fill-bar below-target" if below else "fill-bar",
                        style={
                            "--fill-pct": f"{100 * (rate or 0):.2f}%",
                            "--target-pct": f"{100 * target:.2f}%",
                        },
                        role="img",
                        **{
                            "aria-label": (
                                f"Fill rate {rate:.1%} against a {target:.0%} target"
                                if rate is not None
                                else f"No fill rate yet, {target:.0%} target"
                            )
                        },
                    ),
                    html.Div([html.Span("0%"), html.Span("100%")], className="fill-scale"),
                ],
                className="fill-gauge",
            ),
            html.Small(
                target_label if rate is not None else f"{empty_label}. {target_label}",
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

    def fmt_pct(value: float | None) -> str:
        return "—" if value is None else f"{value * 100:.1f}%"

    def fmt_ratio(value: float | None) -> str:
        return "—" if value is None else f"{value:.2f}"

    kpis = (
        ("Day", f"{state.day}", "neutral", "Simulation clock"),
        (
            "Fill rate",
            fmt_pct(fill_rate),
            "good" if (fill_rate or 0) >= 0.95 else "warn",
            "Cumulative, target 95%",
        ),
        (
            "After-overhead GM",
            fmt_pct(after_pct),
            "good" if (after_pct or 0) >= 0.15 else "warn",
            f"{format_money(after_overhead)} after overhead",
        ),
        ("Avg inventory", format_money(avg_inventory), "neutral", "Daily midpoint cost"),
        ("Turns", fmt_ratio(turns), "neutral", "COGS \u00f7 avg inventory"),
        ("GMROI", fmt_ratio(gmroi), "neutral", "Gross margin \u00f7 avg inventory"),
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
        return html.P(
            "No ASQ exceptions yet. One appears when an order-point raise is skipped "
            "for exceeding the max difference.",
            className="empty-state",
        )
    cards = []
    for exception in list(reversed(state.exception_center[-6:])):
        cards.append(
            dbc.Card(
                dbc.CardBody(
                    [
                        html.Strong(exception.code),
                        html.Div(exception.message, className="mt-1 mb-2"),
                        html.Div(
                            [
                                html.Span(f"Day {exception.day}"),
                                html.Span(f"Item {exception.item_index + 1}"),
                                html.Span(f"OP {exception.op:.2f}"),
                                html.Span(f"ASQ {exception.asq:.2f}"),
                            ],
                            className="exception-meta",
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
