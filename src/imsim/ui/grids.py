from __future__ import annotations

import dash_ag_grid as dag
import dash_bootstrap_components as dbc

from ..models import SimulationState
from ..services.planning import item_on_order
from ..services.training import active_layout_variant, active_level, visible_columns

# Grids mount inside hidden shells; CSS size measurement can otherwise return zero.
_GRID_ROW_HEIGHT = 38
_GRID_HEADER_HEIGHT = 42
# The pager row under a paginated grid, plus the grid's top and bottom borders.
_GRID_PAGER_ALLOWANCE = 52
_SIMULATOR_GRID_MIN_ROWS = 3


def _inventory_grid_height(state: SimulationState) -> str:
    variant = active_layout_variant(state)
    if variant == "simulator":
        # Fit the rows there are, up to the cap; past it the pager takes over.
        rows = max(len(state.items), _SIMULATOR_GRID_MIN_ROWS)
        fitted = _GRID_HEADER_HEIGHT + rows * _GRID_ROW_HEIGHT + _GRID_PAGER_ALLOWANCE
        return f"min({fitted}px, 28rem)"
    return {
        "workspace_basic": "36rem",
        "workspace_signal": "32rem",
        "workspace_advanced": "28rem",
        "workspace_certification": "26rem",
    }.get(variant, "28rem")


_QTY_FORMAT = {"function": "params.value == null ? '' : d3.format(',.1f')(params.value)"}
_DAYS_FORMAT = {"function": "params.value == null ? '' : d3.format(',.1f')(params.value)"}
_COST_FORMAT = {"function": "params.value == null ? '' : d3.format('$,.2f')(params.value)"}
_PCT_FORMAT = {"function": "params.value == null ? '' : d3.format('.1f')(params.value) + '%'"}
_INT_FORMAT = {"function": "params.value == null ? '' : d3.format(',d')(params.value)"}

_INVENTORY_FORMATS: dict[str, dict[str, str]] = {
    "usage_rate": _QTY_FORMAT,
    "hits_per_month": _QTY_FORMAT,
    "item_cost": _COST_FORMAT,
    "lead_time": _DAYS_FORMAT,
    "op": _QTY_FORMAT,
    "lp": _QTY_FORMAT,
    "eoq": _QTY_FORMAT,
    "oq": _QTY_FORMAT,
    "pna": _QTY_FORMAT,
    "on_hand": _QTY_FORMAT,
    "on_order": _QTY_FORMAT,
    "backorder": _QTY_FORMAT,
    "soq": _QTY_FORMAT,
    "standard_pack": _INT_FORMAT,
    "safety_allowance": _PCT_FORMAT,
    "cp": _QTY_FORMAT,
    "surplus_line": _QTY_FORMAT,
    "days_to_op": _DAYS_FORMAT,
    "daily_usage": _QTY_FORMAT,
}


def _grid_theme_class(theme: str) -> str:
    return (
        "ag-theme-quartz-dark imsim-ag-grid" if theme == "dark" else "ag-theme-quartz imsim-ag-grid"
    )


PO_OVERVIEW_GRID_STYLE = {"width": "100%"}


def po_overview_grid_options() -> dict[str, object]:
    return {
        "rowHeight": _GRID_ROW_HEIGHT,
        "headerHeight": _GRID_HEADER_HEIGHT,
        "animateRows": False,
        "domLayout": "autoHeight",
        "pagination": True,
        "paginationPageSize": 10,
        "paginationPageSizeSelector": False,
        "localeText": {
            "noRowsToShow": (
                "No open purchase orders. Orders you place show here until they arrive."
            )
        },
        "rowSelection": {
            "mode": "multiRow",
            "checkboxes": True,
            "headerCheckbox": True,
            "enableClickSelection": True,
            "enableSelectionWithoutKeys": True,
        },
        "selectionColumnDef": {
            "width": 56,
            "maxWidth": 56,
            "resizable": False,
            "sortable": False,
            "pinned": "left",
        },
    }


def custom_order_grid_options() -> dict[str, object]:
    return {
        "rowHeight": _GRID_ROW_HEIGHT,
        "headerHeight": _GRID_HEADER_HEIGHT,
        "animateRows": False,
        "singleClickEdit": True,
        "stopEditingWhenCellsLoseFocus": True,
        "enterNavigatesVerticallyAfterEdit": True,
        "suppressHorizontalScroll": True,
    }


def custom_order_grid_style(row_count: int = 0) -> dict[str, str]:
    border_allowance = 2
    min_height = _GRID_HEADER_HEIGHT + (max(row_count, 1) * _GRID_ROW_HEIGHT) + border_allowance
    capped_height = min(min_height, 520)
    return {
        "height": f"{capped_height}px",
        "maxHeight": "min(520px, calc(100vh - 13rem))",
        "maxWidth": "62rem",
        "width": "100%",
    }


def build_po_overview_rows(state: SimulationState) -> list[dict[str, int | float | str]]:
    rows: list[dict[str, int | float | str]] = []
    for item_index, item in enumerate(state.items):
        for receipt in item.pipeline:
            days_left = max(0, receipt.eta_day - state.day)
            rows.append(
                {
                    "item": item_index + 1,
                    "receipt_id": receipt.receipt_id,
                    "qty": int(receipt.qty),
                    "eta_day": int(receipt.eta_day),
                    "days_left": days_left,
                }
            )
    return rows


def build_po_overview_grid(state: SimulationState, theme: str = "light") -> dag.AgGrid:
    rows = build_po_overview_rows(state)
    return dag.AgGrid(
        id="po-overview-grid",
        rowData=rows,
        columnDefs=[
            {"field": "item", "headerName": "Item", "pinned": "left", "maxWidth": 90},
            {"field": "receipt_id", "headerName": "PO line"},
            {"field": "qty", "headerName": "Qty", "type": "numericColumn"},
            {"field": "eta_day", "headerName": "ETA", "type": "numericColumn"},
            {"field": "days_left", "headerName": "Days left", "type": "numericColumn"},
        ],
        defaultColDef={"sortable": True, "filter": False, "resizable": True},
        className=_grid_theme_class(theme),
        columnSize="sizeToFit",
        dashGridOptions=po_overview_grid_options(),
        style=PO_OVERVIEW_GRID_STYLE,
    )


def build_custom_order_rows(state: SimulationState) -> list[dict[str, int | float]]:
    rows: list[dict[str, int | float]] = []
    for index, item in enumerate(state.items, start=1):
        rows.append(
            {
                "item_index": index - 1,
                "item": index,
                "on_hand": int(item.on_hand),
                "on_order": int(item_on_order(item)),
                "backorder": int(item.backorder),
                "usage_rate": round(item.usage_rate),
                "lead_time": round(item.lead_time),
                "op": round(item.op),
                "lp": round(item.lp),
                "oq": round(item.oq),
                "order_qty": int(round(item.soq)),
            }
        )
    return rows


def build_custom_order_grid(state: SimulationState, theme: str = "light") -> dag.AgGrid | dbc.Alert:
    rows = build_custom_order_rows(state)
    if not rows:
        return dbc.Alert("No items available.", color="warning")
    compact_numeric_column = {"type": "numericColumn", "minWidth": 72, "maxWidth": 96}
    return dag.AgGrid(
        id="custom-order-grid",
        rowData=rows,
        columnDefs=[
            {
                "field": "item",
                "headerName": "Item",
                "pinned": "left",
                "minWidth": 64,
                "maxWidth": 76,
            },
            {
                "field": "on_hand",
                "headerName": "ATS",
                "headerTooltip": "Available to sell (on hand).",
                **compact_numeric_column,
            },
            {
                "field": "on_order",
                "headerName": "On order",
                "minWidth": 86,
                "maxWidth": 104,
                "type": "numericColumn",
            },
            {
                "field": "backorder",
                "headerName": "Backorder",
                "minWidth": 96,
                "maxWidth": 112,
                "type": "numericColumn",
            },
            {"field": "usage_rate", "headerName": "Usage", **compact_numeric_column},
            {
                "field": "lead_time",
                "headerName": "Lead",
                "headerTooltip": "Lead time.",
                **compact_numeric_column,
            },
            {"field": "op", "headerName": "OP", **compact_numeric_column},
            {"field": "lp", "headerName": "LP", **compact_numeric_column},
            {"field": "oq", "headerName": "OQ", **compact_numeric_column},
            {
                "field": "order_qty",
                "headerName": "Order qty",
                "type": "numericColumn",
                "minWidth": 104,
                "maxWidth": 120,
                "editable": True,
                "cellClass": "custom-order-qty-cell",
                "cellEditor": "agNumberCellEditor",
                "cellEditorParams": {
                    "min": 0,
                    "step": 1,
                    "showStepperButtons": True,
                },
                "headerTooltip": (
                    "Current suggested order quantity (SOQ); adjust before placing "
                    "the custom order."
                ),
            },
        ],
        defaultColDef={
            "sortable": True,
            "filter": False,
            "resizable": True,
            "suppressSizeToFit": False,
        },
        className=_grid_theme_class(theme),
        columnSize="responsiveSizeToFit",
        dashGridOptions=custom_order_grid_options(),
        style=custom_order_grid_style(len(rows)),
    )


def build_inventory_rows(state: SimulationState) -> list[dict[str, float | int]]:
    rows = []
    for index, item in enumerate(state.items, start=1):
        rows.append(
            {
                "item": index,
                "usage_rate": round(item.usage_rate, 2),
                "hits_per_month": round(item.hits_per_month, 2),
                "item_cost": round(item.item_cost, 2),
                "lead_time": round(item.lead_time, 2),
                "op": round(item.op, 2),
                "lp": round(item.lp, 2),
                "eoq": round(item.eoq, 2),
                "oq": round(item.oq, 2),
                "pna": round(item.pna, 2),
                "on_hand": round(item.on_hand, 2),
                "on_order": round(item_on_order(item), 2),
                "backorder": round(item.backorder, 2),
                "soq": round(item.soq, 2),
                "standard_pack": round(item.standard_pack, 2),
                "safety_allowance": round(item.safety_allowance * 100.0, 1),
                "cp": round(item.cp, 2),
                "surplus_line": round(item.surplus_line, 2),
                "days_to_op": round(item.ats_days_frm_op, 2),
                "daily_usage": round(item.daily_ur, 2),
            }
        )
    return rows


def build_inventory_table(state: SimulationState, theme: str = "light"):
    level = active_level(state)
    column_config = {
        "item": ("item", "Item"),
        "usage_rate": ("usage_rate", "Usage"),
        "hits_per_month": ("hits_per_month", "Hits"),
        "item_cost": ("item_cost", "Cost"),
        "lead_time": ("lead_time", "Lead time"),
        "op": ("op", "OP"),
        "lp": ("lp", "LP"),
        "eoq": ("eoq", "EOQ"),
        "oq": ("oq", "OQ"),
        "pna": ("pna", "PNA"),
        "on_hand": ("on_hand", "On hand"),
        "on_order": ("on_order", "On order"),
        "backorder": ("backorder", "Backorder"),
        "soq": ("soq", "SOQ"),
        "standard_pack": ("standard_pack", "Pack"),
        "safety_allowance": ("safety_allowance", "Safety"),
        "cp": ("cp", "CP"),
        "surplus_line": ("surplus_line", "Surplus threshold"),
        "days_to_op": ("days_to_op", "Days to OP"),
        "daily_usage": ("daily_usage", "Daily usage"),
    }
    rows = build_inventory_rows(state)
    if not rows:
        return dbc.Alert(
            "No items loaded yet. Add an item or import a sample workbook.", color="secondary"
        )
    selected_columns = visible_columns(state) or tuple(column_config.keys())
    compact_lesson_items = level is not None
    # Sized for sentence-case headers without filter icons.
    column_widths = {
        "item": {"minWidth": 64, "maxWidth": 80},
        "on_hand": {"minWidth": 88},
        "on_order": {"minWidth": 92},
        "backorder": {"minWidth": 100},
        "pna": {"minWidth": 76},
        "op": {"minWidth": 72},
        "lp": {"minWidth": 72},
        "oq": {"minWidth": 72},
        "eoq": {"minWidth": 72},
        "soq": {"minWidth": 72},
        "usage_rate": {"minWidth": 80},
        "hits_per_month": {"minWidth": 72},
        "item_cost": {"minWidth": 88},
        "lead_time": {"minWidth": 92},
        "standard_pack": {"minWidth": 72},
        "safety_allowance": {"minWidth": 80},
        "cp": {"minWidth": 72},
        "surplus_line": {"minWidth": 136},
        "days_to_op": {"minWidth": 100},
        "daily_usage": {"minWidth": 104},
    }
    column_defs = []
    for key in selected_columns:
        field, header = column_config[key]
        column_def: dict[str, object] = {"field": field, "headerName": header}
        if key == "soq":
            column_def["headerTooltip"] = "Suggested order quantity."
        if key == "item":
            column_def["pinned"] = "left"
        else:
            column_def["type"] = "numericColumn"
            if key in _INVENTORY_FORMATS:
                column_def["valueFormatter"] = _INVENTORY_FORMATS[key]
        column_def.update(column_widths.get(key, {}))
        column_defs.append(column_def)
    default_col_def = {"sortable": True, "filter": False, "resizable": True}
    dash_grid_options = {
        "rowHeight": _GRID_ROW_HEIGHT,
        "headerHeight": _GRID_HEADER_HEIGHT,
        "pagination": True,
        "paginationAutoPageSize": True,
        "paginationPageSizeSelector": False,
        "animateRows": False,
    }
    grid_style = {"height": _inventory_grid_height(state), "width": "100%"}
    if compact_lesson_items:
        default_col_def.update({"sortable": False, "filter": False})
        dash_grid_options = {
            "rowHeight": _GRID_ROW_HEIGHT,
            "headerHeight": _GRID_HEADER_HEIGHT,
            "animateRows": False,
            "domLayout": "autoHeight",
            "pagination": False,
        }
        min_height = "7.5rem"
        if level is not None and level.index in (2, 3, 6):
            min_height = "5rem"
        grid_style = {"height": "auto", "minHeight": min_height, "width": "100%"}
    grid_props: dict[str, object] = {}
    grid_props["columnSize"] = "responsiveSizeToFit" if compact_lesson_items else "sizeToFit"
    class_name = _grid_theme_class(theme)
    if compact_lesson_items:
        class_name = f"{class_name} lesson-inventory-grid"
    return dag.AgGrid(
        id="inventory-table-grid",
        rowData=rows,
        columnDefs=column_defs,
        defaultColDef=default_col_def,
        className=class_name,
        dashGridOptions=dash_grid_options,
        style=grid_style,
        **grid_props,
    )
