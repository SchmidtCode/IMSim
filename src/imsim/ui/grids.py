from __future__ import annotations

import dash_ag_grid as dag
import dash_bootstrap_components as dbc

from ..models import SimulationState
from ..services.planning import item_on_order
from ..services.training import active_layout_variant, active_level, visible_columns

# Grids mount inside hidden shells; CSS size measurement can otherwise return zero.
_GRID_ROW_HEIGHT = 38
_GRID_HEADER_HEIGHT = 42


def _workspace_grid_height(state: SimulationState, *, surface: str) -> str:
    variant = active_layout_variant(state)
    if surface == "inventory":
        return {
            "workspace_basic": "36rem",
            "workspace_signal": "32rem",
            "workspace_advanced": "28rem",
            "workspace_certification": "26rem",
            "simulator": "28rem",
        }.get(variant, "28rem")
    return {
        "workspace_basic": "32rem",
        "workspace_signal": "30rem",
        "workspace_advanced": "26rem",
        "workspace_certification": "26rem",
        "simulator": "26rem",
    }.get(variant, "26rem")


# AG Grid 33+ themes grids with its Theming API (Quartz by default), so the legacy
# ag-theme-* classes do nothing. The grid's colors come from the --ag-* variables
# that assets/imsim.css sets under .theme-light/.theme-dark .imsim-ag-grid, so
# one class serves both themes and grids don't need rebuilding on a theme change.
GRID_CLASS_NAME = "imsim-ag-grid"

# Stable row ids let AG Grid update changed cells in place when rowData is replaced
# (every simulated day), instead of rebuilding every row. That keeps row focus,
# hover and selection steady and touches less of the DOM. AG Grid wants string ids;
# dash-ag-grid's expression parser has no String(), so concatenate with ''.
INVENTORY_ROW_ID = "params.data.item + ''"
PO_ROW_ID = "params.data.receipt_id"
CUSTOM_ORDER_ROW_ID = "params.data.item_index + ''"


def po_overview_grid_options() -> dict[str, object]:
    return {
        "rowHeight": _GRID_ROW_HEIGHT,
        "headerHeight": _GRID_HEADER_HEIGHT,
        "animateRows": False,
        "localeText": {"noRowsToShow": "No open purchase orders"},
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


def build_po_overview_grid(state: SimulationState) -> dag.AgGrid:
    rows = build_po_overview_rows(state)
    return dag.AgGrid(
        id="po-overview-grid",
        rowData=rows,
        getRowId=PO_ROW_ID,
        columnDefs=[
            {"field": "item", "headerName": "Item", "pinned": "left", "maxWidth": 90},
            {"field": "receipt_id", "headerName": "PO Line"},
            {"field": "qty", "headerName": "Qty", "type": "numericColumn"},
            {"field": "eta_day", "headerName": "ETA", "type": "numericColumn"},
            {"field": "days_left", "headerName": "Days Left", "type": "numericColumn"},
        ],
        defaultColDef={"sortable": True, "filter": True, "resizable": True},
        className=GRID_CLASS_NAME,
        columnSize="sizeToFit",
        dashGridOptions=po_overview_grid_options(),
        style={"height": _workspace_grid_height(state, surface="modal"), "width": "100%"},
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
                "monthly_usage": round(item.monthly_usage),
                "lead_time": round(item.lead_time),
                "op": round(item.op),
                "lp": round(item.lp),
                "oq": round(item.oq),
                "order_qty": int(round(item.soq)),
            }
        )
    return rows


def build_custom_order_grid(state: SimulationState) -> dag.AgGrid | dbc.Alert:
    rows = build_custom_order_rows(state)
    if not rows:
        return dbc.Alert("No items available.", color="warning")
    compact_numeric_column = {"type": "numericColumn", "minWidth": 72, "maxWidth": 96}
    return dag.AgGrid(
        id="custom-order-grid",
        rowData=rows,
        getRowId=CUSTOM_ORDER_ROW_ID,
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
                "headerName": "On Order",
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
            {"field": "monthly_usage", "headerName": "Usage", **compact_numeric_column},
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
                "headerName": "Order Qty",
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
        className=GRID_CLASS_NAME,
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
                "monthly_usage": round(item.monthly_usage, 2),
                "hits_per_month": round(item.hits_per_month, 2),
                "item_cost": round(item.item_cost, 2),
                "lead_time": round(item.lead_time, 2),
                "op": round(item.op, 2),
                "op_base_raw": round(item.op_base_raw, 2),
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
                "days_to_op": round(item.ats_days_from_op, 2),
                "daily_usage": round(item.daily_usage_rate.daily(), 2),
            }
        )
    return rows


def build_inventory_table(state: SimulationState):
    level = active_level(state)
    column_config = {
        "item": ("item", "Item"),
        "monthly_usage": ("monthly_usage", "Usage"),
        "hits_per_month": ("hits_per_month", "Hits"),
        "item_cost": ("item_cost", "Cost"),
        "lead_time": ("lead_time", "Lead Time"),
        "op": ("op", "OP"),
        "op_base_raw": ("op_base_raw", "Raw OP"),
        "lp": ("lp", "LP"),
        "eoq": ("eoq", "EOQ"),
        "oq": ("oq", "OQ"),
        "pna": ("pna", "PNA"),
        "on_hand": ("on_hand", "On Hand"),
        "on_order": ("on_order", "On Order"),
        "backorder": ("backorder", "Backorder"),
        "soq": ("soq", "SOQ"),
        "standard_pack": ("standard_pack", "Pack"),
        "safety_allowance": ("safety_allowance", "Safety %"),
        "cp": ("cp", "CP"),
        "surplus_line": ("surplus_line", "Surplus threshold"),
        "days_to_op": ("days_to_op", "Days to OP"),
        "daily_usage": ("daily_usage", "Daily Usage"),
    }
    rows = build_inventory_rows(state)
    if not rows:
        return dbc.Alert(
            "No items loaded yet. Add an item or import a sample workbook.", color="secondary"
        )
    selected_columns = visible_columns(state) or tuple(column_config.keys())
    compact_lesson_items = level is not None
    column_widths = {
        "item": {"minWidth": 72, "maxWidth": 90},
        "on_hand": {"minWidth": 120},
        "on_order": {"minWidth": 124},
        "backorder": {"minWidth": 128},
        "pna": {"minWidth": 108},
        "op": {"minWidth": 96},
        "op_base_raw": {"minWidth": 108},
        "lp": {"minWidth": 96},
        "oq": {"minWidth": 96},
        "eoq": {"minWidth": 96},
        "soq": {"minWidth": 96},
        "monthly_usage": {"minWidth": 112},
        "hits_per_month": {"minWidth": 96},
        "item_cost": {"minWidth": 96},
        "lead_time": {"minWidth": 120},
        "standard_pack": {"minWidth": 112},
        "safety_allowance": {"minWidth": 118},
        "cp": {"minWidth": 96},
        "surplus_line": {"minWidth": 168},
        "days_to_op": {"minWidth": 132},
        "daily_usage": {"minWidth": 128},
    }
    column_defs = []
    for key in selected_columns:
        field, header = column_config[key]
        column_def: dict[str, object] = {"field": field, "headerName": header}
        if key == "soq":
            column_def["headerTooltip"] = "Suggested order quantity."
        if key == "op_base_raw":
            column_def["headerTooltip"] = "Order point before the ASQ adjustment."
        if key == "item":
            column_def["pinned"] = "left"
        else:
            column_def["type"] = "numericColumn"
        column_def.update(column_widths.get(key, {}))
        column_defs.append(column_def)
    default_col_def = {"sortable": True, "filter": True, "resizable": True}
    dash_grid_options = {
        "rowHeight": _GRID_ROW_HEIGHT,
        "headerHeight": _GRID_HEADER_HEIGHT,
        "pagination": True,
        "paginationAutoPageSize": True,
        "paginationPageSizeSelector": False,
        "animateRows": False,
    }
    grid_style = {"height": _workspace_grid_height(state, surface="inventory"), "width": "100%"}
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
        if level is not None and level.index in (1, 2, 3, 6):
            min_height = "5rem"
        grid_style = {"height": "auto", "minHeight": min_height, "width": "100%"}
    grid_props: dict[str, object] = {}
    grid_props["columnSize"] = "responsiveSizeToFit" if compact_lesson_items else "sizeToFit"
    class_name = GRID_CLASS_NAME
    if compact_lesson_items:
        class_name = f"{class_name} lesson-inventory-grid"
    return dag.AgGrid(
        id="inventory-table-grid",
        rowData=rows,
        getRowId=INVENTORY_ROW_ID,
        columnDefs=column_defs,
        defaultColDef=default_col_def,
        className=class_name,
        dashGridOptions=dash_grid_options,
        style=grid_style,
        **grid_props,
    )
