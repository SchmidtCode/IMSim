from __future__ import annotations

import dash_ag_grid as dag
import dash_bootstrap_components as dbc
from dash import dcc, html

from .components import custom_order_grid_options, custom_order_grid_style, po_overview_grid_options
from .grids import PO_OVERVIEW_GRID_STYLE
from .primitives import action_button, modal_actions, number_field, shell_card, work_modal

_MANUAL_ITEM_FIELDS = (
    ("Usage rate (units per month)", "usage-rate-input", {"min_value": 1}),
    ("Lead time (days)", "lead-time-input", {"min_value": 1}),
    ("Item cost ($)", "item-cost-input", {"min_value": 0.01, "step": 0.01}),
    ("Initial PNA (units)", "pna-input", {"min_value": 0, "step": 1}),
    ("Safety allowance (%)", "safety-allowance-input", {"min_value": 0.01, "step": 0.1}),
    ("Standard pack (units)", "standard-pack-input", {"min_value": 1, "step": 1}),
    ("Hits per month", "hits-per-month-input", {"min_value": 1, "step": 1}),
)


def _number_fields() -> list[html.Div]:
    return [
        html.Div(
            [
                number_field(label, component_id, **props)
                for label, component_id, props in _MANUAL_ITEM_FIELDS
            ],
            className="item-field-grid",
        )
    ]


def _button_row(*buttons: html.Button) -> dbc.Row:
    return dbc.Row([dbc.Col(button) for button in buttons], className="g-2")


def _manual_item_card() -> dbc.Card:
    return shell_card(
        [
            html.H3("Add one item", className="panel-title-small"),
            *_number_fields(),
            html.Div(id="add-item-error", className="mb-2"),
            _button_row(
                action_button(
                    "Fill with random values",
                    "randomize-button",
                    "ghost",
                    class_name="button-block",
                ),
                action_button(
                    "Add item",
                    "submit-item-button",
                    "primary",
                    class_name="button-block",
                ),
            ),
        ],
        class_name="h-100",
    )


# Matches the header row of examples/sample-items.csv.
_IMPORT_COLUMNS = (
    "Usage Rate",
    "Lead Time",
    "Item Cost",
    "Initial PNA",
    "Safety Allowance (%)",
    "Standard Pack",
    "Hits Per Month",
)


def _import_card() -> dbc.Card:
    return shell_card(
        [
            html.H3("Import items", className="panel-title-small"),
            html.P(
                "Upload a CSV or Excel file with one item per row and these columns:",
                className="helper-copy",
            ),
            html.Ol(
                [html.Li(column) for column in _IMPORT_COLUMNS],
                className="import-column-list",
            ),
            dcc.Upload(
                id="upload-item",
                children=html.Div(["Drop files here or ", html.A("browse")]),
                multiple=True,
                accept=".csv,.xlsx",
                className="upload-shell",
            ),
            html.A(
                "Download sample CSV",
                href="/examples/sample-items.csv",
                download="sample-items.csv",
                className="sample-download",
            ),
            html.Div(id="output-item-upload", className="mt-3"),
            action_button(
                "Import items",
                "import-uploaded-items",
                "primary",
                class_name="mt-3",
            ),
            html.Div(id="upload-feedback", className="mt-3"),
        ],
        class_name="h-100",
    )


def _grid(
    grid_id: str,
    options: dict,
    *,
    style: dict[str, str] | None = None,
    column_size: str | None = None,
    default_col_def: dict[str, object] | None = None,
) -> dag.AgGrid:
    grid_props: dict[str, object] = {}
    if column_size is not None:
        grid_props["columnSize"] = column_size
    if default_col_def is not None:
        grid_props["defaultColDef"] = default_col_def
    return dag.AgGrid(
        id=grid_id,
        rowData=[],
        columnDefs=[],
        className="ag-theme-quartz imsim-ag-grid",
        dashGridOptions=options,
        style=style or {"height": "420px", "width": "100%"},
        **grid_props,
    )


def _grid_modal(
    *,
    title: str,
    component_id: str,
    grid_id: str,
    options: dict,
    footer_buttons: list[html.Button],
    style: dict[str, str] | None = None,
) -> dbc.Modal:
    return work_modal(
        title,
        component_id,
        _grid(grid_id, options, style=style),
        footer=modal_actions(footer_buttons),
        size="xl",
    )


def add_item_modal() -> dbc.Modal:
    return work_modal(
        "Add or import items",
        "add-item-modal",
        dbc.Row(
            [
                dbc.Col(_manual_item_card(), md=6),
                dbc.Col(_import_card(), md=6),
            ],
            className="g-3",
        ),
        size="xl",
    )


def custom_order_modal() -> dbc.Modal:
    return work_modal(
        "Place custom order",
        "place-custom-order-modal",
        _grid(
            "custom-order-grid",
            custom_order_grid_options(),
            style=custom_order_grid_style(),
            column_size="responsiveSizeToFit",
            default_col_def={
                "sortable": True,
                "filter": False,
                "resizable": True,
                "suppressSizeToFit": False,
            },
        ),
        footer=modal_actions(
            [
                action_button("Cancel", "cancel-custom-order-button", "secondary"),
                action_button("Place order", "place-order-button", "primary"),
            ]
        ),
        size="xl",
        body_class_name="custom-order-modal-body",
        dialog_class_name="custom-order-modal-dialog",
        content_class_name="imsim-modal-content custom-order-modal-content",
    )


def po_overview_modal() -> dbc.Modal:
    return _grid_modal(
        title="Open purchase orders",
        component_id="po-overview-modal",
        grid_id="po-overview-grid",
        options=po_overview_grid_options(),
        style=PO_OVERVIEW_GRID_STYLE,
        footer_buttons=[
            action_button("Cancel selected POs", "po-cancel-button", "quiet-danger", disabled=True),
            action_button("Close", "po-overview-close", "secondary"),
            action_button("Expedite selected", "po-expedite-button", "primary", disabled=True),
        ],
    )
