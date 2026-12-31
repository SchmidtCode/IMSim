from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd
import pytest
from dash_ag_grid import AgGrid

from imsim.services.uploads import (
    DEFAULT_MAX_UPLOAD_BYTES,
    coerce_uploaded,
    parse_contents,
    read_uploaded_table,
)


def _encode_bytes(payload: bytes, mime: str = "text/csv") -> str:
    encoded = base64.b64encode(payload).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def test_coerce_uploaded_normalizes_headers():
    frame = pd.DataFrame(
        {
            "Usage Rate": [10],
            "Lead Time (days)": [30],
            "Item Cost": [12],
            "Initial PNA": [3],
            "Safety Allowance (%)": [25],
            "Standard Pack": [5],
            "Hits Per Month": [4],
        }
    )
    normalized = coerce_uploaded(frame)
    assert list(normalized.columns) == [
        "monthly_usage",
        "lead_time_days",
        "item_cost",
        "initial_pna",
        "safety_allowance_pct",
        "standard_pack",
        "hits_per_month",
    ]


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
TEMPLATE_HEADERS = [
    "Monthly Usage",
    "Lead Time (Days)",
    "Item Cost",
    "Initial PNA",
    "Safety Allowance (%)",
    "Standard Pack",
    "Hits Per Month",
]


@pytest.mark.parametrize("filename", ["sample-items.csv", "Example.xlsx"])
def test_example_files_share_the_template_headers_and_import(filename):
    payload = _encode_bytes((EXAMPLES / filename).read_bytes())

    frame = read_uploaded_table(payload, filename)

    assert list(frame.columns) == TEMPLATE_HEADERS
    assert len(coerce_uploaded(frame)) == 3


@pytest.mark.parametrize(
    "header", ["Monthly Usage", "Usage Rate", "usage_rate", "Usage Rate (Per Month)"]
)
def test_files_from_earlier_templates_still_import(header):
    values = dict(zip([header, *TEMPLATE_HEADERS[1:]], [10, 30, 5, 1, 20, 1, 3], strict=True))

    normalized = coerce_uploaded(pd.DataFrame([values]))

    assert normalized.loc[0, "monthly_usage"] == 10


def test_coerce_uploaded_rejects_duplicate_aliases():
    frame = pd.DataFrame(
        {
            "Usage Rate": [10],
            "monthly_usage": [12],
            "Lead Time": [30],
            "Item Cost": [5],
            "Initial PNA": [1],
            "Safety Allowance (%)": [20],
            "Standard Pack": [1],
            "Hits Per Month": [3],
        }
    )
    with pytest.raises(ValueError, match="Duplicate logical columns"):
        coerce_uploaded(frame)


def test_read_uploaded_table_supports_csv_and_xlsx(tmp_path: Path):
    frame = pd.DataFrame(
        {
            "Usage Rate": [10],
            "Lead Time": [30],
            "Item Cost": [5],
            "Initial PNA": [1],
            "Safety Allowance (%)": [20],
            "Standard Pack": [1],
            "Hits Per Month": [3],
        }
    )
    csv_payload = _encode_bytes(frame.to_csv(index=False).encode("utf-8"))
    assert not read_uploaded_table(csv_payload, "sample.csv").empty

    xlsx_path = tmp_path / "sample.xlsx"
    frame.to_excel(xlsx_path, index=False)
    xlsx_payload = _encode_bytes(
        xlsx_path.read_bytes(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    assert not read_uploaded_table(xlsx_payload, "sample.xlsx").empty


def test_read_uploaded_table_rejects_xls():
    with pytest.raises(ValueError, match="csv or .xlsx"):
        read_uploaded_table(_encode_bytes(b"bad"), "legacy.xls")


def test_read_uploaded_table_rejects_oversized_payload():
    payload = _encode_bytes(b"x" * (DEFAULT_MAX_UPLOAD_BYTES + 1))

    with pytest.raises(ValueError, match="too large"):
        read_uploaded_table(payload, "sample.csv")


def test_parse_contents_returns_preview_card():
    frame = pd.DataFrame(
        {
            "Usage Rate": [10],
            "Lead Time": [30],
            "Item Cost": [5],
            "Initial PNA": [1],
            "Safety Allowance (%)": [20],
            "Standard Pack": [1],
            "Hits Per Month": [3],
        }
    )
    payload = _encode_bytes(frame.to_csv(index=False).encode("utf-8"))
    preview = parse_contents(payload, "sample.csv", 0)
    assert getattr(preview, "className", "") == "preview-card"
    grid = preview.children.children[3]
    assert isinstance(grid, AgGrid)
    assert grid.rowData[0]["monthly_usage"] == 10
    assert grid.dashGridOptions["paginationPageSize"] == 10
