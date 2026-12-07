from __future__ import annotations


def format_money(value: float) -> str:
    return f"${value:,.2f}"


def format_percent(value: float | None) -> str:
    """Format a value that is already a percentage, such as 12.5 for 12.5%."""
    return "—" if value is None else f"{value:.1f}%"
