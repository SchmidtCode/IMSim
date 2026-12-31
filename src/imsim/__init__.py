from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .app import create_app
    from .config import IMSimConfig

__all__ = ["IMSimConfig", "create_app"]


def __getattr__(name: str) -> Any:
    # Loaded on first use, so the container launcher (imsim.serve) doesn't load Dash.
    if name == "create_app":
        from .app import create_app

        return create_app
    if name == "IMSimConfig":
        from .config import IMSimConfig

        return IMSimConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
