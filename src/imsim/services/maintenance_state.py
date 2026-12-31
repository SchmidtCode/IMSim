"""Maintenance state shared by the container launcher and every Gunicorn worker.

Keep the imports light: the launcher (imsim.serve) stays in memory next to Gunicorn.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path


def shutdown_notice_seconds() -> int:
    """How long to warn users before stopping. 0 (the default) stops right away."""
    try:
        return max(0, int(os.environ.get("IMSIM_SHUTDOWN_NOTICE_SECONDS") or 0))
    except ValueError:
        return 0


@dataclass(slots=True)
class MaintenanceState:
    active: bool = False
    at: float = 0.0
    message: str = ""
    # True when the container is stopping, for example during an update.
    restarting: bool = False

    @property
    def closing(self) -> bool:
        return self.active and self.at - time.time() <= 0.5


class MaintenanceStore:
    """Holds the state in memory, or in a file when several processes share it."""

    def __init__(self, path: Path | None = None):
        self._path = path
        self._lock = threading.RLock()
        self._state = MaintenanceState()
        self._claimed: set[str] = set()

    def read(self) -> MaintenanceState:
        with self._lock:
            if self._path is None:
                return MaintenanceState(**asdict(self._state))
            try:
                return MaintenanceState(**json.loads(self._path.read_text(encoding="utf-8")))
            except FileNotFoundError:
                return MaintenanceState()

    def write(self, state: MaintenanceState) -> None:
        with self._lock:
            if self._path is None:
                self._state = MaintenanceState(**asdict(state))
                return
            # Replace the file in one step, so a reader never sees half of it.
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=self._path.parent, delete=False
            ) as handle:
                json.dump(asdict(state), handle)
            os.replace(handle.name, self._path)

    def claim(self, step: str, state: MaintenanceState) -> bool:
        """Return True for the first caller only, across all processes sharing the file."""
        key = f"{step}-{state.at:.6f}"
        with self._lock:
            if self._path is None:
                if key in self._claimed:
                    return False
                self._claimed.add(key)
                return True
            try:
                self._path.with_name(f"{self._path.name}.{key}").touch(exist_ok=False)
            except FileExistsError:
                return False
            return True
