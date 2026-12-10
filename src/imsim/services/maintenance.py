from __future__ import annotations

import os
import signal
import threading
import time
from dataclasses import dataclass

from ..repository import SessionRepository

# How often each browser asks whether maintenance is scheduled. Idle polling is slow so
# pages reach network idle and the server isn't asked every second per visitor; once a
# shutdown is scheduled the banner counts down each second.
MAINTENANCE_POLL_IDLE_MS = 15_000
MAINTENANCE_POLL_ACTIVE_MS = 1_000


@dataclass(slots=True)
class MaintenanceState:
    active: bool = False
    at: float = 0.0
    message: str = ""
    closing: bool = False


class MaintenanceController:
    def __init__(self, repository: SessionRepository, allow_dev_shutdown: bool):
        self._repository = repository
        self._allow_dev_shutdown = allow_dev_shutdown
        self._state = MaintenanceState()
        self._lock = threading.RLock()
        self._watchdog_started = False

    def schedule_shutdown_in(self, minutes: float, message: str = "Maintenance") -> None:
        with self._lock:
            self._state.active = True
            self._state.at = time.time() + max(0.0, float(minutes)) * 60.0
            self._state.message = message
            self._state.closing = False

    def cancel_shutdown(self) -> None:
        with self._lock:
            self._state = MaintenanceState()

    def snapshot(self) -> MaintenanceState:
        with self._lock:
            return MaintenanceState(
                active=self._state.active,
                at=self._state.at,
                message=self._state.message,
                closing=self._state.closing,
            )

    def gentle_stop_all_sessions(self) -> None:
        self._repository.pause_all()
        self._repository.persist_all()

    def heartbeat(self) -> MaintenanceState:
        state = self.snapshot()
        if not state.active:
            return state
        remaining = state.at - time.time()
        if remaining <= 0.5 and not state.closing:
            self.gentle_stop_all_sessions()
            with self._lock:
                self._state.closing = True
                state = self.snapshot()
            if self._allow_dev_shutdown:
                os.kill(os.getpid(), signal.SIGTERM)
        return state

    def start_watchdog_once(self) -> None:
        if self._watchdog_started:
            return
        thread = threading.Thread(target=self._watchdog, daemon=True)
        thread.start()
        self._watchdog_started = True

    def _watchdog(self) -> None:
        while True:
            time.sleep(1.0)
            self.heartbeat()
