from __future__ import annotations

import os
import signal
import threading
import time

from ..repository import SessionRepository
from .maintenance_state import MaintenanceState, MaintenanceStore

# How often each browser asks whether maintenance is scheduled. Idle polling is slow so
# pages reach network idle and the server isn't asked every second per visitor; once a
# shutdown is scheduled the banner counts down each second.
MAINTENANCE_POLL_IDLE_MS = 15_000
MAINTENANCE_POLL_ACTIVE_MS = 1_000


class MaintenanceController:
    def __init__(
        self,
        repository: SessionRepository,
        allow_dev_shutdown: bool,
        store: MaintenanceStore | None = None,
    ):
        self._repository = repository
        self._allow_dev_shutdown = allow_dev_shutdown
        self._store = store or MaintenanceStore()
        self._watchdog_started = False

    def schedule_shutdown_in(self, minutes: float, message: str = "Maintenance") -> None:
        at = time.time() + max(0.0, float(minutes)) * 60.0
        self._store.write(MaintenanceState(active=True, at=at, message=message))

    def cancel_shutdown(self) -> None:
        self._store.write(MaintenanceState())

    def snapshot(self) -> MaintenanceState:
        return self._store.read()

    def gentle_stop_all_sessions(self) -> None:
        self._repository.pause_all()
        self._repository.persist_all()

    def heartbeat(self) -> MaintenanceState:
        state = self.snapshot()
        # Every worker gets here, but only the first one pauses the sessions. A restart
        # pauses them right away, then once more in case someone pressed Start since.
        if state.restarting and self._store.claim("restarting", state):
            self.gentle_stop_all_sessions()
        if state.closing and self._store.claim("closing", state):
            self.gentle_stop_all_sessions()
            if self._allow_dev_shutdown and not state.restarting:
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
