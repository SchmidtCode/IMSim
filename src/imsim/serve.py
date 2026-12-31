"""Run Gunicorn in the container and warn users before it stops.

Docker sends SIGTERM when a container is stopped or replaced. With
IMSIM_SHUTDOWN_NOTICE_SECONDS set, this process first tells every worker that IMSim is
restarting, waits that long, then passes the signal on. A second signal skips the wait.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

from .services.maintenance_state import (
    MaintenanceState,
    MaintenanceStore,
    shutdown_notice_seconds,
)

RESTART_MESSAGE = "IMSim is updating and should be back in about a minute."
GUNICORN_COMMAND = ("gunicorn", "--config", "python:imsim.gunicorn_config", "imsim.wsgi:server")
# Sessions are paused a last time this long before Gunicorn is told to stop.
FINAL_PAUSE_SECONDS = 5.0
_POLL_SECONDS = 0.25


def _wait_for_notice(
    process: subprocess.Popen, store: MaintenanceStore, notice_seconds: float, signals: list[int]
) -> None:
    if notice_seconds <= 0 or store.read().closing:
        return  # No notice wanted, or a scheduled shutdown already warned everyone.
    print(f"Stopping in {notice_seconds:g} seconds. Users see an update notice.", flush=True)
    stop_at = time.time() + notice_seconds
    store.write(
        MaintenanceState(
            active=True,
            at=stop_at - min(FINAL_PAUSE_SECONDS, notice_seconds / 2),
            message=RESTART_MESSAGE,
            restarting=True,
        )
    )
    while time.time() < stop_at and len(signals) < 2 and process.poll() is None:
        time.sleep(_POLL_SECONDS)


def run(command: Sequence[str], notice_seconds: float, signals: list[int]) -> int:
    """Run ``command`` until it exits or a signal arrives. Returns its exit code."""
    with tempfile.TemporaryDirectory(prefix="imsim-") as shared_dir:
        maintenance_file = Path(shared_dir) / "maintenance.json"
        process = subprocess.Popen(
            command, env={**os.environ, "IMSIM_MAINTENANCE_FILE": str(maintenance_file)}
        )
        while process.poll() is None and not signals:
            time.sleep(_POLL_SECONDS)
        if process.poll() is None:
            _wait_for_notice(process, MaintenanceStore(maintenance_file), notice_seconds, signals)
            process.terminate()
        code = process.wait()
    return code if code >= 0 else 128 - code


def main() -> None:
    signals: list[int] = []
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda received, _frame: signals.append(received))
    sys.exit(run(GUNICORN_COMMAND, shutdown_notice_seconds(), signals))


if __name__ == "__main__":
    main()
