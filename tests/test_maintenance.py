from __future__ import annotations

import sys
import threading
import time
from dataclasses import replace

import pytest

from imsim.app import create_app
from imsim.callbacks.maintenance import _restart_notice, _shutdown_notice
from imsim.models import default_state
from imsim.repository import FileSessionRepository
from imsim.serve import RESTART_MESSAGE, run
from imsim.services.maintenance import MaintenanceController
from imsim.services.maintenance_state import (
    MaintenanceState,
    MaintenanceStore,
    shutdown_notice_seconds,
)

RUN_FOREVER = (sys.executable, "-c", "import time; time.sleep(60)")


class CountingRepository:
    def __init__(self):
        self.pauses = 0

    def pause_all(self):
        self.pauses += 1

    def persist_all(self):
        pass


def _restarting(seconds: float) -> MaintenanceState:
    return MaintenanceState(
        active=True, at=time.time() + seconds, message=RESTART_MESSAGE, restarting=True
    )


def _workers(path, repository, count=4):
    return [MaintenanceController(repository, False, MaintenanceStore(path)) for _ in range(count)]


def test_every_worker_sees_a_schedule_and_its_cancellation(tmp_path):
    first, second, *_ = _workers(tmp_path / "maintenance.json", CountingRepository())
    assert not second.snapshot().active

    first.schedule_shutdown_in(5, "Patch window")
    assert second.snapshot().message == "Patch window"
    assert not second.snapshot().closing

    second.cancel_shutdown()
    assert not first.snapshot().active


def test_only_one_worker_pauses_sessions_at_each_step(tmp_path):
    repository = CountingRepository()
    path = tmp_path / "maintenance.json"
    workers = _workers(path, repository)

    state = _restarting(30)
    workers[0]._store.write(state)
    for worker in workers * 2:
        assert worker.heartbeat().restarting
    assert repository.pauses == 1

    workers[0]._store.write(replace(state, at=time.time()))
    for worker in workers:
        worker._store.claim("restarting", worker.snapshot())
    for worker in workers * 2:
        assert worker.heartbeat().closing
    assert repository.pauses == 2


def test_state_stays_in_memory_without_a_shared_file():
    repository = CountingRepository()
    controller = MaintenanceController(repository, False)
    controller.schedule_shutdown_in(0)

    controller.heartbeat()
    controller.heartbeat()

    assert repository.pauses == 1
    assert not MaintenanceController(repository, False).snapshot().active


def test_pause_all_leaves_paused_sessions_untouched(test_config):
    repository = FileSessionRepository(test_config)
    for session_id, running in (("running", True), ("paused", False)):
        state = default_state()
        state.is_initialized = running
        repository.save(session_id, state)

    repository.pause_all()

    running, paused = (repository.get_or_create(name) for name in ("running", "paused"))
    assert (running.is_initialized, running.revision) == (False, 2)
    assert (paused.is_initialized, paused.revision) == (False, 1)


@pytest.mark.parametrize(
    ("value", "seconds"), [(None, 0), ("", 0), ("60", 60), ("-5", 0), ("soon", 0)]
)
def test_notice_length_comes_from_the_environment(monkeypatch, value, seconds):
    monkeypatch.delenv("IMSIM_SHUTDOWN_NOTICE_SECONDS", raising=False)
    if value is not None:
        monkeypatch.setenv("IMSIM_SHUTDOWN_NOTICE_SECONDS", value)
    assert shutdown_notice_seconds() == seconds


def test_launcher_returns_the_exit_code_of_a_server_that_stops_by_itself():
    assert run((sys.executable, "-c", "raise SystemExit(3)"), 60, []) == 3


def test_launcher_shows_the_notice_before_it_stops_the_server(tmp_path):
    copy = tmp_path / "seen.json"
    watch = (
        "import os, pathlib, shutil, time\n"
        "source = pathlib.Path(os.environ['IMSIM_MAINTENANCE_FILE'])\n"
        "while not source.exists(): time.sleep(0.02)\n"
        f"shutil.copy(source, {str(copy)!r})\n"
        "time.sleep(60)\n"
    )
    started = time.monotonic()

    run((sys.executable, "-c", watch), 3, [15])

    assert 3 <= time.monotonic() - started < 15
    seen = MaintenanceStore(copy).read()
    assert (seen.active, seen.restarting, seen.message) == (True, True, RESTART_MESSAGE)


@pytest.mark.parametrize(("notice", "signals"), [(0, [15]), (60, [15, 15])])
def test_launcher_stops_right_away_without_a_notice_or_after_a_second_signal(notice, signals):
    started = time.monotonic()
    run(RUN_FOREVER, notice, signals)
    assert time.monotonic() - started < 10


def test_launcher_waits_for_a_signal():
    signals: list[int] = []
    timer = threading.Timer(1, signals.append, [15])
    timer.start()
    started = time.monotonic()
    run(RUN_FOREVER, 0, signals)
    assert 1 <= time.monotonic() - started < 10


def _component(app, component_id: str):
    return next(c for c in app.layout._traverse() if getattr(c, "id", None) == component_id)


def test_pages_check_for_maintenance_only_when_it_can_happen(test_config, tmp_path):
    shared = tmp_path / "maintenance.json"
    for config, disabled in (
        (test_config, True),
        (replace(test_config, maintenance_file=shared), True),
        (replace(test_config, maintenance_file=shared, shutdown_notice_seconds=60), False),
        (replace(test_config, admin_token="secret"), False),
    ):
        assert _component(create_app(config), "shutdown-poll").disabled is disabled


def test_notices_describe_what_happens_next():
    restart = str(_restart_notice(_restarting(55)))
    assert RESTART_MESSAGE in restart
    assert "reloads when IMSim is back" in restart
    assert "shutting down in 01:05" in str(
        _shutdown_notice(MaintenanceState(active=True, message="Patch window"), 65)
    )
