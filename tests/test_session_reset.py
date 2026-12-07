from __future__ import annotations

from dataclasses import replace

import pytest

from imsim.config import IMSimConfig
from imsim.models import default_state
from imsim.repository import (
    DatabaseSessionRepository,
    FileSessionRepository,
    SessionConflictError,
    SessionRepository,
)


@pytest.fixture(params=["file", "database"])
def repository(request, test_config: IMSimConfig, tmp_path) -> SessionRepository:
    if request.param == "file":
        return FileSessionRepository(test_config)
    url = f"sqlite+pysqlite:///{(tmp_path / 'sessions.db').as_posix()}"
    return DatabaseSessionRepository(replace(test_config, database_url=url))


def test_reset_replaces_an_existing_session_with_the_default_state(repository):
    state = repository.get_or_create("alice")
    state.day = 12
    state.is_initialized = True
    repository.save("alice", state)

    reset = repository.reset("alice")

    stored = repository.get_or_create("alice")
    assert stored.day == reset.day == default_state().day
    assert stored.is_initialized is False
    assert stored.revision == reset.revision == state.revision + 1


def test_reset_creates_a_session_that_does_not_exist_yet(repository):
    reset = repository.reset("new-session")

    stored = repository.get_or_create("new-session")
    assert stored.day == default_state().day
    assert stored.revision == reset.revision


def test_a_state_loaded_before_a_reset_can_no_longer_be_saved(repository):
    stale = repository.get_or_create("alice")
    repository.reset("alice")

    stale.day = 30
    with pytest.raises(SessionConflictError):
        repository.save("alice", stale)
    assert repository.get_or_create("alice").day == default_state().day
