from __future__ import annotations

import json
import os
import re
import tempfile
import time
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any

from sqlalchemy import JSON, DateTime, Integer, String, create_engine, inspect, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from .config import IMSimConfig
from .models import SimulationState, default_state


class SessionConflictError(RuntimeError):
    pass


class InvalidSessionIdError(ValueError):
    pass


_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_WINDOWS_REPLACE_ATTEMPTS = 5
_WINDOWS_REPLACE_RETRY_DELAY_SECONDS = 0.05
_SESSION_LOCKS_GUARD = RLock()
# Session files start with the revision (SimulationState's first field), so a save
# can check it from the first bytes instead of parsing the whole file.
_REVISION_PREFIX_RE = re.compile(rb'\A\s*\{\s*"revision"\s*:\s*(-?\d+)')
_REVISION_PREFIX_BYTES = 64


def normalize_session_id(session_id: str) -> str:
    normalized = str(session_id or "").strip()
    if not _SESSION_ID_RE.fullmatch(normalized):
        raise InvalidSessionIdError("Session ID must be 1-128 chars of letters, numbers, _ or -.")
    return normalized


class SessionRepository(ABC):
    """Storage for per-browser simulation sessions.

    Implementations use optimistic concurrency: ``save`` must raise
    ``SessionConflictError`` when the stored revision no longer matches
    ``state.revision``, and must bump ``state.revision`` after a write.
    """

    @abstractmethod
    def get_or_create(self, session_id: str) -> SimulationState: ...

    @abstractmethod
    def save(self, session_id: str, state: SimulationState) -> None: ...

    @abstractmethod
    def pause_all(self) -> None:
        """Pause every running session."""

    def reset(self, session_id: str) -> SimulationState:
        """Replace the session with a fresh default state, creating it if needed.

        The fresh state takes over the stored revision, so the save overwrites it
        and any state loaded before the reset can no longer be saved.
        """
        session_id = normalize_session_id(session_id)
        with self.session_lock(session_id):
            state = default_state()
            state.revision = self.get_or_create(session_id).revision
            self.save(session_id, state)
            return state.clone()

    def persist_all(self) -> None:
        """Flush buffered state. Both built-in repositories write through on save."""
        return None

    def session_lock(self, session_id: str) -> RLock:
        """Return the in-process lock that serializes load-modify-save for one session.

        ``save`` only detects a concurrent write after the fact. Holding this lock
        across the whole read-modify-write keeps two requests in this process from
        racing, so a running simulation tick can't make a user's action fail with a
        conflict. Other processes still rely on the revision check.
        """
        session_id = normalize_session_id(session_id)
        with _SESSION_LOCKS_GUARD:
            registry = self.__dict__.setdefault("_session_locks", {})
            lock = registry.get(session_id)
            if lock is None:
                lock = registry[session_id] = RLock()
            return lock


class Base(DeclarativeBase):
    pass


class SessionStateRecord(Base):
    __tablename__ = "session_states"

    session_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    state_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class FileSessionRepository(SessionRepository):
    """One JSON file per session.

    Each session has its own lock (``session_lock``), so requests for different
    sessions read and write their files in parallel instead of queueing behind
    one repository-wide lock.
    """

    def __init__(self, config: IMSimConfig):
        self._config = config
        self._session_dir = Path(config.session_dir)
        self._session_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, session_id: str) -> Path:
        return self._session_dir / f"{normalize_session_id(session_id)}.json"

    def get_or_create(self, session_id: str) -> SimulationState:
        session_id = normalize_session_id(session_id)
        with self.session_lock(session_id):
            path = self.path_for(session_id)
            # A freshly parsed state belongs to the caller alone, so no copy is needed.
            state = self._load_path(path)
            if state is None:
                state = default_state()
                state.revision = 1
                self._write_path(path, state.to_dict())
            return state

    def save(self, session_id: str, state: SimulationState) -> None:
        session_id = normalize_session_id(session_id)
        with self.session_lock(session_id):
            path = self.path_for(session_id)
            current_revision = self._stored_revision(path)
            if current_revision is None:
                if state.revision > 0:
                    raise SessionConflictError(f"Session {session_id} no longer exists.")
                next_revision = 1
            elif current_revision != state.revision:
                raise SessionConflictError(
                    f"Session {session_id} changed from revision "
                    f"{state.revision} to {current_revision}."
                )
            else:
                next_revision = current_revision + 1
            data = state.to_dict()
            data["revision"] = next_revision
            self._write_path(path, data)
            state.revision = next_revision

    def pause_all(self) -> None:
        for path in self._session_dir.glob("*.json"):
            try:
                lock = self.session_lock(path.stem)
            except InvalidSessionIdError:
                continue
            with lock:
                state = self._load_path(path)
                if state is None or not state.is_initialized:
                    continue
                state.is_initialized = False
                state.revision += 1
                self._write_path(path, state.to_dict())

    def _load_path(self, path: Path) -> SimulationState | None:
        try:
            with path.open("r", encoding="utf-8") as handle:
                return SimulationState.from_dict(json.load(handle))
        except FileNotFoundError:
            return None

    def _stored_revision(self, path: Path) -> int | None:
        """Return the revision on disk, or None when the session file doesn't exist."""
        try:
            with path.open("rb") as handle:
                prefix = handle.read(_REVISION_PREFIX_BYTES)
        except FileNotFoundError:
            return None
        match = _REVISION_PREFIX_RE.match(prefix)
        if match is not None:
            return max(0, int(match.group(1)))
        # Files written in another key order fall back to a full parse.
        state = self._load_path(path)
        return None if state is None else state.revision

    def _write_path(self, path: Path, data: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                json.dump(data, handle, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
                tmp_path = Path(handle.name)
            self._replace_path(tmp_path, path)
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def _replace_path(self, source: Path, target: Path) -> None:
        for attempt in range(_WINDOWS_REPLACE_ATTEMPTS):
            try:
                os.replace(source, target)
                return
            except PermissionError:
                if attempt == _WINDOWS_REPLACE_ATTEMPTS - 1:
                    raise
                time.sleep(_WINDOWS_REPLACE_RETRY_DELAY_SECONDS)


class DatabaseSessionRepository(SessionRepository):
    def __init__(self, config: IMSimConfig):
        if not config.database_url:
            raise ValueError("DatabaseSessionRepository requires IMSIM_DATABASE_URL.")
        connect_args: dict[str, Any] = {}
        if config.database_url.startswith("sqlite"):
            connect_args["check_same_thread"] = False
        self._engine = create_engine(
            config.database_url,
            future=True,
            pool_pre_ping=True,
            connect_args=connect_args,
        )
        self._initialize_schema()
        self._session_factory = sessionmaker(self._engine, expire_on_commit=False)
        # SQLite allows one writer at a time, so this process serializes its own
        # writes rather than waiting on "database is locked". Other databases handle
        # concurrent sessions themselves; per-session locks are enough there.
        self._sqlite_lock = RLock() if self._engine.dialect.name == "sqlite" else None

    def _guard(self, session_id: str | None = None) -> AbstractContextManager:
        if self._sqlite_lock is not None:
            return self._sqlite_lock
        return self.session_lock(session_id) if session_id else nullcontext()

    def get_or_create(self, session_id: str) -> SimulationState:
        session_id = normalize_session_id(session_id)
        with self._guard(session_id), self._session_factory() as session:
            record = session.get(SessionStateRecord, session_id)
            if record is None:
                state = default_state()
                state.revision = 1
                session.add(
                    SessionStateRecord(
                        session_id=session_id,
                        state_json=state.to_dict(),
                        revision=state.revision,
                        updated_at=datetime.now(UTC),
                    )
                )
                try:
                    session.commit()
                    return state
                except IntegrityError:
                    session.rollback()
                    record = session.get(SessionStateRecord, session_id)
                    if record is None:
                        raise
            return self._state_from_record(record)

    def save(self, session_id: str, state: SimulationState) -> None:
        session_id = normalize_session_id(session_id)
        with self._guard(session_id), self._session_factory() as session:
            if state.revision <= 0:
                data = state.to_dict()
                data["revision"] = 1
                session.add(
                    SessionStateRecord(
                        session_id=session_id,
                        state_json=data,
                        revision=1,
                        updated_at=datetime.now(UTC),
                    )
                )
                try:
                    session.commit()
                except IntegrityError as exc:
                    session.rollback()
                    raise SessionConflictError(
                        f"Session {session_id} was created concurrently."
                    ) from exc
                state.revision = 1
                return
            next_revision = state.revision + 1
            data = state.to_dict()
            data["revision"] = next_revision
            result = session.execute(
                update(SessionStateRecord)
                .where(
                    SessionStateRecord.session_id == session_id,
                    SessionStateRecord.revision == state.revision,
                )
                .values(
                    state_json=data,
                    revision=next_revision,
                    updated_at=datetime.now(UTC),
                )
            )
            if result.rowcount != 1:
                session.rollback()
                raise SessionConflictError(
                    f"Session {session_id} changed from revision {state.revision}."
                )
            session.commit()
            state.revision = next_revision

    def pause_all(self) -> None:
        with self._guard(), self._session_factory() as session:
            # Lock the rows, so a day another worker saves meanwhile isn't overwritten.
            records = session.scalars(select(SessionStateRecord).with_for_update()).all()
            for record in records:
                state = self._state_from_record(record)
                if not state.is_initialized:
                    continue
                state.is_initialized = False
                state.revision += 1
                record.state_json = state.to_dict()
                record.revision = state.revision
                record.updated_at = datetime.now(UTC)
            session.commit()

    def _initialize_schema(self) -> None:
        lock_id = 1847349125
        with self._engine.begin() as connection:
            if self._engine.dialect.name == "postgresql":
                connection.execute(text("SELECT pg_advisory_lock(:lock_id)"), {"lock_id": lock_id})
            try:
                Base.metadata.create_all(connection)
                self._ensure_revision_column(connection)
            finally:
                if self._engine.dialect.name == "postgresql":
                    connection.execute(
                        text("SELECT pg_advisory_unlock(:lock_id)"),
                        {"lock_id": lock_id},
                    )

    def _ensure_revision_column(self, connection) -> None:
        inspector = inspect(connection)
        if "session_states" not in inspector.get_table_names():
            return
        columns = {column["name"] for column in inspector.get_columns("session_states")}
        if "revision" in columns:
            return
        connection.execute(
            text("ALTER TABLE session_states ADD COLUMN revision INTEGER NOT NULL DEFAULT 1")
        )

    def _state_from_record(self, record: SessionStateRecord) -> SimulationState:
        state = SimulationState.from_dict(record.state_json)
        state.revision = max(1, int(record.revision))
        return state


def create_session_repository(config: IMSimConfig) -> SessionRepository:
    if config.database_url:
        return DatabaseSessionRepository(config)
    return FileSessionRepository(config)
