from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

import pytest

import imsim.config as config_module
from imsim.app import create_app
from imsim.callbacks import _triggered_click_count
from imsim.config import IMSimConfig
from imsim.models import SimulationState
from imsim.repository import (
    DatabaseSessionRepository,
    FileSessionRepository,
    InvalidSessionIdError,
    SessionConflictError,
    SessionRepository,
    create_session_repository,
)
from imsim.services.training import build_level_state


def test_session_repository_requires_storage_methods():
    class PartialRepository(SessionRepository):
        def get_or_create(self, session_id):
            raise NotImplementedError

    with pytest.raises(TypeError, match="pause_all"):
        PartialRepository()


def test_repositories_share_the_session_repository_base(test_config):
    repo = create_session_repository(test_config)

    assert isinstance(repo, FileSessionRepository)
    assert isinstance(repo, SessionRepository)
    assert issubclass(DatabaseSessionRepository, SessionRepository)


def test_repository_persists_state(test_config):
    repo = FileSessionRepository(test_config)
    state = SimulationState()
    state.day = 42
    repo.save("abc", state)

    loaded = repo.get_or_create("abc")

    assert loaded.day == 42
    assert repo.path_for("abc").exists()


def test_file_repository_rejects_invalid_session_id(test_config):
    repo = FileSessionRepository(test_config)

    with pytest.raises(InvalidSessionIdError):
        repo.get_or_create("../escape")


def test_file_repository_refreshes_from_disk_between_instances(test_config):
    repo_one = FileSessionRepository(test_config)
    repo_two = FileSessionRepository(test_config)

    initial = repo_one.get_or_create("shared-session")
    assert initial.day == 1

    updated = repo_two.get_or_create("shared-session")
    updated.day = 19
    repo_two.save("shared-session", updated)

    refreshed = repo_one.get_or_create("shared-session")

    assert refreshed.day == 19


def test_file_repository_pause_all_scans_disk(test_config):
    repo_one = FileSessionRepository(test_config)
    repo_two = FileSessionRepository(test_config)

    alpha = repo_one.get_or_create("alpha")
    alpha.is_initialized = True
    repo_one.save("alpha", alpha)

    beta = repo_two.get_or_create("beta")
    beta.is_initialized = True
    repo_two.save("beta", beta)

    repo_one.pause_all()

    assert repo_two.get_or_create("alpha").is_initialized is False
    assert repo_two.get_or_create("beta").is_initialized is False


def test_file_repository_rejects_stale_save(test_config):
    repo_one = FileSessionRepository(test_config)
    repo_two = FileSessionRepository(test_config)

    state_one = repo_one.get_or_create("shared")
    state_two = repo_two.get_or_create("shared")

    state_one.day = 9
    repo_one.save("shared", state_one)

    state_two.day = 11
    with pytest.raises(SessionConflictError):
        repo_two.save("shared", state_two)


def test_file_repository_retries_transient_replace_denial(test_config, monkeypatch):
    repo = FileSessionRepository(test_config)
    original_replace = os.replace
    attempts = 0

    def flaky_replace(source, target):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("temporarily locked")
        original_replace(source, target)

    monkeypatch.setattr(os, "replace", flaky_replace)

    state = SimulationState()
    state.day = 12
    repo.save("flaky", state)

    assert attempts == 2
    assert repo.get_or_create("flaky").day == 12


def test_file_repository_saves_to_other_sessions_while_one_is_writing(test_config, monkeypatch):
    """A slow write for one session must not hold up another session's save."""
    repo = FileSessionRepository(test_config)
    alpha = repo.get_or_create("alpha")
    beta = repo.get_or_create("beta")
    alpha_writing = threading.Event()
    release_alpha = threading.Event()
    original_write = FileSessionRepository._write_path

    def slow_alpha_write(self, path, data):
        if path.stem == "alpha":
            alpha_writing.set()
            assert release_alpha.wait(10)
        original_write(self, path, data)

    monkeypatch.setattr(FileSessionRepository, "_write_path", slow_alpha_write)
    alpha_thread = threading.Thread(target=repo.save, args=("alpha", alpha))
    alpha_thread.start()
    try:
        assert alpha_writing.wait(5)
        beta.day = 7
        beta_thread = threading.Thread(target=repo.save, args=("beta", beta))
        beta_thread.start()
        beta_thread.join(timeout=5)
        assert not beta_thread.is_alive()
    finally:
        release_alpha.set()
        alpha_thread.join(timeout=5)
    assert repo.get_or_create("beta").day == 7
    assert repo.get_or_create("alpha").revision == 2


def test_file_repository_checks_revision_when_it_is_not_first_in_the_file(test_config):
    """Session files written in another key order still get the revision check."""
    repo = FileSessionRepository(test_config)
    state = repo.get_or_create("reordered")
    path = repo.path_for("reordered")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["revision"] = 5
    reordered = {key: value for key, value in data.items() if key != "revision"}
    reordered["revision"] = 5
    path.write_text(json.dumps(reordered), encoding="utf-8")

    with pytest.raises(SessionConflictError):
        repo.save("reordered", state)
    state.revision = 5
    repo.save("reordered", state)
    assert repo.get_or_create("reordered").revision == 6


def test_database_repository_persists_state(tmp_path):
    repo_root = Path.cwd()
    config = IMSimConfig(
        repo_root=repo_root,
        assets_dir=repo_root / "assets",
        session_dir=tmp_path / "sessions",
        examples_dir=repo_root / "examples",
        database_url=f"sqlite+pysqlite:///{tmp_path / 'imsim.db'}",
        github_url="https://example.com/imsim",
        admin_token=None,
        allow_dev_shutdown=False,
        shutdown_url=None,
        host="127.0.0.1",
        port=8050,
        debug=False,
    )
    repo = DatabaseSessionRepository(config)
    state = SimulationState()
    state.day = 17
    repo.save("db-session", state)

    loaded = repo.get_or_create("db-session")

    assert loaded.day == 17


def test_database_repository_rejects_stale_save(tmp_path):
    repo_root = Path.cwd()
    config = IMSimConfig(
        repo_root=repo_root,
        assets_dir=repo_root / "assets",
        session_dir=tmp_path / "sessions",
        examples_dir=repo_root / "examples",
        database_url=f"sqlite+pysqlite:///{tmp_path / 'imsim.db'}",
        github_url="https://example.com/imsim",
        admin_token=None,
        allow_dev_shutdown=False,
        shutdown_url=None,
        host="127.0.0.1",
        port=8050,
        debug=False,
    )
    repo_one = DatabaseSessionRepository(config)
    repo_two = DatabaseSessionRepository(config)

    state_one = repo_one.get_or_create("db-shared")
    state_two = repo_two.get_or_create("db-shared")

    state_one.day = 5
    repo_one.save("db-shared", state_one)

    state_two.day = 8
    with pytest.raises(SessionConflictError):
        repo_two.save("db-shared", state_two)


def test_database_repository_accepts_replacement_state_with_carried_revision(tmp_path):
    repo_root = Path.cwd()
    config = IMSimConfig(
        repo_root=repo_root,
        assets_dir=repo_root / "assets",
        session_dir=tmp_path / "sessions",
        examples_dir=repo_root / "examples",
        database_url=f"sqlite+pysqlite:///{tmp_path / 'imsim.db'}",
        github_url="https://example.com/imsim",
        admin_token=None,
        allow_dev_shutdown=False,
        shutdown_url=None,
        host="127.0.0.1",
        port=8050,
        debug=False,
    )
    repo = DatabaseSessionRepository(config)
    current = repo.get_or_create("db-level")

    next_state = build_level_state("level-1", current.training)
    next_state.revision = current.revision
    repo.save("db-level", next_state)

    loaded = repo.get_or_create("db-level")

    assert loaded.training.current_view == "lesson"
    assert loaded.training.active_level_id == "level-1"


def test_repository_factory_prefers_database(tmp_path):
    repo_root = Path.cwd()
    config = IMSimConfig(
        repo_root=repo_root,
        assets_dir=repo_root / "assets",
        session_dir=tmp_path / "sessions",
        examples_dir=repo_root / "examples",
        database_url=f"sqlite+pysqlite:///{tmp_path / 'imsim.db'}",
        github_url="https://example.com/imsim",
        admin_token=None,
        allow_dev_shutdown=False,
        shutdown_url=None,
        host="127.0.0.1",
        port=8050,
        debug=False,
    )

    assert isinstance(create_session_repository(config), DatabaseSessionRepository)


def test_dash_layout_and_admin_status(client):
    index = client.get("/")
    assert index.status_code == 200
    index_payload = index.get_data(as_text=True)
    assert 'name="viewport"' in index_payload
    assert "width=device-width, initial-scale=1, viewport-fit=cover" in index_payload
    response = client.get("/_dash-layout")
    assert response.status_code == 200
    payload = response.get_data(as_text=True)
    assert "IMSim Academy" in payload
    assert "academy-simulator-button" in payload
    assert "academy-level-18-button" in payload
    assert "academy-level-19-button" in payload
    assert "reference-modal" in payload
    assert "academy-reference-button" in payload
    assert "experience-reference-button" in payload
    assert "next-lesson-button" in payload
    assert "view-scroll-store" in payload
    assert "review-cycle-override-input" in payload
    assert "review-cycle-override-indicator" in payload
    assert '"disabled":true' in payload
    health = client.get("/health")
    assert health.status_code == 200
    assert health.get_json() == {"status": "ok"}
    status = client.get("/api/admin/shutdown_status")
    assert status.status_code == 403


def test_custom_order_button_matches_the_other_secondary_actions(client):
    # Issue #105: lessons 10 and 18 showed Custom Order in the pale "light" style.
    layout = client.get("/_dash-layout").get_json()

    def find(node, component_id):
        if isinstance(node, dict):
            props = node.get("props", {})
            if props.get("id") == component_id:
                return props
            return find(props.get("children"), component_id)
        if isinstance(node, list):
            for child in node:
                found = find(child, component_id)
                if found:
                    return found
        return None

    custom = find(layout, "place-custom-order-button")
    overview = find(layout, "po-overview-button")
    assert "button-secondary" in custom["className"]
    assert custom["className"] == overview["className"]


def test_index_page_has_language_description_and_main_landmark(client):
    index = client.get("/").get_data(as_text=True)
    assert '<html lang="en">' in index
    assert '<meta name="description"' in index
    assert 'rel="preconnect" href="https://fonts.gstatic.com" crossorigin' in index
    assert "fonts.googleapis.com/css2?family=IBM+Plex+Sans" in index
    layout = client.get("/_dash-layout").get_data(as_text=True)
    assert '"tag":"main"' in layout
    # The academy progress ships with the page so the lesson cards don't shift.
    assert "academy-progress-ring" in layout


def test_static_files_get_long_cache_lifetimes(client):
    versioned = client.get("/assets/imsim.css?m=1")
    assert versioned.headers["Cache-Control"] == "public, max-age=31536000, immutable"
    unversioned = client.get("/assets/imsim.css")
    assert unversioned.headers["Cache-Control"] == "no-cache"
    plotly = client.get("/_dash-component-suites/plotly/package_data/plotly.min.js")
    assert plotly.status_code == 200
    assert plotly.headers["Cache-Control"] == "public, max-age=86400"
    assert client.get("/_dash-layout").headers.get("Cache-Control") != "public, max-age=86400"


def test_pause_session_endpoint_stops_active_session(dash_app, client):
    repository = dash_app.server.extensions["imsim_repository"]
    state = build_level_state("level-1")
    state.is_initialized = True
    repository.save("pause-me", state)

    response = client.post("/api/session/pause", json={"uuid": "pause-me"})

    assert response.status_code == 200
    assert response.get_json() == {"ok": True, "paused": True}
    loaded = repository.get_or_create("pause-me")
    assert loaded.is_initialized is False
    assert loaded.training.current_view == "lesson"


def test_pause_session_endpoint_rejects_invalid_session_id(client):
    response = client.post("/api/session/pause", json={"uuid": "../escape"})

    assert response.status_code == 400
    assert response.get_json() == {"ok": False, "reason": "invalid_session"}


def test_shutdown_endpoint_disabled_by_default(client):
    response = client.post("/shutdown")
    assert response.status_code == 404


def test_admin_endpoints_disabled_without_token_or_dev_shutdown(client):
    schedule = client.post("/api/admin/schedule_shutdown", json={"minutes": 5})
    cancel = client.post("/api/admin/cancel_shutdown")
    status = client.get("/api/admin/shutdown_status")

    assert schedule.status_code == 403
    assert cancel.status_code == 403
    assert status.status_code == 403


def test_triggered_click_count_ignores_recreated_buttons():
    click_map = {
        "academy-level-1-button": 0,
        "academy-reset-progress-button": None,
        "return-to-menu-button": 2,
    }

    assert _triggered_click_count("academy-level-1-button", click_map) == 0
    assert _triggered_click_count("academy-reset-progress-button", click_map) == 0
    assert _triggered_click_count("return-to-menu-button", click_map) == 2
    assert _triggered_click_count(None, click_map) == 0


def test_admin_token_is_enforced(tmp_path):
    repo_root = Path.cwd()
    app = create_app(
        IMSimConfig(
            repo_root=repo_root,
            assets_dir=repo_root / "assets",
            session_dir=tmp_path / "sessions",
            examples_dir=repo_root / "examples",
            database_url=None,
            github_url="https://example.com/imsim",
            admin_token="secret",
            allow_dev_shutdown=False,
            shutdown_url=None,
            host="127.0.0.1",
            port=8050,
            debug=False,
        )
    )
    client = app.server.test_client()
    assert client.post("/api/admin/schedule_shutdown", json={"minutes": 5}).status_code == 401
    assert client.get("/api/admin/shutdown_status").status_code == 401
    ok = client.post(
        "/api/admin/schedule_shutdown",
        json={"minutes": 5, "message": "Patch window"},
        headers={"X-IMSIM-ADMIN-TOKEN": "secret"},
    )
    assert ok.status_code == 200
    payload = ok.get_json()
    assert payload["active"] is True
    status = client.get(
        "/api/admin/shutdown_status",
        headers={"X-IMSIM-ADMIN-TOKEN": "secret"},
    )
    assert status.status_code == 200
    assert status.headers["Cache-Control"] == "no-store"


def test_dev_shutdown_mode_allows_admin_api_without_token(tmp_path):
    repo_root = Path.cwd()
    app = create_app(
        IMSimConfig(
            repo_root=repo_root,
            assets_dir=repo_root / "assets",
            session_dir=tmp_path / "sessions",
            examples_dir=repo_root / "examples",
            database_url=None,
            github_url="https://example.com/imsim",
            admin_token=None,
            allow_dev_shutdown=True,
            shutdown_url=None,
            host="127.0.0.1",
            port=8050,
            debug=False,
        )
    )
    client = app.server.test_client()

    schedule = client.post("/api/admin/schedule_shutdown", json={"minutes": 1})
    cancel = client.post("/api/admin/cancel_shutdown")

    assert schedule.status_code == 200
    assert cancel.status_code == 200


def test_config_from_env_uses_checkout_root(monkeypatch, tmp_path):
    repo_root = tmp_path / "repo"
    package_dir = repo_root / "src" / "imsim"
    package_dir.mkdir(parents=True)
    (repo_root / "pyproject.toml").write_text("[project]\nname = 'imsim'\n", encoding="utf-8")
    (repo_root / "assets").mkdir()
    (repo_root / "examples").mkdir()
    fake_file = package_dir / "config.py"
    fake_file.write_text("# test fixture\n", encoding="utf-8")

    monkeypatch.setattr(config_module, "__file__", str(fake_file))
    monkeypatch.delenv("IMSIM_DATA_DIR", raising=False)
    monkeypatch.delenv("IMSIM_DATABASE_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    config = IMSimConfig.from_env()

    assert config.repo_root == repo_root
    assert config.assets_dir == repo_root / "assets"
    assert config.examples_dir == repo_root / "examples"
    assert config.session_dir == repo_root / "var" / "sessions"
    assert config.database_url is None


def test_config_from_env_uses_installed_distribution_root(monkeypatch, tmp_path):
    site_packages = (
        tmp_path
        / "venv"
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    package_dir = site_packages / "imsim"
    package_dir.mkdir(parents=True)
    (site_packages / "assets").mkdir()
    (site_packages / "examples").mkdir()
    fake_file = package_dir / "config.py"
    fake_file.write_text("# installed package fixture\n", encoding="utf-8")

    monkeypatch.setattr(config_module, "__file__", str(fake_file))
    monkeypatch.delenv("IMSIM_DATA_DIR", raising=False)
    monkeypatch.delenv("IMSIM_DATABASE_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    config = IMSimConfig.from_env()

    assert config.repo_root == site_packages
    assert config.assets_dir == site_packages / "assets"
    assert config.examples_dir == site_packages / "examples"
    assert config.session_dir == site_packages / "var" / "sessions"
    assert config.database_url is None


def test_config_from_env_reads_database_url(monkeypatch, tmp_path):
    repo_root = tmp_path / "repo"
    package_dir = repo_root / "src" / "imsim"
    package_dir.mkdir(parents=True)
    (repo_root / "pyproject.toml").write_text("[project]\nname = 'imsim'\n", encoding="utf-8")
    (repo_root / "assets").mkdir()
    (repo_root / "examples").mkdir()
    fake_file = package_dir / "config.py"
    fake_file.write_text("# test fixture\n", encoding="utf-8")

    monkeypatch.setattr(config_module, "__file__", str(fake_file))
    monkeypatch.setenv("IMSIM_DATABASE_URL", "sqlite+pysqlite:///imsim.db")

    config = IMSimConfig.from_env()

    assert config.database_url == "sqlite+pysqlite:///imsim.db"


def test_config_from_env_loads_repo_dotenv_without_overriding_process_env(monkeypatch, tmp_path):
    repo_root = tmp_path / "repo"
    package_dir = repo_root / "src" / "imsim"
    package_dir.mkdir(parents=True)
    (repo_root / "pyproject.toml").write_text("[project]\nname = 'imsim'\n", encoding="utf-8")
    (repo_root / "assets").mkdir()
    (repo_root / "examples").mkdir()
    (repo_root / ".env").write_text(
        "IMSIM_ADMIN_TOKEN=from-dotenv\nIMSIM_MAX_UPLOAD_BYTES=12345\n",
        encoding="utf-8",
    )
    fake_file = package_dir / "config.py"
    fake_file.write_text("# test fixture\n", encoding="utf-8")

    monkeypatch.setattr(config_module, "__file__", str(fake_file))
    monkeypatch.delenv("IMSIM_DATA_DIR", raising=False)
    monkeypatch.delenv("IMSIM_DATABASE_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("IMSIM_ADMIN_TOKEN", raising=False)

    config = IMSimConfig.from_env()

    assert config.admin_token == "from-dotenv"
    assert config.max_upload_bytes == 12345


def test_config_from_env_reads_platform_host_and_port_fallbacks(monkeypatch, tmp_path):
    repo_root = tmp_path / "repo"
    package_dir = repo_root / "src" / "imsim"
    package_dir.mkdir(parents=True)
    (repo_root / "pyproject.toml").write_text("[project]\nname = 'imsim'\n", encoding="utf-8")
    (repo_root / "assets").mkdir()
    (repo_root / "examples").mkdir()
    fake_file = package_dir / "config.py"
    fake_file.write_text("# test fixture\n", encoding="utf-8")

    monkeypatch.setattr(config_module, "__file__", str(fake_file))
    monkeypatch.delenv("IMSIM_HOST", raising=False)
    monkeypatch.delenv("IMSIM_PORT", raising=False)
    monkeypatch.setenv("HOST", "0.0.0.0")
    monkeypatch.setenv("PORT", "10000")

    config = IMSimConfig.from_env()

    assert config.host == "0.0.0.0"
    assert config.port == 10000


def test_responses_include_security_headers(client):
    response = client.get("/health")

    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    assert response.headers["Permissions-Policy"] == "camera=(), geolocation=(), microphone=()"
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]


def test_session_lock_is_shared_per_session(test_config):
    repository = FileSessionRepository(test_config)

    assert repository.session_lock("alpha") is repository.session_lock("alpha")
    assert repository.session_lock("alpha") is not repository.session_lock("beta")
    with pytest.raises(InvalidSessionIdError):
        repository.session_lock("../bad")


def test_callback_session_lock_is_held_until_the_request_ends(test_config):
    import threading

    from imsim.callbacks.common import CallbackRegistrarContext, release_session_locks

    app = create_app(test_config)
    repository = app.server.extensions["imsim_repository"]
    ctx = CallbackRegistrarContext(app=app, repository=repository, maintenance=None)
    lock = repository.session_lock("locked-session")

    def free_from_another_thread() -> bool:
        result = []

        def probe():
            acquired = lock.acquire(blocking=False)
            if acquired:
                lock.release()
            result.append(acquired)

        thread = threading.Thread(target=probe)
        thread.start()
        thread.join()
        return result[0]

    with app.server.test_request_context("/_dash-update-component", method="POST"):
        ctx.require_session({"uuid": "locked-session"})
        assert not free_from_another_thread()
        release_session_locks()
        assert free_from_another_thread()


def test_component_bundles_are_served_before_the_first_page_render(dash_app):
    """create_app warms Dash's component bundle registry with private Dash methods.

    Under multi-worker Gunicorn, a bundle request can land on a worker that has not
    rendered the index page yet. Dash only registers bundle paths while rendering
    that page, so without the warm-up the request 404s. This fails if a Dash
    upgrade renames those methods or stops registering paths through them.
    """
    client = dash_app.server.test_client()
    for package in ("dash", "dash_ag_grid", "dash_bootstrap_components", "plotly"):
        paths = [
            path for path in dash_app.registered_paths.get(package, ()) if path.endswith(".js")
        ]
        assert paths, f"{package} has no registered bundles"
        response = client.get(f"/_dash-component-suites/{package}/{paths[0]}")
        assert response.status_code == 200, (package, paths[0], response.status_code)


def test_responses_are_compressed_for_clients_that_accept_it(dash_app):
    """The JavaScript bundles are most of the first page load; they go out compressed."""
    client = dash_app.server.test_client()
    bundle = next(
        path for path in dash_app.registered_paths["plotly"] if path.endswith("plotly.min.js")
    )
    url = f"/_dash-component-suites/plotly/{bundle}"
    compressed = client.get(url, headers={"Accept-Encoding": "gzip"})
    plain = client.get(url)

    assert compressed.headers.get("Content-Encoding") == "gzip"
    assert len(compressed.data) < len(plain.data) / 2
