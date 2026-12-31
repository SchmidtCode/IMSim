from __future__ import annotations

import os
import signal
import time

import dash
import dash_ag_grid as dag
import dash_bootstrap_components as dbc
from dash import html
from flask import Flask, abort, jsonify, request, send_from_directory

from .callbacks import register_callbacks
from .config import IMSimConfig
from .repository import InvalidSessionIdError, SessionConflictError, create_session_repository
from .services.maintenance import MaintenanceController
from .services.maintenance_state import MaintenanceStore
from .ui.layout import build_layout

GOOGLE_FONTS_URL = (
    "https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700"
    "&family=Space+Grotesk:wght@500;700&display=swap"
)

META_DESCRIPTION = (
    "IMSim is an inventory management training simulator. Practice replenishment "
    "decisions through guided lessons, then run your own items in a free-play simulator."
)

# Dash's default page with a language, and early connections to the stylesheet
# hosts so Bootstrap and the fonts don't wait on DNS and TLS after the HTML arrives.
INDEX_STRING = """<!DOCTYPE html>
<html lang="en">
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        <link rel="preconnect" href="https://cdn.jsdelivr.net">
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        {%css%}
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>"""

# Cache lifetimes for static responses that arrive without one. Dash already gives its
# fingerprinted bundles a year. Files under /assets/ carry a ?m=<mtime> query that changes
# whenever the file does, so they can be cached for a year too. Dash's lazily loaded
# chunks (Plotly, the async dcc bundles) have fixed URLs that only change content on a
# dependency upgrade, so they get a day and then revalidate with their ETag.
ASSET_CACHE_CONTROL = "public, max-age=31536000, immutable"
COMPONENT_SUITE_CACHE_CONTROL = "public, max-age=86400"


def _static_cache_control(path: str, has_version_query: bool) -> str | None:
    if "/_dash-component-suites/" in path:
        return COMPONENT_SUITE_CACHE_CONTROL
    if "/assets/" in path and has_version_query:
        return ASSET_CACHE_CONTROL
    return None


def create_app(config: IMSimConfig | None = None) -> dash.Dash:
    config = config or IMSimConfig.from_env()
    server = Flask(__name__)
    server.config["MAX_CONTENT_LENGTH"] = max(config.max_upload_bytes * 2, 1024 * 1024)
    server.config["IMSIM_MAX_UPLOAD_BYTES"] = config.max_upload_bytes
    repository = create_session_repository(config)
    maintenance = MaintenanceController(
        repository, config.allow_dev_shutdown, MaintenanceStore(config.maintenance_file)
    )
    maintenance.start_watchdog_once()

    app = dash.Dash(
        __name__,
        server=server,
        external_stylesheets=[dbc.themes.BOOTSTRAP, GOOGLE_FONTS_URL],
        meta_tags=[
            {
                "name": "viewport",
                "content": "width=device-width, initial-scale=1, viewport-fit=cover",
            },
            {"name": "description", "content": META_DESCRIPTION},
        ],
        index_string=INDEX_STRING,
        assets_folder=str(config.assets_dir),
        suppress_callback_exceptions=False,
        update_title="",
        # gzip responses (flask-compress via dash[compress]). Callback responses
        # shrink ~85% and the first page load's JavaScript bundles ~70%; Gunicorn
        # doesn't compress, and a reverse proxy may not either.
        compress=True,
    )
    app.title = "IMSim"
    app.layout = build_layout(config)
    # The inventory grid is created by a callback after a lesson or simulator opens.
    app.validation_layout = html.Div([app.layout, dag.AgGrid(id="inventory-table-grid")])

    server.extensions["imsim_config"] = config
    server.extensions["imsim_repository"] = repository
    server.extensions["imsim_maintenance"] = maintenance

    @server.get("/examples/sample-items.csv")
    def download_sample_items():
        return send_from_directory(config.examples_dir, "sample-items.csv", as_attachment=True)

    @server.after_request
    def apply_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Permissions-Policy",
            "camera=(), geolocation=(), microphone=()",
        )
        response.headers.setdefault(
            "Content-Security-Policy",
            "base-uri 'self'; frame-ancestors 'none'; object-src 'none'; form-action 'self'",
        )
        # Flask marks static files "no-cache"; Dash sends fingerprinted bundles with
        # their own max-age, which is kept.
        if (
            response.status_code in (200, 304)
            and response.headers.get("Cache-Control", "no-cache") == "no-cache"
        ):
            cache_control = _static_cache_control(request.path, "m" in request.args)
            if cache_control:
                response.headers["Cache-Control"] = cache_control
        return response

    def _authorized(req) -> bool:
        if config.admin_token:
            bearer = req.headers.get("Authorization") or ""
            if bearer.startswith("Bearer "):
                bearer = bearer.split(" ", 1)[1]
            header_token = req.headers.get("X-IMSIM-ADMIN-TOKEN") or bearer
            return header_token == config.admin_token
        return bool(config.allow_dev_shutdown)

    @server.post("/api/admin/schedule_shutdown")
    def api_schedule_shutdown():
        if not _authorized(request):
            return abort(401 if config.admin_token else 403)
        data = request.get_json(silent=True) or {}
        minutes = float(data.get("minutes", 0))
        message = str(data.get("message", "Maintenance"))
        maintenance.schedule_shutdown_in(minutes, message)
        return jsonify({"ok": True, "active": True, "minutes": minutes, "message": message})

    @server.post("/api/admin/cancel_shutdown")
    def api_cancel_shutdown():
        if not _authorized(request):
            return abort(401 if config.admin_token else 403)
        maintenance.cancel_shutdown()
        return jsonify({"ok": True, "active": False})

    @server.get("/api/admin/shutdown_status")
    def api_shutdown_status():
        if not _authorized(request):
            return abort(401 if config.admin_token else 403)
        state = maintenance.snapshot()
        remaining = max(0.0, state.at - time.time()) if state.active else None
        response = jsonify(
            {
                "active": state.active,
                "message": state.message,
                "seconds_remaining": None if remaining is None else int(remaining),
                "closing": state.closing,
            }
        )
        response.headers["Cache-Control"] = "no-store"
        return response

    @server.post("/api/session/pause")
    def api_pause_session():
        data = request.get_json(silent=True) or {}
        session_id = str(data.get("uuid") or data.get("session_id") or "").strip()
        if not session_id:
            return jsonify({"ok": False, "reason": "missing_session"}), 400

        try:
            session_lock = repository.session_lock(session_id)
        except InvalidSessionIdError:
            return jsonify({"ok": False, "reason": "invalid_session"}), 400
        for _ in range(3):
            with session_lock:
                try:
                    state = repository.get_or_create(session_id)
                except InvalidSessionIdError:
                    return jsonify({"ok": False, "reason": "invalid_session"}), 400
                if not state.is_initialized:
                    response = jsonify({"ok": True, "paused": False})
                    response.headers["Cache-Control"] = "no-store"
                    return response
                state.is_initialized = False
                try:
                    repository.save(session_id, state)
                except InvalidSessionIdError, SessionConflictError:
                    continue
            response = jsonify({"ok": True, "paused": True})
            response.headers["Cache-Control"] = "no-store"
            return response
        return jsonify({"ok": False, "reason": "session_conflict"}), 409

    @server.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @server.post("/shutdown")
    def shutdown():
        if not config.allow_dev_shutdown:
            return abort(404)
        maintenance.gentle_stop_all_sessions()
        func = request.environ.get("werkzeug.server.shutdown")
        if func is not None:
            func()
            return "Server shutting down..."
        os.kill(os.getpid(), signal.SIGTERM)
        return "Server shutting down..."

    register_callbacks(app, repository, maintenance)
    # Dash registers component bundle paths lazily while rendering index HTML.
    # In multi-worker Gunicorn, warm them up during startup so asset requests
    # don't land on a worker with an empty registry.
    app._generate_scripts_html()
    app._generate_css_dist_html()
    return app
