"""Flask backend for the Backseat local web UI.

Serves a single-page app and a small JSON API that calls the same
:class:`~backseat.app.Application` handlers as the global hotkeys. Runs on
localhost; the cloud-LLM path plus the light OCR/embedding fallbacks need no heavy
ML dependencies.
"""

from __future__ import annotations

import threading
import webbrowser

from backseat.app import Application
from backseat.config import Config
from backseat.utils.logging import get_logger
from backseat.web.page import INDEX_HTML

log = get_logger("web")


def create_app(application: Application):
    from flask import Flask, Response, abort, jsonify, request, send_file

    app = Flask(__name__)

    @app.get("/")
    def index():
        return Response(INDEX_HTML, mimetype="text/html")

    @app.get("/api/state")
    def state():
        return jsonify(application.state_dict())

    @app.get("/api/settings")
    def get_settings():
        return jsonify(application.settings_dict())

    @app.post("/api/settings")
    def post_settings():
        application.update_settings(request.get_json(force=True) or {})
        return jsonify(application.settings_dict())

    @app.post("/api/capture")
    def capture():
        application.trigger_capture()
        return jsonify({"ok": True})

    @app.post("/api/speak")
    def speak():
        application.trigger_speak()
        return jsonify({"ok": True})

    @app.post("/api/annotate")
    def annotate():
        data = request.get_json(silent=True) or {}
        text = (data.get("text") or "").strip()
        if text:
            ok = application.add_typed_annotation(text)
            return jsonify({"ok": ok, "mode": "typed"})
        application.trigger_record_annotation()
        return jsonify({"ok": True, "mode": "record"})

    @app.post("/api/report")
    def report():
        application.trigger_report()
        return jsonify({"ok": True})

    @app.get("/api/report/view")
    def report_view():
        p = application.latest_report()
        if not p:
            abort(404)
        mimetype = "text/html" if p.suffix == ".html" else "text/markdown"
        return send_file(p, mimetype=mimetype)

    @app.get("/api/screenshot/<int:index>")
    def screenshot(index: int):
        if application.session is None:
            abort(404)
        p = application.store.screenshots_dir / f"{index:04d}.png"
        if not p.exists():
            abort(404)
        return send_file(p, mimetype="image/png")

    return app


def run_web(
    cfg: Config,
    host: str = "127.0.0.1",
    port: int = 8765,
    target: str | None = None,
    open_browser: bool = True,
    with_hotkeys: bool = True,
) -> Application:
    try:
        import flask  # noqa: F401
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            'Flask is required for the web UI. Install with: pip install -e ".[web]"'
        ) from exc

    application = Application(cfg)
    application.begin(target=target, with_hotkeys=with_hotkeys)
    app = create_app(application)

    url = f"http://{host}:{port}"
    log.info("Backseat web UI on %s", url)
    print(f"\nBackseat web UI: {url}  (Ctrl+C to stop)\n")
    if open_browser:
        threading.Timer(1.0, lambda: _open(url)).start()
    _serve(app, host, port)
    return application


def _open(url: str) -> None:
    try:
        webbrowser.open(url)
    except Exception:  # pragma: no cover
        pass


def _serve(app, host: str, port: int) -> None:
    # Prefer waitress (production-grade, packages cleanly); fall back to Flask's server.
    try:
        from waitress import serve
        serve(app, host=host, port=port, threads=8)
    except Exception:
        app.run(host=host, port=port, threaded=True, debug=False, use_reloader=False)
