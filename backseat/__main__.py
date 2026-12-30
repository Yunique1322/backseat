"""Entry point: ``python -m backseat`` / ``backseat``.

Default is the console (hotkey) mode. Pass ``--web`` for the local web UI.
"""

from __future__ import annotations

import argparse

from backseat.config import Config


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="backseat",
        description="Backseat - AI co-pilot for authorized offensive security engagements (Red Team Edition).",
    )
    parser.add_argument("-c", "--config", default="config.yaml",
                        help="Path to config YAML (default: config.yaml, falls back to built-in defaults).")
    parser.add_argument("-t", "--target", default=None,
                        help="Optional engagement target label recorded in the session.")
    parser.add_argument("--web", action="store_true",
                        help="Launch the local web UI instead of console/hotkey mode.")
    parser.add_argument("--admin", action="store_true",
                        help="Launch the control panel (users, API keys, settings, storage).")
    parser.add_argument("--host", default="127.0.0.1", help="Web UI host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=None,
                        help="Web UI port (default: 8765, or 8501 for --admin).")
    parser.add_argument("--no-browser", action="store_true", help="Don't auto-open the browser.")
    parser.add_argument("--no-hotkeys", action="store_true",
                        help="Web mode: don't also register global hotkeys.")
    args = parser.parse_args()

    if args.admin:
        return _run_admin(args.config, args.host, args.port or 8501, not args.no_browser)

    cfg = Config.load(args.config)

    if args.web:
        from backseat.web.server import run_web
        run_web(
            cfg,
            host=args.host,
            port=args.port or 8765,
            target=args.target,
            open_browser=not args.no_browser,
            with_hotkeys=not args.no_hotkeys,
        )
        return 0

    # Console / hotkey mode.
    from backseat.app import Application

    app = Application(cfg)
    try:
        app.start(target=args.target)
    except KeyboardInterrupt:
        app.shutdown()
    return 0


def _run_admin(config: str, host: str, port: int, open_browser: bool) -> int:
    """Run the Streamlit control panel until it is stopped."""
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("streamlit") is None:
        print('The control panel needs Streamlit. Install it with: pip install -e ".[admin]"')
        return 1
    config_path = Path(config).resolve()
    panel = Path(__file__).parent / "admin" / "panel.py"
    print(f"\nBackseat control panel: http://{host}:{port}  (Ctrl+C to stop)\n")
    try:
        return subprocess.call(
            [sys.executable, "-m", "streamlit", "run", str(panel),
             "--server.address", host, "--server.port", str(port),
             "--server.headless", str(not open_browser).lower(),
             "--server.showEmailPrompt", "false", "--server.fileWatcherType", "none",
             "--browser.gatherUsageStats", "false", "--client.toolbarMode", "minimal"],
            env={**os.environ, "BACKSEAT_CONFIG": str(config_path)}, cwd=config_path.parent,
        )
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
