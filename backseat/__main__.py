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
    parser.add_argument("--host", default="127.0.0.1", help="Web UI host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Web UI port (default: 8765).")
    parser.add_argument("--no-browser", action="store_true", help="Don't auto-open the browser.")
    parser.add_argument("--no-hotkeys", action="store_true",
                        help="Web mode: don't also register global hotkeys.")
    args = parser.parse_args()

    cfg = Config.load(args.config)

    if args.web:
        from backseat.web.server import run_web
        run_web(
            cfg,
            host=args.host,
            port=args.port,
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


if __name__ == "__main__":
    raise SystemExit(main())
