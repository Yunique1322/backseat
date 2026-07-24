"""Structured, timestamped local logging.

All logs stay on disk — they may contain OCR text and other engagement material,
so the log file lives under the (gitignored) data directory by default.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_CONFIGURED = False
_FMT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: str = "INFO",
    file: str | None = "backseat.log",
    data_dir: str | Path = "data",
) -> None:
    """Configure the root ``backseat`` logger with console + optional file handlers.

    Safe to call more than once; only the first call installs handlers.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    root = logging.getLogger("backseat")
    root.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    root.propagate = False

    formatter = logging.Formatter(_FMT, datefmt=_DATEFMT)

    console = logging.StreamHandler(stream=sys.stderr)
    console.setFormatter(formatter)
    root.addHandler(console)

    if file:
        log_path = Path(data_dir) / file
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            root.addHandler(file_handler)
        except OSError as exc:  # pragma: no cover - filesystem dependent
            root.warning("Could not open log file %s: %s", log_path, exc)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced child logger (``backseat.<name>``)."""
    return logging.getLogger(f"backseat.{name}")
