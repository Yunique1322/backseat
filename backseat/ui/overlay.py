"""Silent text-panel overlay.

Surfaces the queued LLM response and annotation confirmations without speaking —
for shared spaces, calls, or when the operator just wants text. Kept
dependency-free and thread-safe: it prints to the console with a clear marker and
also appends to ``<data_dir>/overlay.txt`` so it can be tailed in a side pane.

(A real always-on-top GUI panel can replace this later; GUI toolkits aren't
thread-safe from the capture worker threads, so the default stays console-based.)
"""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path

from backseat.utils.logging import get_logger

log = get_logger("ui.overlay")


class Overlay:
    def __init__(self, data_dir: str | Path = "data") -> None:
        self._lock = threading.Lock()
        self._file = Path(data_dir) / "overlay.txt"

    def show(self, text: str) -> None:
        """Display an LLM response."""
        self._emit("RESPONSE", text)

    def note(self, text: str) -> None:
        """Display an annotation / status note."""
        self._emit("NOTE", text)

    def _emit(self, kind: str, text: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {kind}: {text}"
        with self._lock:
            print(f"\n── Backseat {line}\n", flush=True)
            try:
                self._file.parent.mkdir(parents=True, exist_ok=True)
                with self._file.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError as exc:  # pragma: no cover
                log.debug("Overlay file write failed: %s", exc)
