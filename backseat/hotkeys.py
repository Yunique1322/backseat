"""Global hotkey listener (pynput).

Binds the three (plus report) configured hotkeys to callbacks. Works across all
foreground apps. Callbacks are wrapped so an exception never kills the listener.
"""

from __future__ import annotations

from typing import Callable

from backseat.utils.logging import get_logger

log = get_logger("hotkeys")


class HotkeyListener:
    def __init__(self, bindings: dict[str, Callable[[], None]]) -> None:
        # bindings: {"<ctrl>+<alt>+1": callback, ...}
        self.bindings = bindings
        self._listener = None

    def _wrap(self, name: str, fn: Callable[[], None]) -> Callable[[], None]:
        def _safe() -> None:
            try:
                fn()
            except Exception as exc:  # never let a hotkey crash the listener
                log.exception("Hotkey %s handler failed: %s", name, exc)
        return _safe

    def start(self) -> None:
        try:
            from pynput import keyboard
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "pynput is required for global hotkeys. Install with `pip install pynput`."
            ) from exc

        mapping = {hk: self._wrap(hk, cb) for hk, cb in self.bindings.items()}
        self._listener = keyboard.GlobalHotKeys(mapping)
        self._listener.start()
        log.info("Hotkeys active: %s", ", ".join(self.bindings))

    def join(self) -> None:
        if self._listener is not None:
            self._listener.join()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
