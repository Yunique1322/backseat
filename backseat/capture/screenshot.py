"""Instant screenshot capture via mss.

Captures a full monitor (or a region) and returns a PIL image. Raw screenshots
are saved to the session store on disk and are **never** transmitted.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from PIL import Image


class ScreenCapture:
    """Grabs screenshots. Backends (mss, Pillow) are imported lazily."""

    def __init__(self, monitor: int = 1, region: list[int] | None = None) -> None:
        self.monitor = monitor
        self.region = region  # [x, y, width, height] or None for full monitor

    def capture(self) -> "Image.Image":
        """Capture the configured monitor/region and return a PIL RGB image."""
        try:
            import mss
            from PIL import Image
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "mss and Pillow are required for screenshots. "
                "Install with `pip install mss Pillow`."
            ) from exc

        with mss.mss() as sct:
            if self.region:
                x, y, w, h = self.region
                grab_area = {"left": x, "top": y, "width": w, "height": h}
            else:
                # mss.monitors[0] is the virtual all-in-one; real monitors start at 1.
                idx = self.monitor if self.monitor < len(sct.monitors) else 0
                grab_area = sct.monitors[idx]
            raw = sct.grab(grab_area)
            return Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

    @staticmethod
    def save(image: "Image.Image", path: str | Path) -> Path:
        """Save an image to ``path`` (parent dirs created)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        image.save(p)
        return p
