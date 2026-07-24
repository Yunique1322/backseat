"""Session sequence store.

Persists an engagement to disk under ``<sessions_dir>/<session_id>/``:

    session.json          full structured log (captures, annotations, responses,
                          token map, rolling summary) — the single source of truth
    screenshots/NNNN.png  raw screenshots, kept in full and in order

Raw screenshots and the token map (real values) never leave the machine.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from backseat.session.models import (
    Annotation,
    Capture,
    LLMResponseRecord,
    Session,
    utc_now_iso,
)
from backseat.utils.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from PIL import Image

log = get_logger("session.store")


class SessionStore:
    """Manages one on-disk engagement session."""

    def __init__(self, sessions_dir: str | Path = "data/sessions") -> None:
        self.sessions_dir = Path(sessions_dir)
        self.session: Session | None = None

    # -- lifecycle --------------------------------------------------------
    def start(self, target: str | None = None, session_id: str | None = None) -> Session:
        sid = session_id or datetime.now().strftime("%Y%m%d-%H%M%S")
        self.session = Session(session_id=sid, started_at=utc_now_iso(), target=target)
        self.screenshots_dir.mkdir(parents=True, exist_ok=True)
        self.save()
        log.info("Started session %s (dir=%s)", sid, self.session_dir)
        return self.session

    def load(self, session_id: str) -> Session:
        path = self.sessions_dir / session_id / "session.json"
        with path.open("r", encoding="utf-8") as fh:
            self.session = Session.from_dict(json.load(fh))
        log.info("Loaded session %s", session_id)
        return self.session

    def save(self) -> None:
        if self.session is None:
            raise RuntimeError("No active session to save.")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.log_path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(self.session.to_dict(), fh, indent=2, ensure_ascii=False)
        tmp.replace(self.log_path)  # atomic-ish write

    # -- paths ------------------------------------------------------------
    @property
    def session_dir(self) -> Path:
        assert self.session is not None, "No active session"
        return self.sessions_dir / self.session.session_id

    @property
    def screenshots_dir(self) -> Path:
        return self.session_dir / "screenshots"

    @property
    def log_path(self) -> Path:
        return self.session_dir / "session.json"

    # -- mutations --------------------------------------------------------
    def add_capture(
        self,
        image: "Image.Image | None",
        raw_ocr_text: str,
        tokenized_text: str,
        ocr_engine: str = "",
        dark_inverted: bool = False,
    ) -> Capture:
        """Save a screenshot and append a capture record; returns the Capture."""
        assert self.session is not None, "No active session"
        index = self.session.next_capture_index
        screenshot_path = ""
        if image is not None:
            self.screenshots_dir.mkdir(parents=True, exist_ok=True)
            path = self.screenshots_dir / f"{index:04d}.png"
            image.save(path)
            screenshot_path = str(path)
        cap = Capture(
            index=index,
            timestamp=utc_now_iso(),
            screenshot_path=screenshot_path,
            raw_ocr_text=raw_ocr_text,
            tokenized_text=tokenized_text,
            ocr_engine=ocr_engine,
            dark_inverted=dark_inverted,
        )
        self.session.captures.append(cap)
        return cap

    def add_annotation(self, capture_index: int, transcript: str) -> Annotation:
        assert self.session is not None, "No active session"
        ann = Annotation(
            id=self.session.next_annotation_id,
            timestamp=utc_now_iso(),
            capture_index=capture_index,
            transcript=transcript,
        )
        self.session.annotations.append(ann)
        return ann

    def add_response(
        self, capture_index: int, text: str, provider: str = "", model: str = ""
    ) -> LLMResponseRecord:
        assert self.session is not None, "No active session"
        rec = LLMResponseRecord(
            capture_index=capture_index,
            timestamp=utc_now_iso(),
            text=text,
            provider=provider,
            model=model,
        )
        self.session.responses.append(rec)
        return rec

    def update_token_map(self, token_map: dict[str, str]) -> None:
        assert self.session is not None, "No active session"
        self.session.token_map.update(token_map)

    def set_rolling_summary(self, summary: str) -> None:
        assert self.session is not None, "No active session"
        self.session.rolling_summary = summary

    def mark_spoken(self, capture_index: int) -> None:
        assert self.session is not None, "No active session"
        rec = self.session.response_for(capture_index)
        if rec is not None:
            rec.spoken = True
