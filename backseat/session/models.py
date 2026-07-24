"""Data models for an engagement session.

A :class:`Session` is the single source of truth on disk. It holds every capture
(with its raw + tokenized OCR text), spoken annotations, LLM responses, the
session-wide PII token map, and the rolling engagement summary.

Serialization is plain JSON via :meth:`to_dict` / :meth:`from_dict` so the session
log is human-inspectable and portable.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    """ISO-8601 UTC timestamp (timezone-aware)."""
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Capture:
    """One HK-1 screenshot and everything derived from it."""

    index: int
    timestamp: str
    screenshot_path: str
    raw_ocr_text: str = ""       # LOCAL ONLY — never transmitted
    tokenized_text: str = ""     # PII-scrubbed; safe to send to a provider
    ocr_engine: str = ""
    dark_inverted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Capture":
        return cls(**{k: d.get(k) for k in cls.__dataclass_fields__ if k in d})


@dataclass
class Annotation:
    """A spoken note (HK-3), bound to the most recent capture at record time."""

    id: int
    timestamp: str
    capture_index: int           # the HK-1 capture this note is attached to
    transcript: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Annotation":
        return cls(**{k: d.get(k) for k in cls.__dataclass_fields__ if k in d})


@dataclass
class LLMResponseRecord:
    """The reasoning the LLM produced for a capture."""

    capture_index: int
    timestamp: str
    text: str
    provider: str = ""
    model: str = ""
    spoken: bool = False         # set true once read aloud via HK-2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LLMResponseRecord":
        return cls(**{k: d.get(k) for k in cls.__dataclass_fields__ if k in d})


@dataclass
class Session:
    """The complete record of one engagement."""

    session_id: str
    started_at: str = field(default_factory=utc_now_iso)
    target: str | None = None
    captures: list[Capture] = field(default_factory=list)
    annotations: list[Annotation] = field(default_factory=list)
    responses: list[LLMResponseRecord] = field(default_factory=list)
    # token -> real value, e.g. {"[IP_1]": "192.168.1.1"}. LOCAL ONLY.
    token_map: dict[str, str] = field(default_factory=dict)
    rolling_summary: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    # -- convenience ------------------------------------------------------
    @property
    def next_capture_index(self) -> int:
        return len(self.captures) + 1

    @property
    def next_annotation_id(self) -> int:
        return len(self.annotations) + 1

    @property
    def last_capture(self) -> Capture | None:
        return self.captures[-1] if self.captures else None

    def response_for(self, capture_index: int) -> LLMResponseRecord | None:
        for r in reversed(self.responses):
            if r.capture_index == capture_index:
                return r
        return None

    def annotations_for(self, capture_index: int) -> list[Annotation]:
        return [a for a in self.annotations if a.capture_index == capture_index]

    # -- serialization ----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "started_at": self.started_at,
            "target": self.target,
            "captures": [c.to_dict() for c in self.captures],
            "annotations": [a.to_dict() for a in self.annotations],
            "responses": [r.to_dict() for r in self.responses],
            "token_map": self.token_map,
            "rolling_summary": self.rolling_summary,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Session":
        return cls(
            session_id=d["session_id"],
            started_at=d.get("started_at", utc_now_iso()),
            target=d.get("target"),
            captures=[Capture.from_dict(c) for c in d.get("captures", [])],
            annotations=[Annotation.from_dict(a) for a in d.get("annotations", [])],
            responses=[LLMResponseRecord.from_dict(r) for r in d.get("responses", [])],
            token_map=d.get("token_map", {}),
            rolling_summary=d.get("rolling_summary", ""),
            meta=d.get("meta", {}),
        )
