"""OCR engine interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from PIL import Image


@dataclass
class OCRResult:
    """Text extracted from an image plus engine metadata."""

    text: str
    engine: str
    meta: dict[str, Any] = field(default_factory=dict)


class OCREngine(ABC):
    """Base class for local OCR engines."""

    #: short identifier, e.g. "paddleocr_vl" / "surya" / "stub"
    name: str = "base"

    @abstractmethod
    def extract(self, image: "Image.Image") -> OCRResult:
        """Extract text from a PIL image."""
        raise NotImplementedError

    @classmethod
    def is_available(cls) -> bool:
        """Whether this engine's backend can be imported in this environment."""
        return True
