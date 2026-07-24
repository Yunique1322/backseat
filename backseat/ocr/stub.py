"""Stub OCR engine — for pipeline testing without a real OCR backend installed.

Returns preset text (constructor arg, or the ``BACKSEAT_STUB_OCR_TEXT`` env var)
instead of reading the image. Lets the full capture -> PII -> LLM loop be
exercised end-to-end on a machine without PaddlePaddle/Surya.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from backseat.ocr.base import OCREngine, OCRResult

if TYPE_CHECKING:  # pragma: no cover
    from PIL import Image


class StubOCREngine(OCREngine):
    name = "stub"

    def __init__(self, text: str | None = None) -> None:
        self._text = text if text is not None else os.environ.get("BACKSEAT_STUB_OCR_TEXT", "")

    def extract(self, image: "Image.Image") -> OCRResult:  # noqa: ARG002
        return OCRResult(text=self._text, engine=self.name, meta={"stub": True})
