"""Surya OCR engine (CPU-capable fallback).

Used when no suitable GPU is present. Lower throughput than PaddleOCR-VL but the
pipeline stays fully functional. Backend imported lazily; the Surya API has
changed across releases, so :meth:`extract` tries the modern predictor classes
and falls back to the legacy ``run_ocr`` helper.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from backseat.ocr.base import OCREngine, OCRResult
from backseat.utils.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from PIL import Image

log = get_logger("ocr.surya")


class SuryaEngine(OCREngine):
    name = "surya"

    def __init__(self, langs: list[str] | None = None, **kwargs: Any) -> None:
        self.langs = langs or ["en"]
        self._rec = None
        self._det = None
        self._legacy = None

    @classmethod
    def is_available(cls) -> bool:
        try:
            import surya  # noqa: F401
            return True
        except Exception:
            return False

    def _ensure_loaded(self):
        if self._rec is not None or self._legacy is not None:
            return
        # Modern predictor API (surya >= 0.6).
        try:
            from surya.recognition import RecognitionPredictor
            from surya.detection import DetectionPredictor

            self._rec = RecognitionPredictor()
            self._det = DetectionPredictor()
            log.info("Surya loaded (predictor API)")
            return
        except Exception:
            pass
        # Legacy helper API.
        try:
            from surya.ocr import run_ocr  # type: ignore

            self._legacy = run_ocr
            log.info("Surya loaded (legacy run_ocr API)")
            return
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "surya-ocr is not installed. Install the OCR extra: "
                'pip install -e ".[ocr]"'
            ) from exc

    def extract(self, image: "Image.Image") -> OCRResult:
        self._ensure_loaded()
        img = image.convert("RGB")

        if self._rec is not None:
            predictions = self._rec([img], det_predictor=self._det)
            text = _parse_surya_predictions(predictions)
        else:  # legacy
            predictions = self._legacy([img], [self.langs], self._det, self._rec)  # type: ignore
            text = _parse_surya_predictions(predictions)

        return OCRResult(text=text, engine=self.name, meta={"langs": self.langs})


def _parse_surya_predictions(predictions: Any) -> str:
    lines: list[str] = []
    seq = predictions if isinstance(predictions, (list, tuple)) else [predictions]
    for page in seq:
        text_lines = getattr(page, "text_lines", None)
        if text_lines is None and isinstance(page, dict):
            text_lines = page.get("text_lines")
        for tl in text_lines or []:
            txt = getattr(tl, "text", None)
            if txt is None and isinstance(tl, dict):
                txt = tl.get("text")
            if txt:
                lines.append(str(txt))
    return "\n".join(lines).strip()
