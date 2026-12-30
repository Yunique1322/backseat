"""PaddleOCR-VL OCR engine (default on GPU).

PaddleOCR-VL 1.6 is a compact (~0.9B) VLM-based OCR model, ~2-3 GB VRAM, tuned
for screen-captured content. The backend is imported lazily so the rest of
Backseat runs without PaddlePaddle installed.

The ``paddleocr`` package's call signature has shifted across releases, so
:meth:`extract` tries the modern ``predict`` path and falls back to the classic
``ocr`` path, parsing whichever result shape comes back.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from backseat.ocr.base import OCREngine, OCRResult
from backseat.utils.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from PIL import Image

log = get_logger("ocr.paddleocr_vl")


class PaddleOCRVLEngine(OCREngine):
    name = "paddleocr_vl"

    def __init__(self, lang: str = "en", **kwargs: Any) -> None:
        self.lang = lang
        self._kwargs = kwargs
        self._ocr = None  # lazily constructed on first use

    @classmethod
    def is_available(cls) -> bool:
        try:
            import paddleocr  # noqa: F401
            return True
        except Exception:
            return False

    def _ensure_loaded(self):
        if self._ocr is not None:
            return
        try:
            from paddleocr import PaddleOCR
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "paddleocr is not installed. Install the GPU extra: "
                'pip install -e ".[gpu]"'
            ) from exc
        # use_angle_cls handles rotated text; lang selects the recognition model.
        try:
            self._ocr = PaddleOCR(use_angle_cls=True, lang=self.lang, show_log=False)
        except (TypeError, ValueError):
            # Newer releases dropped show_log / renamed kwargs.
            # Rotation/unwarping are for photographed pages and garble screenshots.
            self._ocr = PaddleOCR(
                lang=self.lang,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
            )
        log.info("PaddleOCR-VL loaded (lang=%s)", self.lang)

    def extract(self, image: "Image.Image") -> OCRResult:
        import numpy as np

        self._ensure_loaded()
        arr = np.array(image.convert("RGB"))

        raw = None
        # Modern API: predict()
        if hasattr(self._ocr, "predict"):
            try:
                raw = self._ocr.predict(arr)
            except Exception:
                raw = None
        # Classic API: ocr()
        if raw is None:
            raw = self._ocr.ocr(arr)

        text = _parse_paddle_result(raw)
        return OCRResult(text=text, engine=self.name, meta={"lang": self.lang})


def _parse_paddle_result(raw: Any) -> str:
    """Flatten the many PaddleOCR result shapes into newline-joined text."""
    lines: list[str] = []

    def _walk(node: Any) -> None:
        # Classic: [[ [box], (text, conf) ], ...] possibly wrapped one level.
        if isinstance(node, (list, tuple)):
            # A single detection entry: [box, (text, conf)]
            if (
                len(node) == 2
                and isinstance(node[1], (list, tuple))
                and node[1]
                and isinstance(node[1][0], str)
            ):
                lines.append(node[1][0])
                return
            for item in node:
                _walk(item)
        elif isinstance(node, dict):
            # Modern predict() dicts often carry 'rec_texts' or 'text'.
            for key in ("rec_texts", "text", "transcription"):
                if key in node:
                    val = node[key]
                    if isinstance(val, (list, tuple)):
                        lines.extend(str(v) for v in val)
                    else:
                        lines.append(str(val))
                    return

    _walk(raw)
    return "\n".join(l for l in lines if l).strip()
