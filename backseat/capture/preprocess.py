"""Pre-OCR image preprocessing.

Security tools use dark themes; OCR models trained on scanned documents can
misread bright-on-black terminals. Backseat computes the image's mean luminance
and inverts dark images before the OCR pass — a single cheap operation with a
measurable accuracy gain on Kali/Parrot/tmux and other dark tool UIs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from PIL import Image


def _require_pil():
    try:
        from PIL import Image, ImageOps  # noqa: F401
        return Image, ImageOps
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Pillow is required for image preprocessing. Install with `pip install Pillow`."
        ) from exc


def mean_luminance(image: "Image.Image") -> float:
    """Return the mean luminance (0-255) of ``image`` using the ITU-R 601 'L' band."""
    _require_pil()
    gray = image.convert("L")
    hist = gray.histogram()
    total = sum(hist)
    if total == 0:
        return 0.0
    weighted = sum(i * count for i, count in enumerate(hist))
    return weighted / total


def normalize_for_ocr(
    image: "Image.Image",
    invert_dark: bool = True,
    threshold: int = 128,
) -> tuple["Image.Image", bool]:
    """Normalize an image for OCR.

    If ``invert_dark`` and the mean luminance is below ``threshold``, invert the
    colors (dark terminal detected). Returns ``(image, inverted)``.
    """
    _, ImageOps = _require_pil()
    inverted = False
    if invert_dark and mean_luminance(image) < threshold:
        # Invert on RGB (ImageOps.invert doesn't accept alpha channels).
        image = ImageOps.invert(image.convert("RGB"))
        inverted = True
    return image, inverted
