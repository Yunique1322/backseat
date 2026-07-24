"""OCR engine selection.

Chooses an engine from config. ``auto`` detects available VRAM and prefers
PaddleOCR-VL on a capable GPU, falling back to Surya (CPU). If no real backend
is installed, falls back to the stub engine with a loud warning so the rest of
the app still runs.
"""

from __future__ import annotations

import shutil
import subprocess

from backseat.config import OCRCfg
from backseat.ocr.base import OCREngine
from backseat.utils.logging import get_logger

log = get_logger("ocr.factory")


def detect_vram_gb() -> float:
    """Best-effort total VRAM (GiB) of the primary GPU; 0.0 if none/unknown."""
    # 1) torch, if present
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return props.total_memory / (1024 ** 3)
    except Exception:
        pass
    # 2) nvidia-smi
    try:
        if shutil.which("nvidia-smi"):
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                text=True, timeout=5,
            )
            first = out.strip().splitlines()[0].strip()
            return float(first) / 1024.0  # MiB -> GiB
    except Exception:
        pass
    return 0.0


def build_ocr_engine(cfg: OCRCfg) -> OCREngine:
    """Construct the OCR engine described by ``cfg``."""
    engine = (cfg.engine or "auto").lower()
    lang = cfg.languages[0] if cfg.languages else "en"

    if engine == "stub":
        from backseat.ocr.stub import StubOCREngine
        log.warning("Using STUB OCR engine (no real OCR performed).")
        return StubOCREngine()

    if engine == "paddleocr_vl":
        from backseat.ocr.paddleocr_vl import PaddleOCRVLEngine
        return PaddleOCRVLEngine(lang=lang)

    if engine == "surya":
        from backseat.ocr.surya import SuryaEngine
        return SuryaEngine(langs=cfg.languages)

    # auto
    from backseat.ocr.paddleocr_vl import PaddleOCRVLEngine
    from backseat.ocr.surya import SuryaEngine

    vram = detect_vram_gb()
    log.info("Detected ~%.1f GiB VRAM (threshold %.1f)", vram, cfg.min_vram_gb_for_gpu)

    if vram >= cfg.min_vram_gb_for_gpu and PaddleOCRVLEngine.is_available():
        log.info("Selected PaddleOCR-VL (GPU).")
        return PaddleOCRVLEngine(lang=lang)
    if SuryaEngine.is_available():
        log.info("Selected Surya (CPU fallback).")
        return SuryaEngine(langs=cfg.languages)
    if PaddleOCRVLEngine.is_available():
        log.info("Selected PaddleOCR-VL (no Surya available).")
        return PaddleOCRVLEngine(lang=lang)

    from backseat.ocr.stub import StubOCREngine
    log.warning(
        "No OCR backend installed (PaddleOCR-VL/Surya). Falling back to STUB engine. "
        'Install one with: pip install -e ".[gpu]"  or  pip install -e ".[ocr]"'
    )
    return StubOCREngine()
