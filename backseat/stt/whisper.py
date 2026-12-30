"""Whisper speech-to-text for HK-3 (spoken annotations).

Records a short clip from the microphone and transcribes it locally with
faster-whisper. The transcript is bound by the app to the last HK-1 capture.
Degrades gracefully: if the backend or mic is unavailable, methods return ``""``
and log a warning.
"""

from __future__ import annotations

import sys

from backseat.utils.logging import get_logger

log = get_logger("stt.whisper")

_SAMPLE_RATE = 16000  # Whisper expects 16 kHz mono


def _cuda_available() -> bool:
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def _preload_cublas() -> None:
    """Load the pip-installed cuBLAS; Windows doesn't search site-packages for it."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        import importlib.util
        from pathlib import Path

        spec = importlib.util.find_spec("nvidia")
        for root in (spec.submodule_search_locations or []) if spec else []:
            for name in ("cublasLt64_12.dll", "cublas64_12.dll"):
                dll = Path(root) / "cublas" / "bin" / name
                if dll.exists():
                    ctypes.WinDLL(str(dll))
    except Exception as exc:
        log.debug("Could not preload cuBLAS: %s", exc)


class WhisperSTT:
    def __init__(self, model: str = "base.en", device: str = "auto", record_seconds: int = 10) -> None:
        self.model_name = model
        self.device = device
        self.record_seconds = record_seconds
        self._model = None

    @staticmethod
    def is_available() -> bool:
        try:
            import faster_whisper  # noqa: F401
            return True
        except Exception:
            return False

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        try:
            device = self.device
            if device == "auto":
                device = "cuda" if _cuda_available() else "cpu"
            if device == "cuda":
                try:
                    self._model = self._load("cuda", "float16")
                except Exception as exc:
                    log.warning("Whisper can't use the GPU (%s); using the CPU.", exc)
                    device = "cpu"
            if device != "cuda":
                self._model = self._load(device, "int8")
            log.info("faster-whisper loaded (model=%s, device=%s).", self.model_name, device)
            return True
        except Exception as exc:
            log.warning("faster-whisper unavailable: %s", exc)
            return False

    def _load(self, device: str, compute_type: str):
        import numpy as np
        from faster_whisper import WhisperModel

        if device == "cuda":
            _preload_cublas()
        model = WhisperModel(self.model_name, device=device, compute_type=compute_type)
        if device == "cuda":
            # Missing CUDA libraries only surface on first use, so run a second of silence.
            segments, _info = model.transcribe(np.zeros(_SAMPLE_RATE, dtype="float32"), language="en")
            list(segments)
        return model

    # -- recording --------------------------------------------------------
    def record(self, seconds: int | None = None):
        """Record mono audio from the default mic. Returns float32 array or None."""
        secs = seconds or self.record_seconds
        try:
            import sounddevice as sd
            import numpy as np

            log.info("Recording annotation for up to %ds…", secs)
            audio = sd.rec(int(secs * _SAMPLE_RATE), samplerate=_SAMPLE_RATE, channels=1, dtype="float32")
            sd.wait()
            return np.squeeze(audio)
        except Exception as exc:  # pragma: no cover
            log.warning("Microphone recording failed: %s", exc)
            return None

    # -- transcription ----------------------------------------------------
    def transcribe_array(self, audio) -> str:
        if audio is None or not self._ensure_loaded():
            return ""
        try:
            segments, _info = self._model.transcribe(audio, language="en")
            return " ".join(seg.text.strip() for seg in segments).strip()
        except Exception as exc:  # pragma: no cover
            log.warning("Transcription failed: %s", exc)
            return ""

    def transcribe_file(self, path: str) -> str:
        if not self._ensure_loaded():
            return ""
        try:
            segments, _info = self._model.transcribe(path, language="en")
            return " ".join(seg.text.strip() for seg in segments).strip()
        except Exception as exc:  # pragma: no cover
            log.warning("Transcription failed: %s", exc)
            return ""

    def record_and_transcribe(self, seconds: int | None = None) -> str:
        """Convenience for HK-3: record then transcribe."""
        return self.transcribe_array(self.record(seconds))
