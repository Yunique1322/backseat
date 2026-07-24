"""Whisper speech-to-text for HK-3 (spoken annotations).

Records a short clip from the microphone and transcribes it locally with
faster-whisper. The transcript is bound by the app to the last HK-1 capture.
Degrades gracefully: if the backend or mic is unavailable, methods return ``""``
and log a warning.
"""

from __future__ import annotations

from backseat.utils.logging import get_logger

log = get_logger("stt.whisper")

_SAMPLE_RATE = 16000  # Whisper expects 16 kHz mono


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
            from faster_whisper import WhisperModel

            device = None if self.device == "auto" else self.device
            compute_type = "int8" if (device in (None, "cpu")) else "float16"
            self._model = WhisperModel(
                self.model_name,
                device=device or "cpu",
                compute_type=compute_type,
            )
            log.info("faster-whisper loaded (model=%s).", self.model_name)
            return True
        except Exception as exc:
            log.warning("faster-whisper unavailable: %s", exc)
            return False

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
