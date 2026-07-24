"""Kokoro text-to-speech for HK-2 (speak the queued response).

Fully local, natural-sounding, low overhead. Optional and operator-controlled —
if the backend isn't installed or audio fails, :meth:`speak` logs a warning and
returns ``False`` so the capture flow is never blocked.
"""

from __future__ import annotations

from backseat.utils.logging import get_logger

log = get_logger("tts.kokoro")

_SAMPLE_RATE = 24000  # Kokoro output sample rate


class KokoroTTS:
    def __init__(self, voice: str = "af_heart", speed: float = 1.0, lang_code: str = "a") -> None:
        self.voice = voice
        self.speed = speed
        self.lang_code = lang_code
        self._pipeline = None

    @staticmethod
    def is_available() -> bool:
        try:
            import kokoro  # noqa: F401
            import sounddevice  # noqa: F401
            return True
        except Exception:
            return False

    def _ensure_loaded(self) -> bool:
        if self._pipeline is not None:
            return True
        try:
            from kokoro import KPipeline
            self._pipeline = KPipeline(lang_code=self.lang_code)
            log.info("Kokoro TTS loaded (voice=%s).", self.voice)
            return True
        except Exception as exc:
            log.warning("Kokoro TTS unavailable: %s", exc)
            return False

    def synthesize(self, text: str):
        """Return a concatenated float32 waveform (numpy) or None on failure."""
        if not text.strip() or not self._ensure_loaded():
            return None
        try:
            import numpy as np

            chunks = []
            for _gs, _ps, audio in self._pipeline(text, voice=self.voice, speed=self.speed):
                chunks.append(np.asarray(audio, dtype="float32"))
            if not chunks:
                return None
            return np.concatenate(chunks)
        except Exception as exc:  # pragma: no cover - backend dependent
            log.warning("Kokoro synthesis failed: %s", exc)
            return None

    def speak(self, text: str) -> bool:
        """Synthesize and play ``text`` aloud. Returns True on success."""
        audio = self.synthesize(text)
        if audio is None:
            return False
        try:
            import sounddevice as sd

            sd.play(audio, _SAMPLE_RATE)
            sd.wait()
            return True
        except Exception as exc:  # pragma: no cover
            log.warning("Audio playback failed: %s", exc)
            return False

    def save_wav(self, text: str, path: str) -> bool:
        """Synthesize ``text`` to a WAV file. Returns True on success."""
        audio = self.synthesize(text)
        if audio is None:
            return False
        try:
            import wave
            import numpy as np

            pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(_SAMPLE_RATE)
                wf.writeframes(pcm.tobytes())
            return True
        except Exception as exc:  # pragma: no cover
            log.warning("Saving WAV failed: %s", exc)
            return False
