"""Claude fallback request shape and Whisper device selection (no network, no GPU)."""

from types import SimpleNamespace

from backseat.llm.claude import ClaudeProvider
from backseat.stt import whisper


def _claude(model, reply_model):
    calls = {}

    def _create(kind):
        def create(**kw):
            calls[kind] = kw
            return SimpleNamespace(
                stop_reason="end_turn", model=reply_model, usage=None,
                content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text="ok")],
            )
        return SimpleNamespace(create=create)

    p = ClaudeProvider(model=model, api_key="x")
    p._client = SimpleNamespace(messages=_create("plain"), beta=SimpleNamespace(messages=_create("beta")))
    return p, calls


def test_opus_5_5_opts_into_fallback_and_records_who_answered():
    p, calls = _claude("claude-opus-5-5", "claude-opus-4-8")
    r = p.reason("sys", [{"role": "user", "content": "hi"}])
    assert calls["beta"]["fallbacks"] == "default" and "plain" not in calls
    assert (r.text, r.model) == ("ok", "claude-opus-4-8")


def test_older_models_send_no_fallback():
    p, calls = _claude("claude-opus-4-8", "claude-opus-4-8")
    p.reason("sys", [{"role": "user", "content": "hi"}])
    assert "fallbacks" not in calls["plain"] and "beta" not in calls


def test_whisper_auto_uses_gpu_then_falls_back_to_cpu(monkeypatch):
    tried = []

    def load(self, device, compute_type):
        tried.append((device, compute_type))
        if device == "cuda" and broken:
            raise RuntimeError("no cublas")
        return object()

    monkeypatch.setattr(whisper.WhisperSTT, "_load", load)
    monkeypatch.setattr(whisper, "_cuda_available", lambda: True)
    broken = False
    assert whisper.WhisperSTT()._ensure_loaded() and tried == [("cuda", "float16")]
    tried.clear()
    broken = True
    assert whisper.WhisperSTT()._ensure_loaded() and tried == [("cuda", "float16"), ("cpu", "int8")]
