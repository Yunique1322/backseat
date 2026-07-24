"""Backseat — an AI-powered second brain for offensive security practitioners.

Red Team Edition. Local-first, hotkey-driven co-pilot for authorized penetration
testing engagements.

Sub-packages:
    capture   Screenshot capture + dark-terminal preprocessing.
    ocr       Local OCR engines (PaddleOCR-VL default, Surya fallback).
    pii       PII tokenization run before any network call.
    llm       Provider-abstracted LLM layer (DeepSeek testing / Claude prod).
    context   Hybrid session memory: vector retrieval + rolling summary.
    mcp       RAG corpus + MCP server + provider-agnostic retrieval.
    tts       Kokoro text-to-speech (HK-2).
    stt       Whisper speech-to-text (HK-3).
    session   Session sequence store (screenshots + JSON log + token map).
    report    Dual-source report generation.
    ui        Optional silent text-panel overlay.
"""

__version__ = "0.1.0"
__all__ = ["__version__"]
