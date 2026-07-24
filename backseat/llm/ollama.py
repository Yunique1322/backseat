"""Ollama provider — local, air-gapped fallback.

Talks to a local Ollama server over HTTP. No cloud transmission. Tool-calling
support in Ollama varies by model, so this provider ignores ``tools`` and relies
on RAG context being injected into the messages upstream.
"""

from __future__ import annotations

from backseat.llm.base import LLMProvider, LLMResponse, Message, ToolExecutor, ToolSpec
from backseat.utils.logging import get_logger

log = get_logger("llm.ollama")


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(
        self,
        model: str = "llama3.1:8b",
        base_url: str = "http://localhost:11434",
        max_tokens: int = 4000,
    ) -> None:
        super().__init__(model=model, max_tokens=max_tokens)
        self.base_url = base_url.rstrip("/")

    def reason(
        self,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,       # noqa: ARG002 (unsupported)
        tool_executor: ToolExecutor | None = None,  # noqa: ARG002
        max_tool_iters: int = 4,                    # noqa: ARG002
    ) -> LLMResponse:
        import requests

        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "stream": False,
            "options": {"num_predict": self.max_tokens},
        }
        resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=300)
        resp.raise_for_status()
        data = resp.json()
        text = (data.get("message") or {}).get("content", "")
        return LLMResponse(text=text.strip(), provider=self.name, model=self.model, raw=data)
