"""LLM provider abstraction.

Every provider takes a system prompt + a prebuilt message list (the context
window assembled by :mod:`backseat.context.window_builder`) and returns a
normalized :class:`LLMResponse`. Providers may optionally run a RAG tool-call
loop when given ``tools`` + a ``tool_executor``.

The message list is plain ``[{"role": "user"|"assistant", "content": str}, ...]``.
The provider is responsible for translating that (and any tools) into its own
wire format.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

# A tool the model may call. ``input_schema`` is JSON Schema.
@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    usage: dict[str, Any] | None = None
    raw: Any = None
    tool_calls_made: int = 0


# Executes a tool call: (tool_name, arguments) -> textual result.
ToolExecutor = Callable[[str, dict], str]

# A message in the context window.
Message = dict  # {"role": "user"|"assistant", "content": str}


class LLMProvider(ABC):
    """Base class for all LLM providers."""

    name: str = "base"

    def __init__(self, model: str, max_tokens: int = 4000) -> None:
        self.model = model
        self.max_tokens = max_tokens

    @abstractmethod
    def reason(
        self,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        tool_executor: ToolExecutor | None = None,
        max_tool_iters: int = 4,
    ) -> LLMResponse:
        """Produce a response given the system prompt and context window."""
        raise NotImplementedError

    def complete(self, system: str, user: str) -> LLMResponse:
        """Convenience one-shot: single user turn, no tools."""
        return self.reason(system, [{"role": "user", "content": user}])
