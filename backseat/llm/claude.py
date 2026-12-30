"""Claude (Anthropic) provider — the intended production default.

Uses the Anthropic SDK with Claude Opus 5.5: adaptive thinking + configurable
effort. Supports a native tool-use loop for RAG (thinking blocks are echoed back
unchanged across turns, as the API requires).

PII is tokenized upstream; Anthropic's commercial API terms exclude training on
API data by policy — but the tokenization layer is the primary guarantee.
"""

from __future__ import annotations

from typing import Any

from backseat.llm.base import LLMProvider, LLMResponse, Message, ToolExecutor, ToolSpec
from backseat.utils.logging import get_logger

log = get_logger("llm.claude")

# Models whose safety classifiers can decline security work. For these, ask the API
# to retry a declined request on the fallback model Anthropic recommends.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_FALLBACK_MODELS = ("claude-opus-5", "claude-sonnet-5-5", "claude-sonnet-5-6", "claude-fable-5")


class ClaudeProvider(LLMProvider):
    name = "claude"

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        api_key: str | None = None,
        max_tokens: int = 16000,
        effort: str = "high",
        thinking: bool = True,
    ) -> None:
        super().__init__(model=model, max_tokens=max_tokens)
        self.api_key = api_key
        self.effort = effort
        self.thinking = thinking
        self._client = None

    def _client_or_init(self):
        if self._client is None:
            try:
                import anthropic
            except Exception as exc:  # pragma: no cover
                raise RuntimeError(
                    "The `anthropic` package is required for the Claude provider. "
                    'Install with: pip install -e ".[llm]"'
                ) from exc
            if not self.api_key:
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set. Add it to your environment or .env."
                )
            self._client = anthropic.Anthropic(api_key=self.api_key)
        return self._client

    def reason(
        self,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        tool_executor: ToolExecutor | None = None,
        max_tool_iters: int = 4,
    ) -> LLMResponse:
        client = self._client_or_init()
        convo: list[dict[str, Any]] = list(messages)
        tool_calls_made = 0
        last_usage: dict[str, Any] | None = None

        for _ in range(max_tool_iters + 1):
            resp = self._create_with_system(client, system, convo, tools)
            if getattr(resp, "usage", None) is not None:
                last_usage = _usage_dict(resp.usage)

            served_by = getattr(resp, "model", None) or self.model
            if served_by != self.model:
                log.info("%s declined; answered by %s.", self.model, served_by)

            if resp.stop_reason == "refusal":
                return LLMResponse(
                    text="(request refused by safety policy)",
                    provider=self.name, model=self.model, usage=last_usage, raw=resp,
                    tool_calls_made=tool_calls_made,
                )

            if resp.stop_reason == "tool_use" and tool_executor is not None:
                convo.append({"role": "assistant", "content": resp.content})
                tool_results = []
                for block in resp.content:
                    if getattr(block, "type", None) == "tool_use":
                        tool_calls_made += 1
                        result = _safe_exec(tool_executor, block.name, dict(block.input))
                        tool_results.append(
                            {"type": "tool_result", "tool_use_id": block.id, "content": result}
                        )
                convo.append({"role": "user", "content": tool_results})
                continue

            text = "".join(
                getattr(b, "text", "") for b in resp.content if getattr(b, "type", None) == "text"
            )
            return LLMResponse(
                text=text.strip(), provider=self.name, model=served_by,
                usage=last_usage, raw=resp, tool_calls_made=tool_calls_made,
            )

        return LLMResponse(
            text="(tool-call loop exceeded max iterations)",
            provider=self.name, model=self.model, usage=last_usage,
            tool_calls_made=tool_calls_made,
        )

    def _create_with_system(self, client, system, convo, tools):
        # Wrap _create to inject the system prompt while keeping the degrade logic.
        base: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": convo,
        }
        if tools:
            base["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.input_schema}
                for t in tools
            ]
        attempts = []
        if self.thinking:
            attempts.append({**base, "thinking": {"type": "adaptive"}, "output_config": {"effort": self.effort}})
        attempts.append({**base, "output_config": {"effort": self.effort}})
        attempts.append(base)
        create = client.messages.create
        if self.model.startswith(_FALLBACK_MODELS):
            create = client.beta.messages.create
            attempts = [{**a, "betas": [_FALLBACK_BETA], "fallbacks": "default"} for a in attempts]
        last_exc: Exception | None = None
        for kwargs in attempts:
            try:
                return create(**kwargs)
            except TypeError as exc:
                last_exc = exc
                continue
        raise last_exc if last_exc else RuntimeError("messages.create failed")


def _usage_dict(usage) -> dict[str, Any]:
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    try:
        return dict(usage)
    except Exception:  # pragma: no cover
        return {}


def _safe_exec(executor: ToolExecutor, name: str, args: dict) -> str:
    try:
        return executor(name, args)
    except Exception as exc:  # pragma: no cover
        log.warning("Tool %s failed: %s", name, exc)
        return f"ERROR executing tool {name}: {exc}"
