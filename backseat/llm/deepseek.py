"""DeepSeek provider (OpenAI-compatible API) — the testing default.

Uses the ``openai`` SDK pointed at ``https://api.deepseek.com``. Supports a RAG
tool-call loop via OpenAI-style function calling.

NOTE: PII is tokenized upstream before anything reaches this provider. Review
DeepSeek's data-usage policy before using it on a real client engagement — for
this project it is the low-cost testing provider only.
"""

from __future__ import annotations

import json
from typing import Any

from backseat.llm.base import LLMProvider, LLMResponse, Message, ToolExecutor, ToolSpec
from backseat.utils.logging import get_logger

log = get_logger("llm.deepseek")


class DeepSeekProvider(LLMProvider):
    name = "deepseek"

    def __init__(
        self,
        model: str = "deepseek-flash",
        api_key: str | None = None,
        base_url: str = "https://api.deepseek.com",
        max_tokens: int = 16000,
    ) -> None:
        super().__init__(model=model, max_tokens=max_tokens)
        self.api_key = api_key
        self.base_url = base_url
        self._client = None

    def _client_or_init(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except Exception as exc:  # pragma: no cover
                raise RuntimeError(
                    "The `openai` package is required for the DeepSeek provider. "
                    'Install with: pip install -e ".[llm]"'
                ) from exc
            if not self.api_key:
                raise RuntimeError(
                    "DEEPSEEK_API_KEY is not set. Add it to your environment or .env."
                )
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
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
        convo: list[dict[str, Any]] = [{"role": "system", "content": system}]
        convo.extend(messages)

        openai_tools = _to_openai_tools(tools) if tools else None
        tool_calls_made = 0
        last_usage: dict[str, Any] | None = None

        for _ in range(max_tool_iters + 1):
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": convo,
                "max_tokens": self.max_tokens,
            }
            if openai_tools:
                kwargs["tools"] = openai_tools
                kwargs["tool_choice"] = "auto"

            resp = client.chat.completions.create(**kwargs)
            choice = resp.choices[0]
            msg = choice.message
            if getattr(resp, "usage", None) is not None:
                last_usage = resp.usage.model_dump() if hasattr(resp.usage, "model_dump") else dict(resp.usage)

            tool_calls = getattr(msg, "tool_calls", None)
            if tool_calls and tool_executor is not None:
                # Echo the assistant turn with its tool calls, then each result.
                convo.append(
                    {
                        "role": "assistant",
                        "content": msg.content or "",
                        "tool_calls": [tc.model_dump() if hasattr(tc, "model_dump") else tc for tc in tool_calls],
                    }
                )
                for tc in tool_calls:
                    tool_calls_made += 1
                    fn = tc.function
                    try:
                        args = json.loads(fn.arguments or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    result = _safe_exec(tool_executor, fn.name, args)
                    convo.append(
                        {"role": "tool", "tool_call_id": tc.id, "content": result}
                    )
                continue  # loop again with tool results in context

            text = msg.content or ""
            return LLMResponse(
                text=text.strip(),
                provider=self.name,
                model=self.model,
                usage=last_usage,
                raw=resp,
                tool_calls_made=tool_calls_made,
            )

        # Ran out of tool iterations; return whatever the last content was.
        return LLMResponse(
            text="(tool-call loop exceeded max iterations)",
            provider=self.name,
            model=self.model,
            usage=last_usage,
            tool_calls_made=tool_calls_made,
        )


def _to_openai_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
            },
        }
        for t in tools
    ]


def _safe_exec(executor: ToolExecutor, name: str, args: dict) -> str:
    try:
        return executor(name, args)
    except Exception as exc:  # pragma: no cover
        log.warning("Tool %s failed: %s", name, exc)
        return f"ERROR executing tool {name}: {exc}"
