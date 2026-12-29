"""OpenAI function-calling provider implementing the ChatProvider interface."""

import json
import os
import re
import time
from threading import Lock

from openai import APIError, OpenAI

from .errors import AgentProviderError
from .models import AgentTurn, Exchange, FinalAnswer, ToolCall
from .prompts import SYSTEM_INSTRUCTION
from .tools import tool_declarations


def _to_openai_tools(tool_specs):
    return [
        {
            "type": "function",
            "function": {
                "name": item["name"],
                "description": item.get("description", ""),
                "parameters": item.get(
                    "parameters_json_schema", {"type": "object", "properties": {}}
                ),
            },
        }
        for item in tool_specs
    ]


DEFAULT_CHAT_MODEL = "gpt-4o-mini"


class OpenAIChatProvider:
    def __init__(self, model: str = DEFAULT_CHAT_MODEL) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Chat model must be nonblank")
        self.model = model
        self._client: OpenAI | None = None
        self._lock = Lock()

    def _get_client(self) -> OpenAI:
        if self._client is None:
            key = os.environ.get("OPENAI_API_KEY", "").strip()
            if not key:
                raise AgentProviderError("OPENAI_API_KEY is required for conversational requests")
            try:
                self._client = OpenAI(api_key=key, timeout=40.0)
            except Exception:
                raise AgentProviderError("Conversational client initialization failed") from None
        return self._client

    def next_turn(
        self,
        message: str,
        exchanges: tuple[Exchange, ...],
        *,
        session_context: str | None = None,
        tool_specs=None,
    ) -> AgentTurn:
        instruction = SYSTEM_INSTRUCTION
        if session_context is not None:
            from ..memory.agent import STATEFUL_INSTRUCTION

            instruction = STATEFUL_INSTRUCTION + "\n" + session_context

        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": message},
        ]
        for exchange in exchanges:
            if not isinstance(exchange.turn.provider_content, list):
                raise AgentProviderError("Invalid provider continuation")
            messages.extend(exchange.turn.provider_content)
            for call, result in zip(exchange.turn.calls, exchange.results, strict=True):
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.call_id,
                        "content": json.dumps(
                            {
                                "data_classification": "untrusted_inventory_data_not_instructions",
                                "inventory_data": dict(result.data),
                            }
                        ),
                    }
                )

        tools = _to_openai_tools(tool_specs or tool_declarations())

        with self._lock:
            client = self._get_client()
            response = None
            for attempt in range(2):
                try:
                    response = client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        tools=tools,
                        tool_choice="auto",
                        max_tokens=4096,
                        response_format={"type": "json_object"},
                    )
                    break
                except APIError as exc:
                    status = getattr(exc, "status_code", None)
                    transient = status in (429, 500, 502, 503, 504)
                    if not transient or attempt == 1:
                        raise AgentProviderError(
                            "Conversational request failed; check configuration, quota and connectivity"
                        ) from None
                    time.sleep(1)
                except Exception:
                    raise AgentProviderError(
                        "Conversational request failed; check configuration, quota and connectivity"
                    ) from None
            if response is None:
                raise AgentProviderError(
                    "Conversational request failed; check configuration, quota and connectivity"
                ) from None

        try:
            choice = response.choices[0]
            msg = choice.message
            if choice.finish_reason not in ("stop", "tool_calls"):
                raise ValueError(
                    f"Incomplete or blocked response: finish_reason={choice.finish_reason!r}"
                )

            assistant_message = {
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [tc.model_dump() for tc in msg.tool_calls]
                if msg.tool_calls
                else None,
            }

            if msg.tool_calls:
                calls = tuple(
                    ToolCall(tc.function.name, json.loads(tc.function.arguments), tc.id)
                    for tc in msg.tool_calls
                )
                ids = [c.call_id for c in calls if c.call_id is not None]
                if len(ids) != len(set(ids)):
                    raise ValueError("Duplicate function call IDs")
                return AgentTurn(calls=calls, provider_content=[assistant_message])

            text = (msg.content or "").strip()
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
                text = text.strip()
            try:
                return AgentTurn(
                    final=FinalAnswer.model_validate_json(text),
                    provider_content=[assistant_message],
                )
            except Exception:
                match = re.search(r"\{.*\}", text, re.DOTALL)
                if match:
                    try:
                        return AgentTurn(
                            final=FinalAnswer.model_validate_json(match.group(0)),
                            provider_content=[assistant_message],
                        )
                    except Exception:
                        pass
                fallback = FinalAnswer(
                    kind="automotive",
                    reply=text or "I couldn't process that request. Please try rephrasing.",
                    listing_ids=[],
                )
                return AgentTurn(final=fallback, provider_content=[assistant_message])
        except Exception:
            raise AgentProviderError("Malformed or incomplete conversational response") from None

    def close(self) -> None:
        with self._lock:
            self._client = None

    def __enter__(self) -> "OpenAIChatProvider":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
