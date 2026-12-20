"""Ollama's native /api/chat wire, including whole calls paired by tool name."""

from __future__ import annotations

import json
from typing import Any

import httpx

from roomkit.providers.ai.base import AIProvider
from roomkit.providers.ollama.ai import OllamaAIProvider
from roomkit.providers.ollama.config import OllamaConfig
from tests.text_conformance.chat_wire import ChatDriver
from tests.text_conformance.driver import (
    ARGUMENT_TEXT,
    CACHE_USAGE,
    CACHE_WRITE_USAGE,
    CALL_INDEX,
    COMPOSITION,
    FILTER_STOP,
    FUNCTIONLESS_CALL,
    MALFORMED_CALL,
    REASONING_USAGE,
    REDACTED_REASONING,
    REPEATED_ID,
    SERVER_ID,
    SIGNED_REASONING,
    STREAM_WITHOUT_FINISH,
    THINK_TAGS,
    USAGE_ALONE,
    WRITTEN_UNREADABLE,
    Driver,
)
from tests.text_conformance.loopback import ChatServer
from tests.text_conformance.script import Call, Item, Script

# Ollama has no tool stop reason: a turn that ends on calls is done with "stop".
# A response that filled the context window (num_ctx) ends "length" too.
_DONE = {"stop": "stop", "tool": "stop", "cut": "length", "context": "length", "none": None}
_MODEL = "qwen3:8b"
_AT = "2026-10-02T00:00:00Z"


def _calls(calls: tuple[Call, ...]) -> list[dict[str, Any]]:
    return [
        {"function": {"name": call.name, "arguments": json.loads(call.arguments or "{}")}}
        for call in calls
    ]


def _messages(script: Script, stream: bool) -> list[dict[str, Any]]:
    calls = _calls(script.calls)
    reasoning = [block.text for block in script.reasoning if block.text]
    if not stream:
        return [{"content": script.text, "thinking": "".join(reasoning), "tool_calls": calls}]
    parts: list[dict[str, Any]] = [{"thinking": text} for text in reasoning]
    if script.text:
        parts.append({"content": script.text})
    if script.calls_in_one_chunk and calls:
        parts.append({"tool_calls": calls})
    else:
        parts.extend({"tool_calls": [call]} for call in calls)
    if script.finish != "none":
        parts.append({})
    return parts


def _answer(script: Script, stream: bool) -> httpx.Response:
    chunks = [
        {
            "model": script.answered_by,
            "created_at": _AT,
            "message": {"role": "assistant", "content": "", **message},
            "done": False,
        }
        for message in _messages(script, stream)
    ]
    if chunks and (not stream or script.finish != "none"):
        chunks[-1].update(
            done=True,
            done_reason=_DONE[script.finish],
            prompt_eval_count=script.usage.input,
            eval_count=script.usage.output,
        )
    return httpx.Response(
        200,
        headers={"content-type": "application/x-ndjson" if stream else "application/json"},
        content="".join(json.dumps(chunk) + "\n" for chunk in chunks).encode(),
    )


def _assistant_items(message: dict[str, Any]) -> list[Item]:
    items: list[Item] = []
    if message.get("thinking"):
        items.append(("field", message["thinking"]))
    if message.get("content"):
        items.append(("text", message["content"]))
    for call in message.get("tool_calls") or []:
        function = call["function"]
        items.append(("call", function["name"], function["arguments"]))
    return items


class OllamaWire(ChatDriver):
    label = "ollama"
    covers = (OllamaAIProvider,)
    cannot = {
        ARGUMENT_TEXT: "Ollama parses a call server-side and sends its arguments as an object",
        WRITTEN_UNREADABLE: "a call's arguments are a JSON object",
        CALL_INDEX: "Ollama sends each call whole, with no stream index",
        COMPOSITION: "Ollama sends each call whole, never its arguments as composed",
        REPEATED_ID: "an Ollama call carries no id",
        STREAM_WITHOUT_FINISH: "a call arrives whole in one chunk; no stream stops inside one",
        SIGNED_REASONING: "Ollama's thinking is a plain text field, with no signature",
        REDACTED_REASONING: "Ollama has no redacted reasoning",
        THINK_TAGS: "Ollama separates reasoning server-side, into its thinking field",
        CACHE_USAGE: "Ollama reports prompt_eval_count and eval_count only",
        CACHE_WRITE_USAGE: "Ollama reports prompt_eval_count and eval_count only",
        MALFORMED_CALL: "Ollama has no stop reason for a call it could not parse",
        FILTER_STOP: "Ollama's done reasons are stop, length, load and unload",
        REASONING_USAGE: "Ollama counts thinking inside eval_count",
        FUNCTIONLESS_CALL: "an Ollama call is its function",
        USAGE_ALONE: "the counts ride the done chunk, never a chunk of their own",
        SERVER_ID: "an Ollama call carries no id",
    }
    reasoning = "field"
    tool_reason = "stop"
    calls_by_name = True
    accepted_names = ("lookup", "files.read")

    endpoint: ChatServer

    def provider(self, script: Script) -> AIProvider:
        def answer(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            self.requests.append(body)
            return _answer(script, bool(body.get("stream")))

        self.endpoint.answer = answer
        client = OllamaAIProvider(OllamaConfig(model=_MODEL, host=self.endpoint.url))
        self.endpoint.clients.append(client)
        return client

    def replayed(self, request: Any) -> list[Item]:
        items: list[Item] = []
        for message in request["messages"]:
            if message["role"] == "assistant":
                items.extend(_assistant_items(message))
            elif message["role"] == "tool":
                content = message.get("content", "")
                items.append(("result", message.get("tool_name"), content, None))
            elif message.get("images"):
                # Ollama reads images on a user message, never on a tool one.
                items.append(("image",))
        return items


def wires() -> list[Driver]:
    return [OllamaWire()]
