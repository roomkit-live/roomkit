"""Local HTTP responses for SDK tests of fragmented calls and signed content."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import httpx2
import pytest

from roomkit.providers.ai.base import (
    AIContext,
    AIMessage,
    AIToolCall,
    StreamToolCall,
    StreamToolCallDelta,
)
from roomkit.providers.anthropic import AnthropicAIProvider, AnthropicConfig
from roomkit.providers.gemini import GeminiAIProvider, GeminiConfig
from roomkit.providers.openai import OpenAIAIProvider, OpenAIConfig
from roomkit.providers.polargrid import PolarGridAIProvider, PolarGridConfig
from tests.text_conformance.loopback import chat_server


def sse(chunks: list[Any], *, done: bool = False) -> bytes:
    data = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return (data + ("data: [DONE]\n\n" if done else "")).encode()


def openai_reply(response: Any) -> OpenAIAIProvider:
    async def reply(_: httpx2.Request) -> httpx2.Response:
        if hasattr(response, "__aiter__"):
            chunks = [chunk async for chunk in response]
            return httpx2.Response(
                200, content=sse(chunks, done=True), headers={"content-type": "text/event-stream"}
            )
        return httpx2.Response(200, json=response)

    return OpenAIAIProvider(
        OpenAIConfig(api_key="test", model="gpt-5.4"), transport=httpx2.MockTransport(reply)
    )


@asynccontextmanager
async def anthropic_reply(
    events: list[Any], stop: str = "tool_use"
) -> AsyncIterator[AnthropicAIProvider]:
    message = {
        "role": "assistant",
        "model": "claude",
        "content": [],
        "usage": {"input_tokens": 1, "output_tokens": 0},
    }
    chunks = [
        {"type": "message_start", "message": message},
        *events,
        {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    ]
    data = "".join(f"event: {part['type']}\ndata: {json.dumps(part)}\n\n" for part in chunks)
    with pytest.MonkeyPatch.context() as patch:
        async with chat_server(patch, "anthropic") as server:
            server.answer = lambda _: httpx.Response(
                200, content=data, headers={"content-type": "text/event-stream"}
            )
            provider = AnthropicAIProvider(
                AnthropicConfig(api_key="test", model="claude-sonnet-5-5")
            )
            server.clients.append(provider)
            yield provider


def gemini_part(call_id: str | None, sig: bytes | None = None, sides: int = 6) -> dict[str, Any]:
    part: dict[str, Any] = {"functionCall": {"name": "roll_die", "args": {"sides": sides}}}
    if call_id:
        part["functionCall"]["id"] = call_id
    if sig:
        part["thoughtSignature"] = base64.b64encode(sig).decode()
    return part


async def gemini_calls(chunks: list[list[Any]], context: AIContext) -> list[StreamToolCall]:
    frames = [{"candidates": [{"content": {"role": "model", "parts": parts}}]} for parts in chunks]
    frames[-1]["candidates"][0]["finishReason"] = "STOP"
    with pytest.MonkeyPatch.context() as patch:
        async with chat_server(patch, "gemini") as server:
            server.answer = lambda _: httpx.Response(
                200, content=sse(frames), headers={"content-type": "text/event-stream"}
            )
            provider = GeminiAIProvider(GeminiConfig(api_key="test"))
            server.clients.append(provider)
            return [
                e
                async for e in provider.generate_structured_stream(context)
                if isinstance(e, StreamToolCall)
            ]


@asynccontextmanager
async def polargrid_reply(response: httpx.Response) -> AsyncIterator[PolarGridAIProvider]:
    with pytest.MonkeyPatch.context() as patch:
        async with chat_server(patch, "polargrid") as server:
            server.answer = lambda _: response
            provider = PolarGridAIProvider(
                PolarGridConfig(api_key="test", model="qwen-3.8-27b", region="yul-02")
            )
            server.clients.append(provider)
            yield provider


async def read_fragments(
    *fragments: tuple[int | None, str | None, str | None, str | None],
    finish: str = "tool_calls",
) -> tuple[list[StreamToolCallDelta], list[StreamToolCall]]:
    """Send one function fragment per SSE event and collect both public views."""

    async def stream() -> AsyncIterator[dict[str, Any]]:
        for index, identifier, name, arguments in fragments:
            call: dict[str, Any] = {"id": identifier}
            if index is not None:
                call["index"] = index
            if name is not None or arguments is not None:
                call["function"] = {"name": name, "arguments": arguments}
            yield {"choices": [{"delta": {"tool_calls": [call]}}]}
        yield {"choices": [{"delta": {}, "finish_reason": finish}]}

    provider = openai_reply(stream())
    try:
        context = AIContext(messages=[AIMessage(role="user", content="go")])
        events = [e async for e in provider.generate_structured_stream(context)]
        return (
            [e for e in events if isinstance(e, StreamToolCallDelta)],
            [e for e in events if isinstance(e, StreamToolCall)],
        )
    finally:
        await provider.close()


async def read_buffered_calls(
    *calls: tuple[str, str | None, str | None], finish: str = "length", polargrid: bool = False
) -> list[AIToolCall]:
    """A missing function and a nameless function are distinct on the wire."""
    message = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": identifier,
                "type": "function",
                "function": None if args is None else {"name": name, "arguments": args},
            }
            for identifier, name, args in calls
        ],
    }
    body = {
        "id": "reply",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
    }
    context = AIContext(messages=[AIMessage(role="user", content="go")])
    if polargrid:
        async with polargrid_reply(httpx.Response(200, json=body)) as polar:
            return (await polar.generate(context)).tool_calls
    provider = openai_reply(body)
    try:
        return (await provider.generate(context)).tool_calls
    finally:
        await provider.close()
