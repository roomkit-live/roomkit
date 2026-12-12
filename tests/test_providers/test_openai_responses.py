"""The OpenAI provider on the Responses API, and a host's token source, through
the real SDK against a local peer (RFC §6.4, §6.7).

The cases mirror the Rust OpenAI provider's (roomkit-providers-openai,
``src/tests/responses.rs``, ``responses_readings.rs``, ``credentials.rs``),
each under a name saying the same. One is left out: an answer whose terminal event ends the body
without its blank line. The SDK's event decoder drops an unterminated last
event, as the event-stream format says to, so the answer fails as one that
ended before its terminal event: no call runs.
"""

from __future__ import annotations

import asyncio
import json
import traceback
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import AsyncMock

import httpx2
import pytest

from roomkit import AIChannel, ChannelCategory, InboundMessage, RoomKit, TextContent
from roomkit.providers.ai import (
    AIContext,
    AIImagePart,
    AIMessage,
    AITextPart,
    AITool,
    AIToolCallPart,
    AIToolResultPart,
    ProviderError,
    ResponseSchemaError,
    StreamDone,
    StreamEvent,
    StreamTextDelta,
    StreamThinkingDelta,
    StreamToolCall,
)
from roomkit.providers.openai import OpenAIAIProvider, OpenAIConfig
from tests.test_framework import SimpleChannel
from tests.tool_loop_modes import LoopRun, run_tool_loop

PEER = "https://peer.test/v1"
KEY = "sk-static-key-not-to-be-sent"
SYSTEM_PROMPT = "Answer briefly."
PNG = "data:image/png;base64,AQIDBA=="
LOOKUP = AITool(
    name="lookup",
    description="Find an order",
    parameters={
        "type": "object",
        "properties": {"order": {"type": "string"}},
        "required": ["order"],
    },
)


# -- The peer ------------------------------------------------------------------


type Reply = list[dict[str, Any]] | str | httpx2.Response


@dataclass
class Peer:
    """A local server answering each request with its next reply: a list of
    events streamed, raw event-stream text, or a response as it is."""

    replies: list[Reply]
    requests: list[dict[str, Any]] = field(default_factory=list)

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(
            {
                "path": request.url.path,
                "authorization": request.headers.get("authorization"),
                "body": json.loads(request.content) if request.content else None,
            }
        )
        reply = self.replies.pop(0)
        if isinstance(reply, httpx2.Response):
            return reply
        text = reply if isinstance(reply, str) else _sse(reply)
        return httpx2.Response(200, text=text, headers={"content-type": "text/event-stream"})

    @property
    def bodies(self) -> list[dict[str, Any]]:
        return [request["body"] for request in self.requests]

    @property
    def authorizations(self) -> list[str | None]:
        return [request["authorization"] for request in self.requests]


def _sse(events: list[dict[str, Any]]) -> str:
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


def _json_reply(body: Any, status: int = 200) -> httpx2.Response:
    return httpx2.Response(status, json=body)


def _provider(peer: Peer, **config: Any) -> OpenAIAIProvider:
    settings: dict[str, Any] = {
        "api_key": KEY,
        "model": "fake-model",
        "base_url": PEER,
        "api": "responses",
        "max_retries": 0,
        **config,
    }
    return OpenAIAIProvider(OpenAIConfig(**settings), transport=httpx2.MockTransport(peer))


# -- What the peer says --------------------------------------------------------


def _message(text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "phase": "commentary",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _complete(output: list[dict[str, Any]], status: str = "completed") -> dict[str, Any]:
    return {
        "id": "resp_1",
        "status": status,
        "model": "fake-reasoning-model",
        "usage": {
            "input_tokens": 30,
            "output_tokens": 6,
            "input_tokens_details": {"cached_tokens": 20},
            "output_tokens_details": {"reasoning_tokens": 4},
        },
        "output": output,
    }


def _terminal(response: dict[str, Any]) -> dict[str, Any]:
    return {"type": f"response.{response['status']}", "response": response}


def _answer(text: str) -> list[dict[str, Any]]:
    return [_terminal(_complete([_message(text)]))]


def _call(call_id: str, arguments: str, name: str = "lookup") -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": "completed",
    }


def _reasoning(item_id: str, summary: str | None = None) -> dict[str, Any]:
    return {
        "type": "reasoning",
        "id": item_id,
        "summary": [] if summary is None else [{"type": "summary_text", "text": summary}],
        "encrypted_content": f"opaque-{item_id}",
    }


def _item_done(index: int, item: dict[str, Any]) -> dict[str, Any]:
    return {"type": "response.output_item.done", "output_index": index, "item": item}


# -- Driving it ----------------------------------------------------------------


def _asked(text: str = "Hi.", **context: Any) -> AIContext:
    return AIContext(messages=[AIMessage(role="user", content=text)], **context)


async def _loop(
    provider: OpenAIAIProvider,
    text: str,
    handler: Callable[[str, dict[str, Any]], Awaitable[str]] | None = None,
    tools: list[AITool] | None = None,
) -> LoopRun:
    """One turn of the tool loop on *provider*, *tools* (``lookup``) at hand."""
    channel = AIChannel(
        "ai1",
        provider=provider,
        tool_handler=handler or AsyncMock(return_value="ok"),
        tool_search=False,
    )
    context = _asked(text, tools=[LOOKUP] if tools is None else tools, system_prompt=SYSTEM_PROMPT)
    return await run_tool_loop(channel, context)


def _counting() -> tuple[list[dict[str, Any]], Callable[[str, dict[str, Any]], Awaitable[str]]]:
    """A ``lookup`` handler and the arguments of each call it ran."""
    ran: list[dict[str, Any]] = []

    async def handler(name: str, arguments: dict[str, Any]) -> str:
        assert name == "lookup"
        ran.append(arguments)
        return json.dumps({"order": arguments.get("order")})

    return ran, handler


async def _drained(
    provider: OpenAIAIProvider, context: AIContext
) -> tuple[list[StreamEvent], ProviderError | None]:
    """The events a stream hands on, and the failure that ended it."""
    events: list[StreamEvent] = []
    try:
        async for event in provider.generate_structured_stream(context):
            events.append(event)
    except ProviderError as exc:
        return events, exc
    return events, None


def _pieces(events: list[StreamEvent]) -> list[tuple[str, str]]:
    return [
        ("thinking", event.thinking)
        if isinstance(event, StreamThinkingDelta)
        else ("text", event.text)
        for event in events
        if isinstance(event, StreamTextDelta | StreamThinkingDelta)
    ]


def _shown(error: BaseException) -> str:
    """Everything a log line or a traceback of *error* shows."""
    return "".join(traceback.format_exception(error)) + repr(error)


# -- Requests ------------------------------------------------------------------


async def test_a_responses_request_is_stateless_with_instructions_and_flat_tools() -> None:
    peer = Peer([_answer("Yes.")])
    provider = _provider(peer, reasoning_effort="medium")
    run = await _loop(provider, "Is it ready?")
    await provider.close()

    assert run.text == "Yes."
    [request] = peer.requests
    assert request["path"] == "/v1/responses"
    assert request["authorization"] == f"Bearer {KEY}"
    body = request["body"]
    # The re-read of stored results is declared after the agent's tools
    # (RFC §21.5), when the channel declares it; the request's shape is the rest.
    body["tools"] = [tool for tool in body["tools"] if tool["name"] != "read_stored_result"]
    assert body == {
        "model": "fake-model",
        "instructions": SYSTEM_PROMPT,
        "input": [{"role": "user", "content": "Is it ready?"}],
        "stream": True,
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "reasoning": {"effort": "medium"},
        "tools": [
            {
                "type": "function",
                "name": "lookup",
                "description": "Find an order",
                "parameters": LOOKUP.parameters,
                "strict": False,
            }
        ],
    }


async def test_extra_body_goes_over_the_request_and_every_request_stays_stateless() -> None:
    peer = Peer([_answer("Yes."), _answer("Yes.")])
    provider = _provider(peer, extra_body={"max_output_tokens": 64, "store": True})
    await provider.generate(_asked())
    await provider.generate(_asked(temperature=0.3, max_tokens=12))
    await provider.close()

    # What the config's extra_body says is the host's own choice; nothing the
    # provider adds stores the answer, caps it or sets its temperature.
    assert peer.bodies[0]["max_output_tokens"] == 64
    assert peer.bodies[0]["store"] is True
    assert "temperature" not in peer.bodies[1]
    assert peer.bodies[1]["max_output_tokens"] == 64
    assert all(body["stream"] is True for body in peer.bodies)


async def test_streamed_text_is_not_duplicated_and_usage_counts_cached_tokens_apart() -> None:
    reply = [
        {"type": "response.created", "response": {"status": "in_progress"}},
        {"type": "response.output_text.delta", "delta": "Ready "},
        {"type": "response.output_text.delta", "delta": "at "},
        _terminal(_complete([_message("Ready at nine.")])),
    ]
    peer = Peer([reply, reply])
    provider = _provider(peer)
    events, error = await _drained(provider, _asked("When?"))
    response = await provider.generate(_asked("When?"))
    await provider.close()

    assert error is None
    assert _pieces(events) == [("text", "Ready "), ("text", "at "), ("text", "nine.")]
    done = events[-1]
    assert isinstance(done, StreamDone)
    assert done.finish_reason == "stop"
    usage = {"input_tokens": 10, "output_tokens": 6, "cache_read_input_tokens": 20}
    assert done.usage == {**usage, "reasoning_tokens": 4}
    assert done.metadata["model"] == "fake-reasoning-model"
    assert response.content == "Ready at nine."
    assert response.usage == done.usage


async def test_a_whole_json_response_reads_as_a_terminal_event() -> None:
    whole = _complete([_reasoning("rs_1", "Weighing."), _message("Yes.")])
    peer = Peer([_json_reply(whole)])
    provider = _provider(peer)
    response = await provider.generate(_asked("Ready?"))
    await provider.close()

    assert response.content == "Yes."
    assert response.thinking == "Weighing."
    assert response.finish_reason == "stop"
    assert response.metadata["openai.responses.output"] == whole["output"]


async def test_tool_rounds_replay_order_phases_and_reasoning_without_persisting_them() -> None:
    first = [_message("Checking."), _reasoning("rs_1"), _call("a", '{"order":"42"}')]
    second = [_reasoning("rs_2"), _message("One more."), _call("b", '{"order":"43"}')]
    peer = Peer(
        [
            [_terminal(_complete(first))],
            [_terminal(_complete(second))],
            _answer("Both shipped."),
            _answer("You are welcome."),
        ]
    )
    provider = _provider(peer)
    ran, handler = _counting()
    async with RoomKit() as kit:
        kit.register_channel(SimpleChannel("sms1"))
        kit.register_channel(AIChannel("ai1", provider=provider, tool_handler=handler))
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "sms1")
        await kit.attach_channel(
            "r1",
            "ai1",
            category=ChannelCategory.INTELLIGENCE,
            metadata={"tools": [LOOKUP.model_dump()]},
        )
        for said in ("Check orders.", "Thanks."):
            await kit.process_inbound(
                InboundMessage(channel_id="sms1", sender_id="u1", content=TextContent(body=said))
            )
        stored = json.dumps(
            [event.model_dump(mode="json") for event in await kit.store.list_events("r1")]
        )
    await provider.close()

    assert ran == [{"order": "42"}, {"order": "43"}]
    assert all(body["store"] is False and body["stream"] is True for body in peer.bodies)
    items = peer.bodies[2]["input"]
    assert len(items) == 9
    assert items[0] == {"role": "user", "content": "Check orders."}
    assert items[1:3] == first[:2]
    assert items[3] == {
        "type": "function_call",
        "call_id": "a",
        "name": "lookup",
        "arguments": '{"order": "42"}',
        "id": "fc_a",
    }
    assert items[4] == {
        "type": "function_call_output",
        "call_id": "a",
        "output": '{"order": "42"}',
    }
    assert items[5:7] == second[:2]
    assert items[7]["call_id"] == "b"
    assert items[8]["call_id"] == "b"
    # Nothing of the reasoning is stored, and a later turn is rebuilt from
    # the room's visible conversation: no response id ties it to the last.
    assert "encrypted_content" not in stored
    assert "opaque-rs_" not in stored
    assert "opaque-rs_" not in json.dumps(peer.bodies[3])
    assert "previous_response_id" not in peer.bodies[3]


async def test_one_provider_keeps_no_reasoning_to_leak_into_another_conversation() -> None:
    peer = Peer(
        [
            [_terminal(_complete([_reasoning("private"), _call("a", '{"order":"42"}')]))],
            _answer("Shipped."),
            _answer("Hello."),
        ]
    )
    provider = _provider(peer)
    await _loop(provider, "Check.")
    await _loop(provider, "Hi", tools=[])
    await provider.close()

    assert "opaque-private" in json.dumps(peer.bodies[1])
    assert peer.bodies[2]["input"] == [{"role": "user", "content": "Hi"}]


# -- Calls wait for the terminal event -----------------------------------------


@pytest.mark.parametrize("done", [False, True], ids=["eof", "done-marker"])
async def test_a_dropped_stream_never_runs_an_announced_call(done: bool) -> None:
    event = _item_done(0, _call("a", '{"order":"42"}'))
    peer = Peer([_sse([event]) + ("data: [DONE]\n\n" if done else "")])
    provider = _provider(peer)
    ran, handler = _counting()
    with pytest.raises(ProviderError, match="terminal") as raised:
        await _loop(provider, "Check.", handler)
    await provider.close()

    assert raised.value.retryable is False
    assert ran == []
    assert len(peer.requests) == 1


async def test_a_failed_stream_reports_its_error_without_the_token() -> None:
    token = "tok-renewable-0123456789"
    reply = [
        _item_done(0, _call("a", "{}")),
        {
            "type": "response.failed",
            "response": {
                "status": "failed",
                "error": {"code": "quota_exceeded", "message": f"Rejected bearer {token}"},
            },
        },
    ]
    peer = Peer([reply])

    async def source() -> str:
        return token

    provider = _provider(peer, token_source=source)
    ran, handler = _counting()
    with pytest.raises(ProviderError) as raised:
        await _loop(provider, "Check.", handler)
    await provider.close()

    assert "quota_exceeded" in str(raised.value)
    assert "[***]" in str(raised.value)
    assert token not in _shown(raised.value)
    assert peer.authorizations == [f"Bearer {token}"]
    assert ran == []


async def test_a_failed_stream_reads_as_the_status_its_code_names() -> None:
    def failed(code: str) -> list[dict[str, Any]]:
        error = {"code": code, "message": "The server had an error."}
        return [{"type": "response.failed", "response": {"status": "failed", "error": error}}]

    peer = Peer([failed("server_error"), failed("quota_exceeded")])
    provider = _provider(peer)
    _, server = await _drained(provider, _asked())
    _, quota = await _drained(provider, _asked())
    await provider.close()

    assert server is not None and quota is not None
    assert (server.retryable, server.status_code) == (True, 500)
    assert (quota.retryable, quota.status_code) == (False, None)


async def test_an_incomplete_call_is_partial_and_never_runs() -> None:
    cut = _complete([_call("a", '{"order":')], status="incomplete")
    cut["incomplete_details"] = {"reason": "max_output_tokens"}
    peer = Peer([[_terminal(cut)], _answer("The call was cut.")])
    provider = _provider(peer)
    ran, handler = _counting()
    run = await _loop(provider, "Check.", handler)
    await provider.close()

    assert ran == []
    assert run.text == "The call was cut."
    assert len(peer.requests) == 2
    result = peer.bodies[1]["input"][2]
    assert result["type"] == "function_call_output"
    assert "Tool call cut off" in result["output"]


@pytest.mark.parametrize("case", ["status-mismatch", "changed-text"])
async def test_a_terminal_status_mismatch_or_changed_text_fails(case: str) -> None:
    if case == "status-mismatch":
        event = _terminal(_complete([_message("Yes.")]))
        event["response"]["status"] = "incomplete"
        reply = [event]
    else:
        other = {"type": "response.output_text.delta", "delta": "Other"}
        reply = [other, _terminal(_complete([_message("Yes.")]))]
    provider = _provider(Peer([reply]))
    _, error = await _drained(provider, _asked())
    await provider.close()

    assert error is not None and error.retryable is False


async def test_a_refusal_is_visible_text_its_end_naming_it() -> None:
    refused = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "refusal", "refusal": "Cannot help."}],
    }
    reply = [
        {"type": "response.refusal.delta", "delta": "Cannot "},
        _terminal(_complete([refused])),
    ]
    provider = _provider(Peer([reply]))
    events, error = await _drained(provider, _asked())
    await provider.close()

    assert error is None
    assert "".join(text for _, text in _pieces(events)) == "Cannot help."
    assert not any(isinstance(event, StreamToolCall) for event in events)
    assert events[-1].metadata["refusal"] == "Cannot help."  # type: ignore[union-attr]


# -- Namespaces ----------------------------------------------------------------


async def test_namespaced_tools_round_trip_with_a_fresh_token_for_each_request() -> None:
    issued: list[str] = []

    async def source() -> str:
        issued.append(f"round-{len(issued)}")
        return issued[-1]

    item = {**_call("one", '{"order":"bread"}'), "namespace": "functions"}
    peer = Peer([[_terminal(_complete([item]))], _answer("Ready"), _answer("Again")])
    provider = _provider(
        peer,
        api_key="unused-static",
        tool_namespace=("functions", "Available tools"),
        token_source=source,
    )
    ran, handler = _counting()
    await _loop(provider, "First", handler)
    await _loop(provider, "Second", handler)
    await provider.close()

    assert ran == [{"order": "bread"}]
    assert peer.authorizations == ["Bearer round-0", "Bearer round-1", "Bearer round-2"]
    for body in peer.bodies:
        [declared] = body["tools"]
        assert declared["type"] == "namespace"
        assert declared["name"] == "functions"
        assert declared["description"] == "Available tools"
        assert declared["tools"][0]["name"] == "lookup"
        for entry in body["input"]:
            if entry.get("type") == "function_call":
                assert entry["namespace"] == "functions"
    assert any(entry.get("type") == "function_call" for entry in peer.bodies[1]["input"])


async def test_a_call_in_an_unknown_namespace_never_runs() -> None:
    item = {**_call("one", '{"order":"bread"}'), "namespace": "unadvertised"}
    provider = _provider(
        Peer([[_terminal(_complete([item]))]]), tool_namespace=("functions", "Available tools")
    )
    ran, handler = _counting()
    with pytest.raises(ProviderError, match="namespace"):
        await _loop(provider, "First", handler)
    await provider.close()

    assert ran == []


async def test_a_single_namespace_the_server_left_out_is_restored_on_replay() -> None:
    reply = [_item_done(0, _call("a", '{"order":"42"}')), _terminal(_complete([]))]
    peer = Peer([reply, _answer("Ready.")])
    provider = _provider(peer, tool_namespace=("functions", "Tools"))
    ran, handler = _counting()
    run = await _loop(provider, "Check.", handler)
    await provider.close()

    assert ran == [{"order": "42"}]
    assert run.text == "Ready."
    assert peer.bodies[1]["input"][1]["namespace"] == "functions"


def test_a_tool_namespace_is_a_name_on_the_responses_api_alone() -> None:
    with pytest.raises(ValueError, match="tool_namespace"):
        OpenAIConfig(api_key=KEY, model="m", api="responses", tool_namespace=("bad name", "d"))
    with pytest.raises(ValueError, match='api="responses"'):
        OpenAIConfig(api_key=KEY, model="m", tool_namespace=("functions", "d"))


# -- Item events ---------------------------------------------------------------


async def test_item_events_fill_an_empty_terminal_output() -> None:
    items = [_reasoning("rs_thin"), _message("Checking."), _call("thin", '{"order":"42"}')]
    first: list[dict[str, Any]] = [{"type": "response.output_text.delta", "delta": "Checking."}]
    # Out of order, and an identical repeat: the output is still the same.
    first += [_item_done(index, items[index]) for index in (2, 0, 1, 2)]
    first.append(_terminal(_complete([])))
    final = [
        {"type": "response.output_item.added", "output_index": 0, "item": {"type": "message"}},
        {"type": "response.output_text.delta", "delta": "Ready."},
        _item_done(0, _message("Ready.")),
        _terminal(_complete([])),
    ]
    peer = Peer([first, final])
    provider = _provider(peer)
    ran, handler = _counting()
    run = await _loop(provider, "Check.", handler)
    await provider.close()

    assert ran == [{"order": "42"}]
    assert "".join(run.said) == "Checking.Ready."
    items_sent = peer.bodies[1]["input"]
    assert items_sent[1:3] == items[:2]
    assert items_sent[3]["call_id"] == "thin"
    assert items_sent[4]["type"] == "function_call_output"


@pytest.mark.parametrize(
    "prefix",
    [
        [_item_done(1, _call("a", "{}"))],
        [{"type": "response.output_item.added", "output_index": 0, "item": _call("a", "{}")}],
        [_item_done(0, _call("a", "{}")), _item_done(0, _call("b", "{}"))],
        [_item_done(4096, _call("a", "{}"))],
    ],
    ids=["gap", "unfinished", "conflict", "index-out-of-bounds"],
)
async def test_inconsistent_item_streams_never_run_tools(prefix: list[dict[str, Any]]) -> None:
    provider = _provider(Peer([[*prefix, _terminal(_complete([]))]]))
    ran, handler = _counting()
    with pytest.raises(ProviderError):
        await _loop(provider, "Check.", handler)
    await provider.close()

    assert ran == []


# -- What is refused before the request ----------------------------------------


async def test_a_tool_name_openai_refuses_is_refused_on_the_responses_api_too() -> None:
    peer = Peer([])
    provider = _provider(peer, base_url=None, model="gpt-5.1")
    tool = AITool(name="files.read", description="Read a file")
    _, error = await _drained(provider, _asked(tools=[tool]))
    await provider.close()

    assert error is not None
    assert error.before_request and not error.retryable
    assert "files.read" in str(error)
    assert peer.requests == []


def _round(output: Any, text: str = "Checking.", name: str = "lookup") -> list[AIMessage]:
    """A conversation whose assistant round keeps *output* for its replay."""
    return [
        AIMessage(role="user", content="Check."),
        AIMessage(
            role="assistant",
            content=[
                AITextPart(text=text),
                AIToolCallPart(id="a", name=name, arguments={"order": "42"}),
            ],
            metadata={"openai.responses.output": output},
        ),
        AIMessage(
            role="tool",
            content=[AIToolResultPart(tool_call_id="a", name=name, result="shipped")],
        ),
    ]


_STORED = [_message("Checking."), _reasoning("rs_1"), _call("a", '{"order":"42"}')]


@pytest.mark.parametrize(
    ("output", "text", "name", "reason"),
    [
        ({"not": "a list"}, "Checking.", "lookup", "invalid Responses output metadata"),
        ([{**_reasoning("rs_1"), "encrypted_content": ""}], "", "lookup", "encrypted"),
        ([{"type": "web_search_call", "id": "ws_1"}], "", "lookup", "unsupported"),
        (_STORED, "Something else.", "lookup", "does not match"),
        (_STORED[:2], "Checking.", "lookup", "does not match"),
        (_STORED, "Checking.", "other", "changed a tool name"),
        (
            [{**_message("Checking."), "role": "user"}, _call("a", "{}")],
            "Checking.",
            "lookup",
            "role",
        ),
    ],
    ids=[
        "not-a-list",
        "reasoning-without-payload",
        "unknown-item",
        "text-changed",
        "call-missing",
        "name-changed",
        "message-not-the-assistant-s",
    ],
)
async def test_what_cannot_go_back_as_it_came_is_refused_before_the_request(
    output: Any, text: str, name: str, reason: str
) -> None:
    peer = Peer([])
    provider = _provider(peer)
    context = AIContext(messages=_round(output, text, name), tools=[LOOKUP])
    _, error = await _drained(provider, context)
    await provider.close()

    assert error is not None
    assert reason in str(error)
    assert error.before_request and not error.retryable
    assert peer.requests == []


async def test_a_call_past_the_round_s_bound_goes_back_no_more() -> None:
    output = [*_STORED, _call("b", '{"order":"43"}')]
    peer = Peer([_answer("Done.")])
    provider = _provider(peer)
    await provider.generate(AIContext(messages=_round(output), tools=[LOOKUP]))
    await provider.close()

    calls = [item for item in peer.bodies[0]["input"] if item.get("type") == "function_call"]
    assert [call["call_id"] for call in calls] == ["a"]


async def test_an_invalid_image_is_reported_before_the_stored_output_is_read() -> None:
    messages = [
        *_round({"not": "a list"}),
        AIMessage(role="user", content=[AIImagePart(url="data:image/png;base64,@@@")]),
    ]
    peer = Peer([])
    provider = _provider(peer)
    _, error = await _drained(provider, AIContext(messages=messages, tools=[LOOKUP]))
    await provider.close()

    assert error is not None
    assert "invalid image part" in str(error)
    assert peer.requests == []


async def test_an_assistant_message_without_stored_output_goes_as_text_and_calls() -> None:
    peer = Peer([_answer("Done.")])
    provider = _provider(peer)
    messages = _round(None)
    messages[1] = messages[1].model_copy(update={"metadata": {}})
    await provider.generate(AIContext(messages=messages, tools=[LOOKUP]))
    await provider.close()

    assert peer.bodies[0]["input"][1:] == [
        {"role": "assistant", "content": "Checking."},
        {
            "type": "function_call",
            "call_id": "a",
            "name": "lookup",
            "arguments": '{"order": "42"}',
        },
        {"type": "function_call_output", "call_id": "a", "output": "shipped"},
    ]


# -- Images, reasoning, schema -------------------------------------------------


async def test_images_go_as_input_images_a_result_s_on_a_user_message_after_it() -> None:
    messages = [
        AIMessage(role="system", content="Earlier instructions."),
        AIMessage(
            role="user",
            content=[AITextPart(text="Describe this image"), AIImagePart(url=PNG)],
        ),
        AIMessage(
            role="assistant",
            content=[AIToolCallPart(id="shot", name="lookup", arguments={})],
        ),
        AIMessage(
            role="tool",
            content=[
                AIToolResultPart(
                    tool_call_id="shot",
                    name="lookup",
                    result=[AITextPart(text="A screenshot."), AIImagePart(url=PNG)],
                )
            ],
        ),
    ]
    peer = Peer([_answer("A square.")])
    provider = _provider(peer)
    await provider.generate(AIContext(messages=messages, tools=[LOOKUP]))
    await provider.close()

    assert peer.bodies[0]["input"] == [
        # Never promoted to instructions: those are the system prompt's.
        {"role": "user", "content": "Earlier instructions."},
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Describe this image"},
                {"type": "input_image", "image_url": PNG},
            ],
        },
        {"type": "function_call", "call_id": "shot", "name": "lookup", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "shot", "output": "A screenshot."},
        {"role": "user", "content": [{"type": "input_image", "image_url": PNG}]},
    ]


async def test_a_reasoning_item_reads_as_thinking_streamed_once() -> None:
    done = _terminal(_complete([_reasoning("rs_1", "Weighing."), _message("42.")]))
    streamed = [
        {"type": "response.reasoning_summary_text.delta", "delta": "Weigh"},
        {"type": "response.reasoning_summary_text.delta", "delta": "ing."},
        {"type": "response.output_text.delta", "delta": "42."},
        done,
    ]
    empty = [{"type": "response.reasoning_summary_text.delta", "delta": ""}, done]
    provider = _provider(Peer([[done], streamed, empty]))
    whole, _ = await _drained(provider, _asked())
    deltas, _ = await _drained(provider, _asked())
    nothing, _ = await _drained(provider, _asked())
    await provider.close()

    assert _pieces(whole) == [("thinking", "Weighing."), ("text", "42.")]
    assert _pieces(deltas) == [("thinking", "Weigh"), ("thinking", "ing."), ("text", "42.")]
    assert _pieces(nothing) == [("thinking", "Weighing."), ("text", "42.")]


@pytest.mark.parametrize(
    ("model", "configured", "turn", "tools", "sent"),
    [
        ("gpt-6.3-astra", "none", None, False, "low"),
        ("gpt-6-luna", "high", None, True, "high"),
        ("gpt-5.1", "high", "low", True, "low"),
        ("gpt-5.1", None, None, False, None),
    ],
)
async def test_the_effort_floor_applies_and_the_tool_turn_locks_do_not(
    model: str, configured: str | None, turn: str | None, tools: bool, sent: str | None
) -> None:
    peer = Peer([_answer("ok")])
    provider = _provider(peer, base_url=None, model=model, reasoning_effort=configured)
    await provider.generate(_asked(tools=[LOOKUP] if tools else [], reasoning_effort=turn))
    await provider.close()

    assert peer.bodies[0].get("reasoning") == (None if sent is None else {"effort": sent})


_VERDICT = {
    "type": "object",
    "properties": {"label": {"type": "string"}},
    "required": ["label"],
    "additionalProperties": False,
}


async def test_a_response_schema_goes_as_the_text_format_and_its_answer_is_checked() -> None:
    peer = Peer([_answer('{"label": "yes"}'), _answer("Yes, it is.")])
    provider = _provider(peer)
    response = await provider.generate(_asked(response_schema=_VERDICT))
    with pytest.raises(ResponseSchemaError):
        await provider.generate(_asked(response_schema=_VERDICT))
    await provider.close()

    assert response.content == '{"label": "yes"}'
    assert peer.bodies[0]["text"] == {
        "format": {"type": "json_schema", "name": "response", "schema": _VERDICT, "strict": True}
    }


async def test_a_response_schema_beside_tools_behind_a_base_url_is_refused_first() -> None:
    peer = Peer([])
    provider = _provider(peer)
    _, error = await _drained(provider, _asked(response_schema=_VERDICT, tools=[LOOKUP]))
    await provider.close()

    assert isinstance(error, ResponseSchemaError)
    assert peer.requests == []


async def test_a_model_served_by_the_responses_api_only_is_served_there() -> None:
    from roomkit.providers.openai.models import MODELS

    model = next(m.id for m in MODELS if "responses_only" in m.capabilities)
    chat = Peer([])
    on_chat = _provider(chat, base_url=None, model=model, api="chat_completions")
    _, refused = await _drained(on_chat, _asked())
    peer = Peer([_answer("ok")])
    on_responses = _provider(peer, base_url=None, model=model)
    response = await on_responses.generate(_asked())
    await on_chat.close()
    await on_responses.close()

    assert refused is not None and refused.before_request
    assert "Responses API only" in str(refused)
    assert 'api="responses"' in str(refused)
    assert chat.requests == []
    assert response.content == "ok"


# -- Chat Completions stays as it was ------------------------------------------


async def test_chat_completions_is_the_default_and_reads_no_round_metadata() -> None:
    chunk = {
        "id": "c",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "fake",
        "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}],
    }
    bodies: list[dict[str, Any]] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/chat/completions"
        bodies.append(json.loads(request.content))
        return httpx2.Response(
            200,
            text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    messages = _round(_STORED)
    plain = [m.model_copy(update={"metadata": {}}) for m in messages]
    for api in ({}, {"api": "chat_completions"}):
        provider = OpenAIAIProvider(
            OpenAIConfig(api_key=KEY, model="fake", base_url=PEER, max_retries=0, **api),
            transport=httpx2.MockTransport(answer),
        )
        for conversation in (messages, plain):
            async for _ in provider.generate_structured_stream(
                AIContext(messages=conversation, tools=[LOOKUP])
            ):
                pass
        await provider.close()

    assert len(bodies) == 4
    assert all(body == bodies[0] for body in bodies)
    assert "input" not in bodies[0] and "store" not in bodies[0]


async def test_the_tool_loop_keeps_the_answer_s_output_on_the_round_s_message() -> None:
    seen: list[AIContext] = []
    peer = Peer([[_terminal(_complete(_STORED))], _answer("Done.")])
    provider = _provider(peer)
    original = provider.generate_structured_stream

    def recording(context: AIContext):  # type: ignore[no-untyped-def]
        seen.append(context.model_copy(deep=True))
        return original(context)

    provider.generate_structured_stream = recording  # type: ignore[method-assign]
    await _loop(provider, "Check.")
    await provider.close()

    [round_message] = [m for m in seen[1].messages if m.role == "assistant"]
    assert round_message.metadata == {"openai.responses.output": _STORED}


# -- A host's token source ------------------------------------------------------


def _chat_stream(text: str) -> str:
    chunk = {
        "id": "c",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "fake",
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": "stop"}],
    }
    return f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"


def _rotating() -> tuple[list[str], Callable[[], Awaitable[str]]]:
    issued: list[str] = []

    async def source() -> str:
        issued.append(f"rotating-token-{len(issued)}")
        return issued[-1]

    return issued, source


def _chat(peer: Peer, **config: Any) -> OpenAIAIProvider:
    return _provider(peer, api="chat_completions", api_key="unused-static", **config)


async def test_a_rotating_source_is_asked_again_and_its_current_token_kept_out_of_errors() -> None:
    issued, source = _rotating()
    failure = {"error": {"message": "credential rotating-token-1 refused"}}
    # A gateway's 200 carrying an error object, to a request not streamed.
    answered = _json_reply({"error": {"message": "credential rotating-token-2 refused"}})
    peer = Peer([_chat_stream("First"), f"data: {json.dumps(failure)}\n\n", answered])
    provider = _chat(peer, token_source=source)
    first, _ = await _drained(provider, _asked("First"))
    _, streamed = await _drained(provider, _asked("Second"))
    with pytest.raises(ProviderError) as whole:
        await provider.generate(_asked("Third"))
    await provider.close()

    assert _pieces(first) == [("text", "First")]
    assert streamed is not None
    assert "rotating-token-1" not in _shown(streamed)
    assert "[***]" in str(streamed)
    assert "rotating-token-2" not in _shown(whole.value)
    assert peer.authorizations == [f"Bearer {token}" for token in issued]
    assert issued == ["rotating-token-0", "rotating-token-1", "rotating-token-2"]


async def test_each_try_of_a_request_asks_the_source_again() -> None:
    _, source = _rotating()
    busy = httpx2.Response(503, json={}, headers={"retry-after-ms": "1"})
    peer = Peer([busy, [_terminal(_complete([_message("Recovered")]))]])
    provider = _provider(peer, api_key="unused-static", token_source=source, max_retries=1)
    response = await provider.generate(_asked("Hello"))
    await provider.close()

    assert response.content == "Recovered"
    assert peer.authorizations == ["Bearer rotating-token-0", "Bearer rotating-token-1"]


@pytest.mark.parametrize("api", ["chat_completions", "responses"])
async def test_a_failed_source_never_falls_back_to_the_key_and_sends_nothing(api: str) -> None:
    async def refused() -> str:
        raise ProviderError("the provider account must sign in again")

    peer = Peer([])
    provider = _provider(peer, api=api, api_key="unused-static", token_source=refused)
    with pytest.raises(ProviderError, match="sign in again") as raised:
        await provider.generate(_asked("Hello"))
    _, streamed = await _drained(provider, _asked("Hello"))
    await provider.close()

    assert raised.value.before_request and not raised.value.retryable
    assert streamed is not None and streamed.before_request
    assert peer.requests == []


@pytest.mark.parametrize("token", ["", None, RuntimeError("keychain locked")])
async def test_a_source_that_gives_no_token_sends_nothing(token: Any) -> None:
    async def source() -> Any:
        if isinstance(token, Exception):
            raise token
        return token

    peer = Peer([])
    provider = _provider(peer, api_key=None, token_source=source)
    with pytest.raises(ProviderError, match="the token source gave no token") as raised:
        await provider.generate(_asked("Hello"))
    await provider.close()

    assert raised.value.before_request and not raised.value.retryable
    assert peer.requests == []


async def test_a_configured_authorization_replaces_the_token_of_a_source() -> None:
    issued, source = _rotating()
    peer = Peer([_chat_stream("First")])
    provider = _chat(
        peer, token_source=source, default_headers={"authorization": "Custom host-made"}
    )
    events, error = await _drained(provider, _asked("First"))
    await provider.close()

    assert error is None and _pieces(events) == [("text", "First")]
    assert peer.authorizations == ["Custom host-made"]
    assert issued == []


async def test_a_status_error_echoing_the_token_is_kept_out_of_the_failure_and_its_chain() -> None:
    token = "tok-echoed-0123456789"

    async def source() -> str:
        return token

    unauthorized = httpx2.Response(401, json={"error": {"message": f"Bad token {token}"}})
    peer = Peer([unauthorized, httpx2.Response(401, json={"error": {"message": token}})])
    provider = _provider(peer, api_key=None, token_source=source)
    with pytest.raises(ProviderError) as raised:
        await provider.generate(_asked())
    with pytest.raises(ProviderError) as listed:
        await provider.list_models()
    await provider.close()

    assert raised.value.status_code == 401
    assert token not in _shown(raised.value)
    assert raised.value.__cause__ is None
    assert token not in _shown(listed.value)
    assert listed.value.status_code == 401


class _Dialled(httpx2.AsyncBaseTransport):
    """The real network transport, keeping each request handed to it."""

    def __init__(self) -> None:
        self.requests: list[httpx2.Request] = []
        self._real = httpx2.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return await self._real.handle_async_request(request)

    async def aclose(self) -> None:
        await self._real.aclose()


@pytest.fixture
async def loopback() -> AsyncIterator[str]:
    """The base URL of a local server on the real network stack, which hangs
    up on whoever connects."""

    async def hang_up(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writer.close()

    server = await asyncio.start_server(hang_up, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}/v1"
    server.close()
    await server.wait_closed()


def _sourcing(
    token: str, api: str, transport: httpx2.AsyncBaseTransport, base_url: str = PEER
) -> OpenAIAIProvider:
    """A provider on *api* whose token source always gives *token*."""

    async def source() -> str:
        return token

    config = OpenAIConfig(
        model="fake-model", base_url=base_url, api=api, max_retries=0, token_source=source
    )
    return OpenAIAIProvider(config, transport=transport)


async def _raised(call: Awaitable[Any]) -> BaseException:
    """The exception *call* fails with."""
    try:
        await call
    except Exception as exc:
        return exc
    raise AssertionError("the call did not fail")


SECRET = "tok-not-a-header-0123456789"


@pytest.mark.parametrize("api", ["responses", "chat_completions"])
@pytest.mark.parametrize(
    ("token", "fault"),
    [
        (f"{SECRET}\n", "it starts or ends with whitespace"),
        (f"{SECRET}\r\nX-Injected: 1", "it holds a control character"),
        (f" {SECRET}", "it starts or ends with whitespace"),
        (f"{SECRET}\tx", "it holds a control character"),
        (f"{SECRET}-é", "it holds a character outside visible ASCII"),
    ],
    ids=["newline", "header-injection", "leading-space", "tab", "non-ascii"],
)
async def test_a_token_that_is_no_header_value_is_refused_before_any_request(
    api: str, token: str, fault: str, loopback: str
) -> None:
    transport = _Dialled()
    provider = _sourcing(token, api, transport, base_url=loopback)
    whole = await _raised(provider.generate(_asked()))
    _, streamed = await _drained(provider, _asked())
    listed = await _raised(provider.list_models())
    await provider.close()

    assert transport.requests == []
    for error in (whole, streamed, listed):
        assert isinstance(error, ProviderError)
        assert error.before_request and not error.retryable
        assert str(error).endswith(f"a token that is not a valid HTTP header value: {fault}")
        assert SECRET not in _shown(error)


@pytest.mark.parametrize("api", ["responses", "chat_completions"])
async def test_a_transport_failure_repeating_the_token_is_raised_without_its_chain(
    api: str,
) -> None:
    token = "tok-repeated-0123456789"

    def refuse(request: httpx2.Request) -> httpx2.Response:
        # A transport whose failure repeats the request's header, as h11's does.
        value = request.headers["authorization"].encode()
        raise httpx2.LocalProtocolError(f"Illegal header value {value!r}")

    provider = _sourcing(token, api, httpx2.MockTransport(refuse))
    whole = await _raised(provider.generate(_asked()))
    _, streamed = await _drained(provider, _asked())
    listed = await _raised(provider.list_models())
    await provider.close()

    for error in (whole, streamed, listed):
        assert isinstance(error, ProviderError) and error.retryable
        assert error.__cause__ is None
        assert token not in _shown(error)


def test_a_config_needs_a_key_or_a_source_and_never_shows_the_source() -> None:
    async def source() -> str:
        return "tok"

    with pytest.raises(ValueError, match="api_key or a token_source"):
        OpenAIConfig(model="m")
    config = OpenAIConfig(model="m", token_source=source)
    assert config.api_key is None
    assert "token_source" not in repr(config)
    assert "token_source" not in config.model_dump()
    assert "token_source" not in OpenAIConfig.model_json_schema()["properties"]
    assert config.api == "chat_completions"
