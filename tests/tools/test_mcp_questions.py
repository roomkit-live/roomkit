"""What an MCP server asks before it answers, beside what the conformance
scenarios ``mcp-host/`` pin: the handler's task, its failures, the bounds and
the words of a refusal (RFC §21.2, RMK-2621)."""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from tests.conformance._mcp_peer import MCPPeer

from roomkit import (
    AIChannel,
    ChannelCategory,
    InboundMessage,
    RoomKit,
    TextContent,
    WebSocketChannel,
)
from roomkit.providers.ai import AIResponse, AITool, AIToolCall, MockAIProvider
from roomkit.tools import MCPAnswer, MCPQuestion, MCPToolProvider, current_tool_call
from roomkit.tools._mcp_questions import InputRequired, Questions, Retry, Subject

_ORDERS_SERVER = Path(__file__).parents[2] / "examples" / "mcp_servers" / "orders_server.py"
_FORM = {"type": "object", "properties": {"pin": {"type": "integer"}}, "required": ["pin"]}
_DONE = {"resultType": "complete", "content": [{"type": "text", "text": "done"}]}

_CALL = ("tools/call", {"name": "pay", "arguments": {}})
_READ = ("resources/read", {"uri": "file:///bill"})

Handler = Callable[[MCPQuestion], Awaitable[MCPAnswer]]


def _question(message: str = "Your pin?", schema: Any = None, **params: Any) -> dict[str, Any]:
    asked = {"message": message} | (params or {"requestedSchema": schema or _FORM})
    return {"method": "elicitation/create", "params": asked}


def _asks(*questions: dict[str, Any], state: str | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"resultType": "input_required"}
    if questions:
        result["inputRequests"] = {str(at): each for at, each in enumerate(questions)}
    return result | ({} if state is None else {"requestState": state})


@asynccontextmanager
async def _asking(
    first: dict[str, Any],
    handler: Handler | None,
    *then: dict[str, Any],
    label: str | None = "bank",
    request: tuple[str, dict[str, Any]] = _CALL,
) -> AsyncGenerator[MCPToolProvider]:
    """A provider whose server answers *request*, a call of ``pay``, with
    *first*, then each request made again with what *then* scripts: the
    parameters it expects beside the first's, and its answer."""
    method, asked = request
    replies = [{"method": method, "params": asked, "result": first}]
    for reply in then:
        answer = {key: reply[key] for key in ("result", "hold") if key in reply}
        params = asked | {key: reply[key] for key in reply if key not in answer}
        replies.append({"method": method, "params": params} | answer)
    async with MCPPeer({"era": "2026-07-28", "replies": replies}) as peer:
        peer.tool_call = True
        provider = MCPToolProvider.from_url(
            f"{peer.url}?key=secret", discover=False, label=label, question_handler=handler
        )
        async with provider:
            yield provider
    assert peer.problems == []


def _answering(answer: Any) -> Handler:
    async def handler(_question: MCPQuestion) -> MCPAnswer:
        return answer

    return handler


_PIN = {"inputResponses": {"0": {"action": "accept", "content": {"pin": 1234}}}}


async def test_a_server_without_a_label_is_named_by_its_host_alone() -> None:
    """A person reads who asks: not the URL's query, which may hold a key."""
    asked: list[MCPQuestion] = []

    async def handler(question: MCPQuestion) -> MCPAnswer:
        asked.append(question)
        return MCPAnswer.accept({"pin": 1234})

    async with _asking(_asks(_question()), handler, _PIN | {"result": _DONE}, label=None) as mcp:
        assert await mcp.call_tool("pay", {}) == "done"
    assert asked[0].server.startswith("127.0.0.1:")
    assert "secret" not in asked[0].server and "mcp" not in asked[0].server


@pytest.mark.parametrize(
    ("question", "content", "why"),
    [
        (_question(), {"pin": "hunter2"}, "field pin breaks the form's schema (type)"),
        (_question(), {}, "field pin breaks the form's schema (required)"),
        (
            _question(schema={"type": "object", "maxProperties": 1}),
            {"pin": 1234, "name": "hunter2"},
            "it breaks the form's schema (maxProperties)",
        ),
        (
            _question(schema={"type": "object"}),
            {"pin": ["hunter2", 1]},
            "field pin is neither a text, a number, a boolean nor a list of texts",
        ),
        (
            _question(schema={"type": "object"}),
            {"pin": float("nan")},
            "field pin is neither a text, a number, a boolean nor a list of texts",
        ),
        (
            _question(mode="url", url="https://example.com/"),
            {"pin": "hunter2"},
            "a page to open takes no content",
        ),
    ],
)
async def test_a_refused_answer_names_the_field_and_never_its_value(
    question: dict[str, Any], content: dict[str, Any], why: str
) -> None:
    """The person gave the value to the server, not to who reads the error."""
    async with _asking(_asks(question), _answering(MCPAnswer.accept(content))) as mcp:
        with pytest.raises(RuntimeError) as refused:
            await mcp.call_tool("pay", {})
    assert str(refused.value) == (
        f"The answer to the MCP server's question for tool pay is not sent: {why}"
    )


async def test_an_answer_the_engine_fails_on_is_in_no_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """``jsonschema`` shows the value in the error of a type it does not know,
    which a reference reaches past the schema's reading."""
    schema = {
        "type": "object",
        "properties": {"pin": {"$ref": "#/x-types/pin"}},
        "x-types": {"pin": {"type": "bogus"}},
    }
    answer = _answering(MCPAnswer.accept({"pin": "hunter2"}))
    with caplog.at_level(logging.DEBUG, logger="roomkit"):
        async with _asking(_asks(_question(schema=schema)), answer) as mcp:
            with pytest.raises(RuntimeError, match="a form's schema is invalid") as refused:
                await mcp.call_tool("pay", {})
    assert "it cannot be applied" in caplog.text
    assert "hunter2" not in caplog.text
    assert refused.value.__cause__ is None


@pytest.mark.parametrize(
    ("result", "words"),
    [
        (
            _asks({"method": "sampling/createMessage", "params": {}}),
            "The MCP server asks for sampling/createMessage to answer tool pay, "
            "which the provider does not answer",
        ),
        (
            _asks(_question(mode="url", url="file:///etc/passwd")),
            "The MCP server asks wrongly for input to answer tool pay: "
            "a page to open has no http or https URL",
        ),
        (
            _asks(_question(mode="voice")),
            "The MCP server asks wrongly for input to answer tool pay: "
            "a question is neither a form nor a page",
        ),
        (
            _asks(_question(schema={"$ref": "#/absent"})),
            "The MCP server asks wrongly for input to answer tool pay: "
            "a form's schema is invalid: ",
        ),
    ],
)
async def test_a_question_the_host_is_not_asked_says_why(
    result: dict[str, Any], words: str
) -> None:
    async with _asking(result, _answering(None)) as mcp:
        with pytest.raises(RuntimeError) as refused:
            await mcp.call_tool("pay", {})
    assert str(refused.value).startswith(words)


async def test_a_question_without_a_handler_names_the_missing_option() -> None:
    async with _asking(_asks(_question()), None) as mcp:
        with pytest.raises(RuntimeError, match="the provider has no question_handler"):
            await mcp.call_tool("pay", {})


async def test_what_the_handler_raises_fails_the_call() -> None:
    async def handler(_question: MCPQuestion) -> MCPAnswer:
        raise LookupError("nobody is there")

    async with _asking(_asks(_question()), handler) as mcp:
        with pytest.raises(LookupError, match="nobody is there"):
            await mcp.call_tool("pay", {})


async def test_a_handler_returning_anything_but_an_answer_fails_the_call() -> None:
    async with _asking(_asks(_question()), _answering({"pin": 1234})) as mcp:
        with pytest.raises(TypeError, match="returns an MCPAnswer, not dict"):
            await mcp.call_tool("pay", {})


async def test_what_the_handler_does_to_the_form_does_not_change_its_check() -> None:
    async def handler(question: MCPQuestion) -> MCPAnswer:
        assert question.schema is not None
        question.schema["required"].clear()
        return MCPAnswer.accept({})

    async with _asking(_asks(_question()), handler) as mcp:
        with pytest.raises(RuntimeError, match="required"):
            await mcp.call_tool("pay", {})


async def test_a_call_cancelled_while_a_person_is_asked_ends_the_question() -> None:
    asked, ended = asyncio.Event(), asyncio.Event()

    async def handler(_question: MCPQuestion) -> MCPAnswer:
        asked.set()
        try:
            await asyncio.Event().wait()
        finally:
            ended.set()
        raise AssertionError("never answered")

    async with _asking(_asks(_question()), handler) as mcp:
        call = asyncio.create_task(mcp.call_tool("pay", {}))
        await asyncio.wait_for(asked.wait(), 5)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        assert ended.is_set()


@pytest.mark.parametrize("request_", [_CALL, _READ], ids=["call", "read"])
async def test_a_provider_closed_while_a_person_is_asked_fails_the_call(
    request_: tuple[str, dict[str, Any]],
) -> None:
    asked, answered = asyncio.Event(), asyncio.Event()

    async def handler(_question: MCPQuestion) -> MCPAnswer:
        asked.set()
        await answered.wait()
        return MCPAnswer.decline()

    async with _asking(_asks(_question()), handler, request=request_) as mcp:
        sent = mcp.call_tool("pay", {}) if request_ is _CALL else mcp.read_resource("file:///bill")
        call = asyncio.create_task(sent)
        await asyncio.wait_for(asked.wait(), 5)
    answered.set()
    with pytest.raises(RuntimeError, match="MCPToolProvider is not connected"):
        await call


async def test_the_request_made_after_an_answer_has_the_whole_bound() -> None:
    """Not what the server's first answer left of it."""
    lefts: list[float] = []

    async def send(_retry: Retry, left: float) -> str | InputRequired:
        lefts.append(left)
        if len(lefts) > 1:
            return "paid"
        await asyncio.sleep(0.05)
        return InputRequired({"0": _question()}, None)

    questions = Questions("bank", _answering(MCPAnswer.decline()))
    assert await questions.settled(send, Subject(tool="pay"), 10) == "paid"
    assert lefts == pytest.approx([10, 10], abs=0.04)


async def test_a_call_without_a_bound_is_answered() -> None:
    again = {"requestState": "again", "result": _DONE}
    async with _asking(_asks(state="again"), None, again) as mcp:
        assert await mcp.call_tool("pay", {}, timeout=None) == "done"  # type: ignore[arg-type]


async def test_requests_made_again_for_a_state_share_one_bound() -> None:
    """A server that only asks to be called again cannot hold a call past its
    bound, though it answers each request at once: the pauses count."""
    states = [{"requestState": "again", "result": _asks(state="again")}] * 2
    async with _asking(_asks(state="again"), None, *states) as mcp:
        # Pauses of 50, 100 then 200 ms: the bound falls in the third.
        with pytest.raises(TimeoutError):
            await mcp.call_tool("pay", {}, timeout=0.25)


async def _agent_turn(tool: str, arguments: dict[str, Any], **channel: Any) -> list[Any]:
    """The requests of a model that calls *tool* once, in the room ``room``."""
    tool_call = AIToolCall(id="1", name=tool, arguments=arguments)
    model = MockAIProvider(
        ai_responses=[
            AIResponse(content="", finish_reason="tool_calls", tool_calls=[tool_call]),
            AIResponse(content="Done.", finish_reason="stop"),
        ]
    )
    kit = RoomKit()
    kit.register_channel(AIChannel("support", provider=model, **channel))
    kit.register_channel(WebSocketChannel("customer"))
    await kit.create_room(room_id="room")
    await kit.attach_channel("room", "customer")
    await kit.attach_channel("room", "support", category=ChannelCategory.INTELLIGENCE)
    content = TextContent(body="Please")
    await kit.process_inbound(
        InboundMessage(channel_id="customer", sender_id="ana", content=content)
    )
    await kit.close()
    return model.calls


async def test_an_agent_s_tool_call_asks_the_person_of_its_room() -> None:
    """The whole way, with a server of the MCP SDK: the model calls, the server
    asks, the host answers in the call's context, the model reads the result."""
    asked: list[tuple[str | None, MCPQuestion]] = []

    async def handler(question: MCPQuestion) -> MCPAnswer:
        call = current_tool_call()
        asked.append((call.room_id if call else None, question))
        return MCPAnswer.accept({"reason": "too late"})

    async with MCPToolProvider.from_command(
        sys.executable, [str(_ORDERS_SERVER)], question_handler=handler
    ) as mcp:
        calls = await _agent_turn("cancel_order", {"order": "A-1"}, tools=[mcp])
    [(room, question)] = asked
    assert (room, question.server, question.tool) == ("room", sys.executable, "cancel_order")
    assert question.message == "Why do you cancel order A-1?"
    assert question.schema is not None and "reason" in question.schema["properties"]
    assert "Order A-1 is cancelled (too late)." in str(calls[1].messages)


async def test_the_channel_s_bound_on_a_tool_covers_the_person_s_time() -> None:
    ended = asyncio.Event()

    async def handler(_question: MCPQuestion) -> MCPAnswer:
        try:
            await asyncio.Event().wait()
        finally:
            ended.set()
        raise AssertionError("never answered")

    async with _asking(_asks(_question()), handler) as mcp:
        turn = _agent_turn(
            "pay",
            {},
            tools=[AITool(name="pay", description="Pay.")],
            tool_handler=mcp.as_tool_handler(gate_discovery=False),
            tool_timeouts={"pay": 0.2},
        )
        calls = await asyncio.wait_for(turn, 10)
    assert ended.is_set()
    assert len(calls) == 2
