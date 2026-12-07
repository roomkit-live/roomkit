"""What an MCP server asks before it answers, beside what the conformance
scenarios ``mcp-host/`` pin: the handler's task, its failures, the bounds and
the words of a refusal (RFC §21.2, RMK-2621)."""

from __future__ import annotations

import asyncio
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
from roomkit.providers.ai import AIResponse, AIToolCall, MockAIProvider
from roomkit.tools import MCPAnswer, MCPQuestion, MCPToolProvider, current_tool_call

_ORDERS_SERVER = Path(__file__).parents[2] / "examples" / "mcp_servers" / "orders_server.py"
_FORM = {"type": "object", "properties": {"pin": {"type": "integer"}}, "required": ["pin"]}
_DONE = {"resultType": "complete", "content": [{"type": "text", "text": "done"}]}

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
) -> AsyncGenerator[MCPToolProvider]:
    """A provider whose server answers a call of ``pay`` with *first*, then
    each request made again with what *then* scripts: the parameters it
    expects beside the call's, and its answer."""
    called = {"name": "pay", "arguments": {}}
    replies = [{"method": "tools/call", "params": called, "result": first}]
    for reply in then:
        answer = {key: reply[key] for key in ("result", "hold") if key in reply}
        params = called | {key: reply[key] for key in reply if key not in answer}
        replies.append({"method": "tools/call", "params": params} | answer)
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
        (_question(), {}, "it breaks the form's schema (required)"),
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
    """The person gave the value to the server, and the model reads the error."""
    async with _asking(_asks(question), _answering(MCPAnswer.accept(content))) as mcp:
        with pytest.raises(RuntimeError) as refused:
            await mcp.call_tool("pay", {})
    assert str(refused.value) == (
        f"The answer to the MCP server's question for tool pay is not sent: {why}"
    )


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


async def test_requests_made_again_for_a_state_share_one_bound() -> None:
    """A server that only asks to be called again cannot hold a call past its
    bound, though it answers each request at once: the pauses count."""
    states = [{"requestState": "again", "result": _asks(state="again")}] * 2
    async with _asking(_asks(state="again"), None, *states) as mcp:
        # Pauses of 50, 100 then 200 ms: the bound falls in the third.
        with pytest.raises(TimeoutError):
            await mcp.call_tool("pay", {}, timeout=0.25)


async def test_an_agent_s_tool_call_asks_the_person_of_its_room() -> None:
    """The whole way, with a server of the MCP SDK: the model calls, the server
    asks, the host answers in the call's context, the model reads the result."""
    asked: list[tuple[str | None, MCPQuestion]] = []

    async def handler(question: MCPQuestion) -> MCPAnswer:
        call = current_tool_call()
        asked.append((call.room_id if call else None, question))
        return MCPAnswer.accept({"reason": "too late"})

    tool_call = AIToolCall(id="1", name="cancel_order", arguments={"order": "A-1"})
    model = MockAIProvider(
        ai_responses=[
            AIResponse(content="", finish_reason="tool_calls", tool_calls=[tool_call]),
            AIResponse(content="Cancelled.", finish_reason="stop"),
        ]
    )
    async with MCPToolProvider.from_command(
        sys.executable, [str(_ORDERS_SERVER)], question_handler=handler
    ) as mcp:
        kit = RoomKit()
        kit.register_channel(AIChannel("support", provider=model, tools=[mcp]))
        kit.register_channel(WebSocketChannel("customer"))
        await kit.create_room(room_id="room")
        await kit.attach_channel("room", "customer")
        await kit.attach_channel("room", "support", category=ChannelCategory.INTELLIGENCE)
        content = TextContent(body="Cancel A-1")
        await kit.process_inbound(
            InboundMessage(channel_id="customer", sender_id="ana", content=content)
        )
        await kit.close()

    [(room, question)] = asked
    assert (room, question.server, question.tool) == ("room", sys.executable, "cancel_order")
    assert question.message == "Why do you cancel order A-1?"
    assert question.schema is not None and "reason" in question.schema["properties"]
    assert "Order A-1 is cancelled (too late)." in str(model.calls[1].messages)
