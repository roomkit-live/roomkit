"""A tool call an MCP server answers with a task, beside what the conformance
scenarios ``mcp-host/`` pin: a call cut short, a provider that closes, the
bound of an agent's call and the words of a failure (RFC §21.2, RMK-2624)."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from tests.conformance._mcp_peer import MCPPeer
from tests.tools.mcp_agent_turn import agent_turn

from roomkit.providers.ai import AITool
from roomkit.tools import MCPAnswer, MCPQuestion, MCPToolProvider, _mcp_tasks, mcp
from roomkit.tools._mcp_tasks import _interval

_REPORTS_SERVER = Path(__file__).parents[2] / "examples" / "mcp_servers" / "reports_server.py"

_FORM = {"type": "object", "properties": {"sure": {"type": "boolean"}}}
_QUESTION = {
    "method": "elicitation/create",
    "params": {"message": "Are you sure?", "requestedSchema": _FORM},
}
_DONE = {"resultType": "complete", "content": [{"type": "text", "text": "42 pages"}]}
_ACKNOWLEDGED = {"result": {"resultType": "complete"}}

Handler = Callable[[MCPQuestion], Awaitable[MCPAnswer]]


def _task(status: str, every: int = 1, **more: Any) -> dict[str, Any]:
    return {"resultType": "complete", "status": status, "pollIntervalMs": every} | more


def _given(every: int = 1) -> dict[str, Any]:
    return _task("working", every) | {"resultType": "task", "taskId": "t"}


@asynccontextmanager
async def _running(
    *then: tuple[str, dict[str, Any]],
    every: int = 1,
    handler: Handler | None = None,
    listed: dict[str, Any] | None = None,
) -> AsyncGenerator[tuple[MCPToolProvider, MCPPeer]]:
    """A provider whose server answers a call of ``report`` with a task, then
    the requests about it with what *then* scripts: each one's method, and its
    answer. *listed* is the tool as the server lists it, when it does."""
    replies: list[dict[str, Any]] = []
    if listed is not None:
        listing = {"tools": [listed], "ttlMs": 60000, "cacheScope": "private"}
        replies.append({"method": "tools/list", "result": listing | {"resultType": "complete"}})
    call = {"name": "report", "arguments": {}}
    replies.append({"method": "tools/call", "params": call, "result": _given(every)})
    for method, answer in then:
        replies.append({"method": method, "params": {"taskId": "t"}} | answer)
    async with MCPPeer({"era": "2026-07-28", "replies": replies}) as peer:
        peer.tool_call = peer.discovery = True
        provider = MCPToolProvider.from_url(
            peer.url, discover=listed is not None, label="office", question_handler=handler
        )
        async with provider:
            yield provider, peer
    assert peer.problems == []
    sent = [request["method"] for request in peer.requests if "/" in request["method"]]
    assert sent[1:] == [reply["method"] for reply in replies]


async def _asked_for(peer: MCPPeer, method: str) -> None:
    """Wait until *peer* has read a request of *method*."""
    async with asyncio.timeout(5):
        while all(request["method"] != method for request in peer.requests):
            await asyncio.sleep(0.005)


async def test_a_cancelled_caller_s_task_is_cancelled() -> None:
    held = ("tasks/get", {"hold": True})
    async with _running(held, ("tasks/cancel", _ACKNOWLEDGED)) as (provider, peer):
        call = asyncio.create_task(provider.call_tool("report", {}))
        await _asked_for(peer, "tasks/get")
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        # At once, not when the provider closes.
        await _asked_for(peer, "tasks/cancel")


async def test_a_call_cancelled_while_a_person_is_asked_cancels_its_task() -> None:
    asked, ended = asyncio.Event(), asyncio.Event()

    async def handler(_question: MCPQuestion) -> MCPAnswer:
        asked.set()
        try:
            await asyncio.Event().wait()
        finally:
            ended.set()
        raise AssertionError("never answered")

    asks = {"result": _task("input_required", inputRequests={"a": _QUESTION})}
    script = (("tasks/get", asks), ("tasks/cancel", _ACKNOWLEDGED))
    async with _running(*script, handler=handler) as (provider, _peer):
        call = asyncio.create_task(provider.call_tool("report", {}))
        await asyncio.wait_for(asked.wait(), 5)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
    assert ended.is_set()


async def test_a_handler_that_raises_fails_the_call_and_cancels_its_task() -> None:
    async def handler(_question: MCPQuestion) -> MCPAnswer:
        raise LookupError("nobody is there")

    asks = {"result": _task("input_required", inputRequests={"a": _QUESTION})}
    script = (("tasks/get", asks), ("tasks/cancel", _ACKNOWLEDGED))
    async with _running(*script, handler=handler) as (provider, _peer):
        with pytest.raises(LookupError, match="nobody is there"):
            await provider.call_tool("report", {})


async def test_a_provider_that_closes_cancels_the_tasks_it_follows() -> None:
    """The server is told on the connection that closes, once, and the call
    ends then, as one of a provider that is not connected."""
    cancelled = ("tasks/cancel", _ACKNOWLEDGED)
    async with _running(cancelled, every=60000) as (provider, peer):
        call = asyncio.create_task(provider.call_tool("report", {}))
        await _asked_for(peer, "tools/call")
        async with asyncio.timeout(5):
            while not provider._tasks._running:
                await asyncio.sleep(0.005)
    with pytest.raises(RuntimeError, match="is not connected"):
        await asyncio.wait_for(call, 5)


async def test_a_server_silent_about_a_cancel_does_not_hold_the_closing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_mcp_tasks, "_CANCEL_TIME", 0.05)
    async with asyncio.timeout(5):
        async with _running(("tasks/cancel", {"hold": True}), every=60000) as (provider, _peer):
            with pytest.raises(TimeoutError):
                await provider.call_tool("report", {}, timeout=0.3)


async def _reopened_while_a_person_answers(*replies: dict[str, Any]) -> str:
    """What a call of ``report`` returns when its provider is closed and
    entered again before the person asked a question declines it."""
    asked, entered = asyncio.Event(), asyncio.Event()

    async def handler(_question: MCPQuestion) -> MCPAnswer:
        asked.set()
        await entered.wait()
        return MCPAnswer.decline()

    async with MCPPeer({"era": "2026-07-28", "replies": list(replies)}) as peer:
        peer.tool_call = True
        provider = MCPToolProvider.from_url(peer.url, discover=False, question_handler=handler)
        async with provider:
            calling = asyncio.create_task(provider.call_tool("report", {}))
            await asyncio.wait_for(asked.wait(), 5)
        async with provider:
            entered.set()
            await asyncio.wait([calling], timeout=5)
    assert peer.problems == []
    return calling.result()


async def test_a_task_is_followed_on_the_connection_that_gave_it() -> None:
    """The answer goes out on the new connection, which gives the task."""
    call = {"name": "report", "arguments": {}}
    declined = {"inputResponses": {"a": {"action": "decline"}}}
    asks = {"resultType": "input_required", "inputRequests": {"a": _QUESTION}}
    done = _task("completed", result=_DONE)
    answer = await _reopened_while_a_person_answers(
        {"method": "tools/call", "params": call, "result": asks},
        {"method": "tools/call", "params": call | declined, "result": _given()},
        {"method": "tasks/get", "params": {"taskId": "t"}, "result": done},
    )
    assert answer == "42 pages"


async def test_a_task_is_not_followed_on_another_connection() -> None:
    """The closing had the server told to cancel it."""
    asks = _task("input_required", inputRequests={"a": _QUESTION})
    with pytest.raises(RuntimeError, match="is not connected"):
        await _reopened_while_a_person_answers(
            {
                "method": "tools/call",
                "params": {"name": "report", "arguments": {}},
                "result": _given(),
            },
            {"method": "tasks/get", "params": {"taskId": "t"}, "result": asks},
            {"method": "tasks/cancel", "params": {"taskId": "t"}} | _ACKNOWLEDGED,
        )


async def test_a_task_s_result_is_checked_against_the_tool_s_output_schema() -> None:
    schema = {"type": "object", "properties": {"pages": {"type": "integer"}}}
    listed = {"name": "report", "inputSchema": {"type": "object"}, "outputSchema": schema}
    broken = _task("completed", result=_DONE | {"structuredContent": {"pages": "many"}})
    async with _running(("tasks/get", {"result": broken}), listed=listed) as (provider, _peer):
        with pytest.raises(RuntimeError, match="pages"):
            await provider.call_tool("report", {})


@pytest.mark.parametrize(
    ("task", "words"),
    [
        (
            _task("cancelled", statusMessage="stopped by an operator"),
            "The MCP server cancelled the task of tool report: stopped by an operator",
        ),
        (_task("cancelled"), "The MCP server cancelled the task of tool report"),
        (
            _task("completed"),
            "The MCP server gives a wrong task for tool report: it is completed without a result",
        ),
        (
            _task("completed", result={"structuredContent": {}}),
            "The MCP server gives a wrong task for tool report: its result is none of a tool",
        ),
    ],
)
async def test_a_task_without_a_result_says_why(task: dict[str, Any], words: str) -> None:
    async with _running(("tasks/get", {"result": task})) as (provider, _peer):
        with pytest.raises(RuntimeError) as failed:
            await provider.call_tool("report", {})
    assert str(failed.value) == words


async def test_a_server_of_the_sdk_runs_an_agent_s_call_as_a_task() -> None:
    """``examples/mcp_tasks.py``'s server."""
    async with MCPToolProvider.from_command(sys.executable, [str(_REPORTS_SERVER)]) as provider:
        calls = await agent_turn("write_report", {"months": 0}, tools=[provider])
    assert "The report of the last 0 month(s) is ready: 0 pages." in str(calls[1].messages)


async def test_an_agent_s_call_lasts_as_long_as_its_channel_lets_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ``timeout`` a host's own call has by default is not an agent's
    (RMK-2623)."""
    monkeypatch.setitem(MCPToolProvider.call_tool_result.__kwdefaults__, "timeout", 0.05)
    monkeypatch.setattr(mcp, "_DEFAULT_CALL_TIMEOUT", 0.05)
    script = [("tasks/get", {"result": _task("working", 100)})]
    script.append(("tasks/get", {"result": _task("completed", result=_DONE)}))
    async with _running(*script) as (provider, _peer):
        calls = await agent_turn(
            "report",
            {},
            tools=[AITool(name="report", description="Write the report.")],
            tool_handler=provider.as_tool_handler(gate_discovery=False),
            tool_timeouts={"report": 5},
        )
    assert "42 pages" in str(calls[1].messages)


async def test_the_channel_s_bound_on_a_tool_cancels_its_task() -> None:
    async with _running(("tasks/cancel", _ACKNOWLEDGED), every=60000) as (provider, _peer):
        calls = await agent_turn(
            "report",
            {},
            tools=[AITool(name="report", description="Write the report.")],
            tool_handler=provider.as_tool_handler(gate_discovery=False),
            tool_timeouts={"report": 0.3},
        )
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("given", "seconds"),
    [
        ({"pollIntervalMs": 2500}, 2.5),
        ({"pollIntervalMs": 0}, 0.05),
        ({"pollIntervalMs": -1}, 0.05),
        ({}, 1),
        ({"pollIntervalMs": None}, 1),
        ({"pollIntervalMs": "5"}, 1),
        ({"pollIntervalMs": True}, 1),
        ({"pollIntervalMs": float("nan")}, 1),
        ({"pollIntervalMs": 10**400}, sys.float_info.max / 1000),
        ({"pollIntervalMs": -(10**400)}, 0.05),
    ],
)
def test_the_server_s_interval_is_kept_within_reason(given: Any, seconds: float) -> None:
    assert _interval(given, 1) == seconds


async def test_a_host_s_own_request_about_a_task_names_it_in_its_header() -> None:
    """The peer checks ``Mcp-Name`` on each request."""
    script = {"method": "tasks/get", "params": {"taskId": "t"}, "result": _task("working")}
    async with (
        MCPPeer({"era": "2026-07-28", "replies": [script]}) as peer,
        MCPToolProvider.from_url(peer.url, discover=False) as provider,
    ):
        assert (await provider.request("tasks/get", {"taskId": "t"}))["status"] == "working"
    assert peer.problems == []
