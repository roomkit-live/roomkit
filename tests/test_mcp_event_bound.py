"""The largest message an MCP connection reads (RMK-663, RMK-2261).

Streamable HTTP reads an SSE event of up to 4 MiB, and stdio a message of up
to 4 MiB, roomkit-rs's bound on any MCP message; the legacy HTTP+SSE
transport keeps the SDK's 1 MiB, which its client does not let a host set.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
from mcp.shared.exceptions import MCPError
from mcp.shared.message import SessionMessage
from mcp.types import JSONRPCError, JSONRPCResponse, jsonrpc_message_adapter

from roomkit.tools import MCPToolProvider
from roomkit.tools._mcp_capture import WireCapture
from tests.conformance._mcp_peer import MCPPeer
from tests.mcp_legacy_peer import LegacySSEPeer

pytest.importorskip("mcp.client.sse")

_MIB = 1024 * 1024


def _script(size: int) -> dict[str, Any]:
    """One tool call whose text result makes an SSE event of about *size* bytes."""
    result = {"content": [{"type": "text", "text": "x" * size}]}
    call = {"method": "tools/call", "params": {"name": "big", "arguments": {}}, "result": result}
    return {"framing": "sse", "replies": [call]}


async def test_streamable_http_reads_an_event_past_the_sdk_default() -> None:
    async with MCPPeer(_script(2 * _MIB)) as peer:
        provider = MCPToolProvider(peer.url, discover=False)
        async with provider:
            result = await provider.call_tool_result("big", {}, timeout=3)
    assert len(result.content[0].text) == 2 * _MIB
    assert peer.problems == []


async def test_an_event_past_the_bound_fails_its_request_on_streamable_http() -> None:
    """Over Streamable HTTP an event past 4 MiB fails the request it answers;
    the connection goes on."""
    script = _script(4 * _MIB)
    script["replies"].append(_script(16)["replies"][0])
    async with MCPPeer(script) as peer:
        provider = MCPToolProvider(peer.url, discover=False)
        async with provider:
            with pytest.raises(MCPError, match=f"exceeded the {4 * _MIB} byte limit"):
                await provider.call_tool_result("big", {}, timeout=3)
            result = await provider.call_tool_result("big", {}, timeout=3)
    assert result.content[0].text == "x" * 16


async def test_an_event_past_the_bound_fails_the_legacy_connection() -> None:
    """Over the legacy HTTP+SSE transport an event past 1 MiB ends the
    connection: its one stream carries every answer."""
    async with LegacySSEPeer(_script(_MIB)) as peer:
        provider = MCPToolProvider(peer.url, transport="sse", discover=False)
        with pytest.raises(BaseExceptionGroup) as raised:
            async with provider:
                await provider.call_tool_result("big", {}, timeout=3)
    assert f"exceeded the {_MIB} byte limit" in str(_leaf(raised.value))


def _leaf(error: BaseException) -> BaseException:
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    return error


_STDIO_SERVER = textwrap.dedent(
    """\
    import json, sys

    for line in sys.stdin:
        message = json.loads(line)
        method, known = message.get("method"), "id" in message
        if method == "initialize":
            info = {"name": "big", "version": "1"}
            result = {"protocolVersion": "2025-11-25", "capabilities": {}, "serverInfo": info}
        elif method == "tools/call":
            size = message["params"]["arguments"]["size"]
            result = {"content": [{"type": "text", "text": "x" * size}]}
        elif known:
            result = None
            error = {"code": -32601, "message": "Method not found"}
            answer = {"jsonrpc": "2.0", "id": message["id"], "error": error}
            sys.stdout.write(json.dumps(answer) + "\\n")
            sys.stdout.flush()
            continue
        else:
            continue
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}))
        sys.stdout.write("\\n")
        sys.stdout.flush()
    """
)


async def test_a_stdio_message_past_the_bound_fails_its_request(tmp_path: Path) -> None:
    """Over stdio a message past 4 MiB fails the request it answers, once
    read (the SDK's reader bounds no line); the connection goes on."""
    script = tmp_path / "server.py"
    script.write_text(_STDIO_SERVER)
    provider = MCPToolProvider.from_command(sys.executable, [str(script)], discover=False)
    async with provider:
        with pytest.raises(MCPError, match=f"exceeded the {4 * _MIB} byte limit"):
            await provider.call_tool_result("big", {"size": 4 * _MIB}, timeout=10)
        result = await provider.call_tool_result("big", {"size": 16}, timeout=10)
    assert result.content[0].text == "x" * 16


def _session_message(message: dict[str, Any]) -> Any:
    return SessionMessage(jsonrpc_message_adapter.validate_python(message))


def test_a_stdio_message_past_the_bound_that_answers_nothing_never_reaches_the_session() -> None:
    """Past the bound, a message that answers no request (the server's own
    request or notification) is dropped; one of exactly the bound, as the
    SDK writes it, passes."""

    def answer(size: int) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": 1, "result": {"pad": "x" * size}}

    exact = len(_session_message(answer(0)).message.model_dump_json(by_alias=True)) + 50
    capture = WireCapture(message_limit=exact)
    pad = {"pad": "x" * 100}
    dropped = [
        {"jsonrpc": "2.0", "method": "notifications/message", "params": pad},
        {"jsonrpc": "2.0", "id": 9, "method": "ping", "params": pad},
    ]
    assert [capture._incoming(_session_message(message)) for message in dropped] == [None, None]
    within = capture._incoming(_session_message(answer(50)))
    past = capture._incoming(_session_message(answer(51)))
    assert isinstance(within.message, JSONRPCResponse)
    assert isinstance(past.message, JSONRPCError)
    assert past.message.error.message == f"the server's message exceeded the {exact} byte limit"
