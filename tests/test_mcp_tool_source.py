"""MCPToolProvider as a tool source: when it lists its server again (RFC §21.2).

The cases the shared scenarios (conformance ``mcp/``) do not reach: a listing
taken again that fails, a server that refuses to be listened to, a stream the
server ends, two turns reading at once. The server is a low-level SDK server
over stdio that counts the listings and the listen requests it receives.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from roomkit.tools.mcp import MCPToolProvider

pytest.importorskip("mcp.server.lowlevel")

_SERVER = textwrap.dedent(
    """\
    import json, sys
    import anyio
    import mcp.types as types
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server
    from mcp.server.subscriptions import InMemorySubscriptionBus, ListenHandler, ToolsListChanged
    from mcp.shared.exceptions import MCPError

    spec = json.loads(sys.argv[1])
    names = ["a", "grow", "fail_listing", "mend_listing", "hang_up", "count"]
    state = {"listings": 0, "listens": 0, "failing": False}
    bus = InMemorySubscriptionBus()
    handler = ListenHandler(bus)

    async def list_tools(_ctx, _params):
        state["listings"] += 1
        if state["failing"]:
            raise MCPError(types.INTERNAL_ERROR, "listing unavailable")
        tools = [types.Tool(name=name, input_schema={"type": "object"}) for name in names]
        return types.ListToolsResult(tools=tools, ttl_ms=spec.get("ttl_ms", 0))

    async def call_tool(_ctx, params):
        if params.name == "grow":
            names.append("b")
            await bus.publish(ToolsListChanged())
        elif params.name == "fail_listing":
            state["failing"] = True
        elif params.name == "mend_listing":
            state["failing"] = False
        elif params.name == "hang_up":
            handler.close()
        text = json.dumps({"listings": state["listings"], "listens": state["listens"]})
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)])

    async def listen(ctx, params):
        state["listens"] += 1
        if spec.get("listen") == "refuse":
            raise MCPError(types.INVALID_REQUEST, "not listening")
        return await handler(ctx, params)

    hooks = {"on_subscriptions_listen": listen} if spec.get("listen") else {}
    server = Server("source", on_list_tools=list_tools, on_call_tool=call_tool, **hooks)

    async def main():
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(main)
    """
)


def _provider(tmp_path: Path, **spec: Any) -> MCPToolProvider:
    script = tmp_path / "source_server.py"
    script.write_text(_SERVER, encoding="utf-8")
    return MCPToolProvider.from_command(
        sys.executable, [str(script), json.dumps(spec)], connect_timeout=5
    )


async def _until_stale(mcp: MCPToolProvider) -> None:
    """Wait for what the server sent to make the listing stale: it arrives
    on its own stream, after the call that caused it was answered. Polled,
    as nothing public can be awaited; read for the wait alone."""
    async with asyncio.timeout(2):
        while not mcp._freshness.stale():
            await asyncio.sleep(0.005)


async def _counts(mcp: MCPToolProvider) -> dict[str, int]:
    """The listings and listen requests the server has received."""
    return json.loads(await mcp.call_tool("count", {}))


async def test_a_failed_listing_keeps_the_tools_held_and_is_tried_again(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async with _provider(tmp_path) as mcp:
        await mcp.call_tool("fail_listing", {})
        with caplog.at_level(logging.WARNING, logger="roomkit.tools.mcp"):
            held = await mcp.current_tools()
        assert [tool.name for tool in held] == mcp.tool_names
        assert "listing its tools again failed (MCPError: listing unavailable)" in caplog.text
        await mcp.call_tool("mend_listing", {})
        await mcp.current_tools()
        assert await _counts(mcp) == {"listings": 3, "listens": 0}


async def test_a_server_refusing_to_be_listened_to_is_listed_at_each_read(
    tmp_path: Path,
) -> None:
    async with _provider(tmp_path, listen="refuse") as mcp:
        await mcp.current_tools()
        await mcp.current_tools()
        # Asked once: a refusal is not asked again, the listing read by its time (0).
        assert await _counts(mcp) == {"listings": 3, "listens": 1}


async def test_a_stream_the_server_ends_leaves_the_listing_to_its_time(tmp_path: Path) -> None:
    async with _provider(tmp_path, listen="serve") as mcp:
        await mcp.current_tools()
        await mcp.current_tools()
        assert await _counts(mcp) == {"listings": 2, "listens": 1}
        await mcp.call_tool("hang_up", {})
        await _until_stale(mcp)
        await mcp.current_tools()
        await mcp.current_tools()
        assert await _counts(mcp) == {"listings": 4, "listens": 1}


async def test_reads_at_once_after_an_announcement_list_once(tmp_path: Path) -> None:
    async with _provider(tmp_path, listen="serve", ttl_ms=86_400_000) as mcp:
        await mcp.current_tools()
        await mcp.call_tool("grow", {})
        await _until_stale(mcp)
        first, second = await asyncio.gather(mcp.current_tools(), mcp.current_tools())
        assert [tool.name for tool in first] == [tool.name for tool in second]
        assert "b" in mcp.tool_names
        assert await _counts(mcp) == {"listings": 2, "listens": 1}


async def test_without_discovery_a_provider_gives_no_tools(tmp_path: Path) -> None:
    async with MCPToolProvider.from_command(
        sys.executable,
        [str(_write(tmp_path)), json.dumps({})],
        discover=False,
        connect_timeout=5,
    ) as mcp:
        assert await mcp.current_tools() == []
        assert await _counts(mcp) == {"listings": 0, "listens": 0}


async def test_a_provider_not_connected_has_no_current_tools(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="not connected"):
        await _provider(tmp_path).current_tools()


def _write(tmp_path: Path) -> Path:
    script = tmp_path / "source_server.py"
    script.write_text(_SERVER, encoding="utf-8")
    return script
