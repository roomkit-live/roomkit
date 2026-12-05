"""An MCP server over stdio for the conformance runner's ``mcp_servers``.

Started as ``python _mcp_server.py <report path> <server spec as JSON>
[args...]``: it lists the spec's ``tools`` as written (README, "Scripted
agents") and answers every call of one with its ``returns``, or its
``content`` blocks as MCP writes them, and its ``structured_content``, a
result that says ``isError`` when the tool's ``is_error`` is true. It
validates nothing it sends. A tool's ``changes_tools`` changes the listing
before its call is answered, and a server with ``list_changed`` announces
it: on each ``subscriptions/listen`` stream that asked for it (2026-07-28),
or as ``notifications/tools/list_changed`` on a handshake's connection. Its
listing carries the spec's ``ttl_ms`` on 2026-07-28.

It is also the runner's fixture process (``process``): it appends to its
report, one JSON line each, its start with the arguments it received after
its own, each ``tools/call`` it was sent with its ``_meta``, each listing
it was asked for from the start (``tools/list`` without a cursor), and its
exit once its input ended (a stop by a signal reports none).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import anyio
import mcp.types as types
from mcp.server.lowlevel import NotificationOptions, Server
from mcp.server.stdio import stdio_server
from mcp.server.subscriptions import InMemorySubscriptionBus, ListenHandler, ToolsListChanged
from mcp_types.version import MODERN_PROTOCOL_VERSIONS


class _Report:
    """The lines the run reads of this process (``tests.conformance._process``)."""

    def __init__(self, path: str) -> None:
        self._path = Path(path)

    def write(self, line: dict[str, Any]) -> None:
        with self._path.open("a", encoding="utf-8") as report:
            report.write(json.dumps(line) + "\n")


def _block(block: dict[str, Any]) -> dict[str, Any]:
    """A content block as the scenario writes it, its shorthands written out:
    ``text_chars`` n characters ``x``, ``data_chars`` n characters ``A``."""
    written = dict(block)
    if "text_chars" in written:
        written["text"] = "x" * written.pop("text_chars")
    if "data_chars" in written:
        written["data"] = "A" * written.pop("data_chars")
    return written


def _result(tool: dict[str, Any]) -> types.CallToolResult:
    if "content" in tool:
        content = [_block(block) for block in tool["content"]]
    else:
        content = [{"type": "text", "text": tool["returns"]}]
    raw: dict[str, Any] = {"content": content, "isError": tool.get("is_error", False)}
    if "structured_content" in tool:
        raw["structuredContent"] = tool["structured_content"]
    return types.CallToolResult.model_validate(raw)


def _listed(tool: dict[str, Any]) -> types.Tool:
    listed: dict[str, Any] = {
        "name": tool["name"],
        "inputSchema": tool.get("input_schema", {"type": "object"}),
    }
    if "description" in tool:
        listed["description"] = tool["description"]
    if "output_schema" in tool:
        listed["outputSchema"] = tool["output_schema"]
    return types.Tool.model_validate(listed)


def _changed(tools: list[dict[str, Any]], changes: dict[str, Any]) -> None:
    """Apply a tool's ``changes_tools`` to the listing: its additions, then
    its removals."""
    tools.extend(changes.get("add", []))
    removed = set(changes.get("remove", []))
    tools[:] = [tool for tool in tools if tool["name"] not in removed]


def _server(spec: dict[str, Any], report: _Report) -> Server:
    # The listing as it stands: a call may change it (``changes_tools``).
    tools = list(spec["tools"])
    announces = spec.get("list_changed", False)
    bus = InMemorySubscriptionBus()

    async def _list(
        _ctx: Any, params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        if params is None or params.cursor is None:
            report.write({"event": "list"})
        # As the spec writes them, a name listed twice included.
        return types.ListToolsResult(
            tools=[_listed(tool) for tool in tools], ttl_ms=spec.get("ttl_ms", 0)
        )

    async def _call(ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        meta = params.model_dump(mode="json", by_alias=True, exclude_none=True).get("_meta", {})
        report.write(
            {"event": "call", "name": params.name, "arguments": params.arguments, "_meta": meta}
        )
        # The low-level server applies no input schema: any arguments reach here.
        tool = next(tool for tool in tools if tool["name"] == params.name)
        if "changes_tools" in tool:
            _changed(tools, tool["changes_tools"])
            if announces:
                await _announce(ctx, bus)
        return _result(tool)

    name = spec.get("server_name") or spec.get("label") or "scripted"
    # On 2026-07-28 a server declares tools.listChanged by serving
    # subscriptions/listen; on a handshake, by its notification options.
    listen = {"on_subscriptions_listen": ListenHandler(bus)} if announces else {}
    return Server(
        name,
        instructions=spec.get("instructions"),
        on_list_tools=_list,
        on_call_tool=_call,
        **listen,
    )


async def _announce(ctx: Any, bus: InMemorySubscriptionBus) -> None:
    """Announce a change of the tools: to the listen streams on 2026-07-28,
    on the connection to a client that reached the server by the handshake."""
    if ctx.session.protocol_version in MODERN_PROTOCOL_VERSIONS:
        await bus.publish(ToolsListChanged())
    else:
        await ctx.session.send_tool_list_changed()


async def _serve(spec: dict[str, Any], report: _Report) -> None:
    server = _server(spec, report)
    options = NotificationOptions(tools_changed=spec.get("list_changed", False))
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options(options))


def main() -> None:
    report = _Report(sys.argv[1])
    spec = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    report.write({"event": "start", "argv": sys.argv[3:], "env": {}})
    try:
        anyio.run(_serve, spec, report)
    finally:
        report.write({"event": "exit"})


if __name__ == "__main__":
    main()
