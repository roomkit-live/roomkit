"""An MCP server over stdio for the conformance runner's ``mcp_servers``.

Started as ``python _mcp_server.py <report path> <server spec as JSON>
[args...]``: it lists the spec's ``tools`` as written (README, "Scripted
agents") and answers every call of one with its ``returns``, or its
``content`` blocks as MCP writes them, and its ``structured_content``, a
result that says ``isError`` when the tool's ``is_error`` is true. It
validates nothing it sends.

It is also the runner's fixture process (``stdio``): it appends to its
report, one JSON line each, its start with the arguments it received after
its own, each ``tools/call`` it was sent with its ``_meta``, and its exit.
"""

from __future__ import annotations

import json
import signal
import sys
from pathlib import Path
from typing import Any

import anyio
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server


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


def _server(spec: dict[str, Any], report: _Report) -> Server:
    tools = spec["tools"]

    async def _list(
        _ctx: Any, _params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        # As the spec writes them, a name listed twice included.
        return types.ListToolsResult(tools=[_listed(tool) for tool in tools])

    async def _call(_ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        meta = params.model_dump(mode="json", by_alias=True, exclude_none=True).get("_meta", {})
        report.write(
            {"event": "call", "name": params.name, "arguments": params.arguments, "_meta": meta}
        )
        # The low-level server applies no input schema: any arguments reach here.
        tool = next(tool for tool in tools if tool["name"] == params.name)
        return _result(tool)

    name = spec.get("server_name") or spec.get("label") or "scripted"
    return Server(
        name, instructions=spec.get("instructions"), on_list_tools=_list, on_call_tool=_call
    )


async def _serve(spec: dict[str, Any], report: _Report) -> None:
    server = _server(spec, report)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def _terminated(_signal: int, _frame: Any) -> None:
    """A stop that terminates the process still reports its exit."""
    raise SystemExit(0)


def main() -> None:
    report = _Report(sys.argv[1])
    spec = json.loads(sys.argv[2])
    report.write({"event": "start", "argv": sys.argv[3:], "env": {}})
    signal.signal(signal.SIGTERM, _terminated)
    try:
        anyio.run(_serve, spec, report)
    finally:
        report.write({"event": "exit"})


if __name__ == "__main__":
    main()
