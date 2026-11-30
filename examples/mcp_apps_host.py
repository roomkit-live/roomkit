"""RoomKit -- host an MCP App: the model's tools, the view, and the view's own calls.

An MCP App is a tool with a view (``_meta.ui.resourceUri``) the host renders
in a frame. The host declares MCP Apps with ``client_extensions``, which a
server reads before it offers its tools with a view. A tool the view alone
calls (a ``_meta.ui.visibility`` list without ``"model"``) is never offered to
the model, nor run by the provider's tool handlers; the host reads it in
``tool_meta()`` and relays the frame's calls to it with ``call_tool_result``,
after checking the app may call it.

    MCPToolProvider(client_extensions=MCP Apps) ── stdio ── examples/mcp_servers/board_app_server.py
        ├── get_tools()          the model's tools: show_board
        ├── tool_meta()          show_board's view, move_card's visibility
        ├── read_resource(view)  the HTML the frame renders
        └── call_tool_result("move_card", ...)   the frame's call, relayed

Requirements:
    pip install roomkit[mcp]

Run:
    uv run python examples/mcp_apps_host.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared import setup_logging

from roomkit.tools import MCPToolProvider

logger = setup_logging("mcp_apps_host")

BOARD_SERVER = Path(__file__).resolve().parent / "mcp_servers" / "board_app_server.py"
MCP_APPS = {"io.modelcontextprotocol/ui": {"mimeTypes": ["text/html;profile=mcp-app"]}}


def app_may_call(mcp: MCPToolProvider, name: str) -> bool:
    """MCP Apps: a frame may call a tool of its server whose visibility names
    ``"app"``; a tool listed without a visibility list has the default, both.
    A name the provider did not keep (never listed, or left out by
    ``tool_filter``) is refused: its visibility is unknown."""
    meta = mcp.tool_meta().get(name)
    ui = meta.get("ui") if isinstance(meta, dict) else None
    visibility = ui.get("visibility") if isinstance(ui, dict) else None
    if isinstance(visibility, list):
        return "app" in visibility
    return meta is not None or name in mcp.tool_names


async def main() -> None:
    async with MCPToolProvider.from_command(
        sys.executable, [str(BOARD_SERVER)], client_extensions=MCP_APPS
    ) as mcp:
        logger.info("Offered to the model: %s", [tool.name for tool in mcp.get_tools()])

        meta = mcp.tool_meta()
        view = meta["show_board"]["ui"]["resourceUri"]
        html = await mcp.read_resource(view)
        logger.info("The frame renders %s: %d bytes", view, len(html["contents"][0]["text"]))

        # The frame asks to move a card: the host checks, then relays.
        if app_may_call(mcp, "move_card"):
            result = await mcp.call_tool_result("move_card", {"card": "c1", "column": "done"})
            logger.info("The frame's call: %s", result.content[0].text)

        logger.info("The model's call: %s", await mcp.call_tool("show_board", {}))


if __name__ == "__main__":
    asyncio.run(main())
