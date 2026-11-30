"""A tiny MCP server with an MCP App, over stdio, for examples/mcp_apps_host.py.

``show_board`` carries a view (``_meta.ui.resourceUri``) a host renders in a
frame; ``move_card`` is the view's own tool (``visibility=["app"]``), which no
model is offered. ``show_board`` answers a client that does not declare MCP
Apps with its text alone, as the extension asks of a server.

    python examples/mcp_servers/board_app_server.py   # speaks MCP on stdin/stdout
"""

from __future__ import annotations

from mcp.server import MCPServer
from mcp.server.apps import Apps, client_supports_apps
from mcp.server.mcpserver import Context

VIEW = "ui://board/view.html"
apps = Apps()
_cards = {"c1": "todo"}


@apps.tool(resource_uri=VIEW, description="Show the board")
def show_board(ctx: Context) -> str:
    view = " (rendered in its view)" if client_supports_apps(ctx) else ""
    return f"Board: {_cards}{view}"


@apps.tool(resource_uri=VIEW, visibility=["app"], description="Move a card (the view's own tool)")
def move_card(card: str, column: str) -> str:
    _cards[card] = column
    return f"{card} moved to {column}"


apps.add_html_resource(VIEW, "<html><body>board</body></html>")
server = MCPServer("board", extensions=[apps], log_level="WARNING")  # logs to our stderr

if __name__ == "__main__":
    server.run("stdio")
