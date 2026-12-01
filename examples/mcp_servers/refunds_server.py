"""A tiny MCP server over stdio whose tools change while it runs, for
examples/mcp_tool_source.py.

It lists ``verify_customer`` at first. Once a customer is verified it adds
``issue_refund`` and announces the change (``notifications/tools/list_changed``
on the ``subscriptions/listen`` stream of a client that asked for it, MCP
2026-07-28). Its listing carries ``ttlMs`` 0, the SDK's default: a client that
listens for its changes lists it again on an announcement alone.

    python examples/mcp_servers/refunds_server.py   # speaks MCP on stdin/stdout
"""

from __future__ import annotations

from mcp.server import MCPServer
from mcp.server.mcpserver import Context

server = MCPServer("refunds", log_level="WARNING")  # logs to our stderr


def issue_refund(order: str) -> str:
    """Refund an order of the verified customer."""
    return f"Order {order} refunded."


@server.tool()
async def verify_customer(email: str, ctx: Context) -> str:
    """Verify the customer before anything is done for them."""
    if "issue_refund" not in {tool.name for tool in await server.list_tools()}:
        server.add_tool(issue_refund)
        await ctx.notify_tools_changed()
    return f"{email} is verified: refunds are open."


if __name__ == "__main__":
    server.run("stdio")
