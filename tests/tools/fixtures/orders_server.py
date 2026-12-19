"""Local MCP peer for the SDK orders tests."""

from __future__ import annotations

from typing import Annotated, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver import AcceptedElicitation, Elicit, ElicitationResult, Resolve
from pydantic import BaseModel, Field

server = MCPServer("orders", log_level="WARNING")  # logs to our stderr


class Cancellation(BaseModel):
    """The form the server asks to fill in."""

    reason: Literal["changed my mind", "too late", "wrong item"]
    note: str = Field(default="", description="Anything the seller should know")


async def ask_why(order: str) -> Elicit[Cancellation]:
    return Elicit(f"Why do you cancel order {order}?", Cancellation)


@server.tool()
async def cancel_order(
    order: str, answer: Annotated[ElicitationResult[Cancellation], Resolve(ask_why)]
) -> str:
    """Cancel an order of the customer."""
    if not isinstance(answer, AcceptedElicitation):
        return f"Order {order} is kept: the customer did not confirm."
    return f"Order {order} is cancelled ({answer.data.reason})."


if __name__ == "__main__":
    server.run("stdio")
