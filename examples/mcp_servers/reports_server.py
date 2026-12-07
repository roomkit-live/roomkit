"""A tiny MCP server over stdio whose tool takes long, for examples/mcp_tasks.py.

``write_report`` runs as a task (the MCP Tasks extension): the server answers
the call at once with the task's id, the client asks where it stands
(``tasks/get``), and tells the server when it gives up (``tasks/cancel``). The
SDK has the place for such an extension, not the extension itself: this one
does what the example needs, in memory.

    python examples/mcp_servers/reports_server.py   # speaks MCP on stdin/stdout
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from typing import Any
from uuid import uuid4

from mcp.server import MCPServer
from mcp.server.extension import Extension, MethodBinding
from mcp.types import RequestParams

logger = logging.getLogger("reports")


class TaskParams(RequestParams):
    task_id: str


class Tasks(Extension):
    """Runs each tool call as a task."""

    identifier = "io.modelcontextprotocol/tasks"

    def __init__(self) -> None:
        self._calls: dict[str, asyncio.Future[Any]] = {}

    def methods(self) -> Sequence[MethodBinding]:
        return [
            MethodBinding("tasks/get", TaskParams, self._get),
            MethodBinding("tasks/cancel", TaskParams, self._cancel),
        ]

    async def intercept_tool_call(self, params: Any, ctx: Any, call_next: Any) -> Any:
        declared = ctx.session.client_capabilities
        if self.identifier not in ((declared and declared.extensions) or {}):
            return await call_next(ctx)  # A client without tasks waits for the result.
        task_id = uuid4().hex
        self._calls[task_id] = asyncio.ensure_future(call_next(ctx))
        return {"resultType": "task", **self._state(task_id)}

    async def _get(self, ctx: Any, params: TaskParams) -> dict[str, Any]:
        return {"resultType": "complete", **self._state(params.task_id)}

    async def _cancel(self, ctx: Any, params: TaskParams) -> dict[str, Any]:
        self._calls[params.task_id].cancel()
        logger.warning("told to cancel: the report is dropped")
        return {"resultType": "complete"}

    def _state(self, task_id: str) -> dict[str, Any]:
        call = self._calls[task_id]
        state: dict[str, Any] = {"taskId": task_id, "ttlMs": None, "pollIntervalMs": 200}
        if not call.done():
            return state | {"status": "working"}
        if call.cancelled():
            return state | {"status": "cancelled"}
        result = call.result().model_dump(mode="json", by_alias=True, exclude_none=True)
        return state | {"status": "completed", "result": result}


server = MCPServer("reports", log_level="WARNING", extensions=[Tasks()])  # logs to our stderr


@server.tool()
async def write_report(months: int) -> str:
    """Write the report of the last months. It takes a second for each."""
    await asyncio.sleep(months)
    return f"The report of the last {months} month(s) is ready: {14 * months} pages."


if __name__ == "__main__":
    server.run("stdio")
