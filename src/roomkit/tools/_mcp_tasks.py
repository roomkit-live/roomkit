"""A tool call an MCP server answers with a task, followed to its result (RFC §21.2).

On a connection of MCP 2026-07-28, the client declares the Tasks extension
(``io.modelcontextprotocol/tasks``), and a server may answer a tool call with
``resultType: "task"`` in the place of its result: the call goes on at the
server, under a ``taskId``. The client asks where it stands (``tasks/get``) at
the interval the server gives, until the task ends with the call's result or
with an error (:class:`Tasks`).

A task may ask for input on its way: the host answers as it answers what a
server asks before its result (:mod:`roomkit.tools._mcp_questions`), and the
answers go by ``tasks/update``. A call that ends before its task does has the
server told (``tasks/cancel``), which may then stop the work.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sys
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from roomkit.tools._mcp_questions import MAX_RETRIES, Questions, ServerTime, Subject, asked_wrongly

if TYPE_CHECKING:
    from mcp.types import CallToolResult

logger = logging.getLogger("roomkit.tools.mcp")

TASKS_EXTENSION = "io.modelcontextprotocol/tasks"

_PAUSE = 1.0
"""The seconds between two ``tasks/get`` of a server that gives no interval."""

_LEAST_PAUSE = 0.05
"""The least of them, whatever interval the server gives."""

_CANCEL_TIME = 2.0
"""The seconds a server has to acknowledge a ``tasks/cancel``: what closing
the connection waits at most for those still going out."""

_OVER = ("completed", "failed", "cancelled")
"""The statuses a task ends with."""

_SHOWN = 200
"""The characters of the server's own words an error shows."""

Ask = Callable[[str, dict[str, Any], float], Awaitable[dict[str, Any]]]
"""Sends a request of the connection: its method, its parameters, the seconds
it has. Returns the server's result."""


@dataclass(frozen=True)
class TaskGiven:
    """A server's ``task`` result, as it sent it, with the tasks of the
    connection that gave it: no other knows this one."""

    tasks: Tasks
    task: dict[str, Any]


def gives_a_task(result: Mapping[str, Any]) -> bool:
    """Whether *result* is a task, in the place of the server's answer."""
    return result.get("resultType") == "task"


class Tasks:
    """The tasks the server of one connection runs for its calls."""

    def __init__(self, ask: Ask) -> None:
        self._ask = ask
        # The tasks followed, until they end or the server is told to stop.
        self._running: set[str] = set()
        self._cancels: set[asyncio.Task[None]] = set()
        self._closing = asyncio.Event()

    def given(self, result: dict[str, Any]) -> TaskGiven | None:
        """The task the server gives in *result*, or ``None`` for its answer."""
        return TaskGiven(self, result) if gives_a_task(result) else None

    async def ended(
        self, given: TaskGiven, questions: Questions, subject: Subject, time: ServerTime
    ) -> CallToolResult:
        """The result the task *given* for *subject* ends with, within *time*.

        Raises:
            MCPError: The task ended with an error, or the server answered
                one when asked where it stands.
            RuntimeError: The server cancelled the task, or gives one the
                protocol does not have; or what it asks on the way is not
                answered (:class:`~roomkit.tools._mcp_questions.Questions`).
            TimeoutError: *time* is over.
        """
        task_id = given.task.get("taskId")
        if not isinstance(task_id, str) or not task_id:
            raise _given_wrongly(subject, "it has no taskId")
        self._running.add(task_id)
        try:
            return await self._followed(task_id, given.task, questions, subject, time)
        finally:
            self._cancel(task_id)

    async def _followed(
        self,
        task_id: str,
        task: dict[str, Any],
        questions: Questions,
        subject: Subject,
        time: ServerTime,
    ) -> CallToolResult:
        """The result of the task, asked for until it ends."""
        named = {"taskId": task_id}
        answered: set[str] = set()
        rounds = 0
        # A task given as anything but at work has more to say at once.
        due = task.get("status") != "working"
        every = _interval(task, _PAUSE)
        while True:
            if not due:
                await self._pause(max(0, min(every, time.left)))
            due = False
            task = await self._ask("tasks/get", named, time.left)
            every = _interval(task, every)
            status = task.get("status")
            if status == "working":
                continue
            if status in _OVER:
                self._running.discard(task_id)
                return _outcome(task, subject)
            if status != "input_required":
                raise _given_wrongly(subject, "its status is none a task has")
            # The server repeats a question until it has read its answer.
            asked = {k: v for k, v in _requests(task, subject).items() if k not in answered}
            if not asked:
                continue
            if rounds == MAX_RETRIES:
                raise RuntimeError(
                    f"The MCP server gives no result for {subject} "
                    f"after {MAX_RETRIES} rounds of questions"
                )
            answers = await questions.answers(asked, subject)
            rounds += 1
            answered.update(asked)
            time.restart()
            await self._ask("tasks/update", named | {"inputResponses": answers}, time.left)

    async def _pause(self, seconds: float) -> None:
        """Wait *seconds*, or until the connection closes: the request made
        next then says that the provider is not connected."""
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._closing.wait(), seconds)

    def _cancel(self, task_id: str) -> None:
        """Tell the server nobody waits for the task any more, unless it ended
        or was told already. The caller does not wait for the server."""
        if task_id not in self._running:
            return
        self._running.discard(task_id)
        cancel = asyncio.ensure_future(self._cancelled(task_id))
        self._cancels.add(cancel)
        cancel.add_done_callback(self._cancels.discard)

    async def _cancelled(self, task_id: str) -> None:
        try:
            await self._ask("tasks/cancel", {"taskId": task_id}, _CANCEL_TIME)
        except Exception as error:
            # The server may have forgotten the task, or be gone.
            logger.debug("MCP tasks/cancel failed: %s", type(error).__name__)

    async def close(self) -> None:
        """Tell the server to stop the tasks still followed, before the
        connection closes: it waits for what goes out, two seconds at most."""
        self._closing.set()
        for task_id in tuple(self._running):
            self._cancel(task_id)
        if self._cancels:
            await asyncio.wait(self._cancels, timeout=_CANCEL_TIME)


def _interval(task: Mapping[str, Any], before: float) -> float:
    """The seconds before the server is asked again: those *task* gives, or
    else the ones of *before*."""
    given = task.get("pollIntervalMs")
    if isinstance(given, bool) or not isinstance(given, int | float) or given != given:
        return before
    # JSON's integers have no limit, a float has one.
    return max(_LEAST_PAUSE, min(max(given, 0), sys.float_info.max) / 1000)


def _requests(task: Mapping[str, Any], subject: Subject) -> dict[str, Any]:
    requests = task.get("inputRequests")
    if not isinstance(requests, dict):
        raise asked_wrongly(subject, "inputRequests is no object")
    return requests


def _outcome(task: Mapping[str, Any], subject: Subject) -> CallToolResult:
    """The result of a *task* that is over, or the error it ended with."""
    if task["status"] == "completed":
        return _call_result(task.get("result"), subject)
    if task["status"] == "failed":
        raise _failure(task.get("error"), subject)
    said = task.get("statusMessage")
    why = f": {said[:_SHOWN]}" if isinstance(said, str) and said else ""
    raise RuntimeError(f"The MCP server cancelled the task of {subject}{why}")


def _call_result(result: Any, subject: Subject) -> CallToolResult:
    """The *result* a task is completed with, as a call's own is read."""
    from mcp.types import CallToolResult

    if not isinstance(result, dict):
        raise _given_wrongly(subject, "it is completed without a result")
    try:
        return CallToolResult.model_validate(result, by_name=False)
    except ValidationError as error:
        raise _given_wrongly(subject, "its result is none of a tool") from error


def _failure(error: Any, subject: Subject) -> Exception:
    """The JSON-RPC *error* a task failed with, as a call's own is raised."""
    from mcp.shared.exceptions import MCPError

    code, message = (
        (error.get("code"), error.get("message")) if isinstance(error, dict) else (None, None)
    )
    if not isinstance(code, int) or isinstance(code, bool) or not isinstance(message, str):
        return _given_wrongly(subject, "it failed without an error")
    return MCPError(code, message, error.get("data"))


def _given_wrongly(subject: Subject, why: str) -> RuntimeError:
    return RuntimeError(f"The MCP server gives a wrong task for {subject}: {why}")
