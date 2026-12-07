"""What an MCP server asks before it answers, and the host's answers (RFC §21.2).

On a connection of MCP 2026-07-28, a server may answer a tool call or a
resource read with ``resultType: "input_required"`` in the place of its
result: what it wants to know (``inputRequests``), a state of its own
(``requestState``), or both. The client makes the request again, with the
answers and the state as it came, until the server gives its result
(:class:`Questions`).

A question is an elicitation: a form to fill in, or a page to open. The host
answers it with the provider's ``question_handler``, and a client declares the
capability only with one, so a server that keeps to the protocol asks nothing
of a host that does not answer.
"""

from __future__ import annotations

import asyncio
import copy
import math
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

from roomkit.tools._mcp_check_thread import off_loop
from roomkit.tools._mcp_output_schema import SchemaReading, read_schema
from roomkit.tools._mcp_result import first_error
from roomkit.tools._mcp_wire import web_page

MAX_RETRIES = 10
"""How many times a request is made again: what the MCP SDKs allow."""

_PAUSE = 0.05
_PAUSE_LIMIT = 0.25
"""The seconds before a request a server asked nothing for is made again,
doubled each time in a row up to the limit, as the MCP SDKs wait."""

_SHOWN = 200
"""The characters of the server's own words an error shows."""


@dataclass(frozen=True)
class MCPQuestion:
    """What an MCP server asks before it answers a tool call or a resource
    read: a form to fill in (``schema``) or a page to open (``url``).

    Its words are the server's: show them as such, and say which server asks.

    Attributes:
        server: The provider's ``label``; without one, its URL's host or its
            command, whose path, query and arguments may hold secrets.
        message: What the server says it needs, and why.
        tool: The tool called, as the server names it; ``None`` for a
            resource read.
        resource: The URI of the resource read; ``None`` for a tool call.
        schema: The form's JSON Schema: an object of texts, numbers, booleans
            and choices. ``None`` for a page to open.
        url: The page to open, ``http`` or ``https``, normalized. Show it
            whole and have the person agree before opening it; never fetch it.
            ``None`` for a form.
    """

    server: str
    message: str
    tool: str | None = None
    resource: str | None = None
    schema: dict[str, Any] | None = None
    url: str | None = None


@dataclass(frozen=True)
class MCPAnswer:
    """The answer to an :class:`MCPQuestion`: :meth:`accept`, :meth:`decline`
    or :meth:`cancel`."""

    action: Literal["accept", "decline", "cancel"]
    content: dict[str, Any] | None = None

    @classmethod
    def accept(cls, content: Mapping[str, Any] | None = None) -> MCPAnswer:
        """The form filled in, its values by name; or, without *content*, the
        page opened. The server goes on at once: for a page, answer once the
        person is done there, where the host can know."""
        return cls("accept", None if content is None else dict(content))

    @classmethod
    def decline(cls) -> MCPAnswer:
        """The person refuses to answer."""
        return cls("decline")

    @classmethod
    def cancel(cls) -> MCPAnswer:
        """The person left without choosing."""
        return cls("cancel")


MCPQuestionHandler = Callable[[MCPQuestion], Awaitable[MCPAnswer]]
"""Answers what an MCP server asks, in the task of the call it asks for."""


@dataclass(frozen=True)
class Retry:
    """What a request made again carries beside what it carried at first."""

    answers: dict[str, Any] | None = None
    state: str | None = None


@dataclass(frozen=True)
class InputRequired:
    """A server's ``input_required`` result, as it sent it."""

    requests: Any
    state: Any


@dataclass(frozen=True)
class Subject:
    """What the server asks for: the request it has not answered yet."""

    tool: str | None = None
    resource: str | None = None

    @property
    def name(self) -> str:
        return self.tool or self.resource or ""

    def __str__(self) -> str:
        return f"{'resource' if self.tool is None else 'tool'} {self.name}"


def input_required(result: Mapping[str, Any]) -> InputRequired | None:
    """What the server asks in *result*, or ``None`` for its answer."""
    if result.get("resultType") != "input_required":
        return None
    return InputRequired(result.get("inputRequests"), result.get("requestState"))


class ServerTime:
    """The seconds a server has for what is asked of it (``None``: no bound),
    the whole of them again each time the host answered a question of its."""

    def __init__(self, seconds: float | None) -> None:
        self._seconds = math.inf if seconds is None else seconds
        self._now = asyncio.get_running_loop().time
        self._end = self._now() + self._seconds

    @property
    def left(self) -> float:
        return self._end - self._now()

    def restart(self) -> None:
        self._end = self._now() + self._seconds


class Questions:
    """Makes a request again as long as its server asks, the host answering."""

    def __init__(self, server: str, handler: MCPQuestionHandler | None) -> None:
        self._server = server
        self._handler = handler

    async def settled[T](
        self,
        send: Callable[[Retry, float], Awaitable[T | InputRequired]],
        subject: Subject,
        time: ServerTime,
    ) -> T:
        """What the server answers at last to the request *send* makes.

        *send* takes what the request carries besides, and the seconds it has:
        those of *time* for all the requests the server asks nothing between.
        The time the host takes to answer is not counted, and the next request
        has the whole of them again.

        Raises:
            RuntimeError: The server asks what the host does not answer,
                without end, or wrongly; or the answer breaks its form.
        """
        answered = await send(Retry(), time.left)
        pause = _PAUSE
        for _ in range(MAX_RETRIES):
            if not isinstance(answered, InputRequired):
                return answered
            requests, state = _read(answered, subject)
            if requests:
                retry = Retry(await self.answers(requests, subject), state)
                time.restart()
                pause = _PAUSE
            else:
                retry = Retry(state=state)
                await asyncio.sleep(max(0, min(pause, time.left)))
                pause = min(pause * 2, _PAUSE_LIMIT)
            answered = await send(retry, time.left)
        if isinstance(answered, InputRequired):
            raise RuntimeError(
                f"The MCP server gives no result for {subject} after {MAX_RETRIES} retries"
            )
        return answered

    async def answers(self, requests: dict[str, Any], subject: Subject) -> dict[str, Any]:
        """The host's answers to *requests*, asked one at a time. Each is read
        before the first is asked: nobody answers for a call that fails."""
        if self._handler is None:
            raise RuntimeError(
                f"The MCP server asks for input to answer {subject}, "
                "and the provider has no question_handler"
            )
        asked = {key: await self._question(request, subject) for key, request in requests.items()}
        return {
            key: await _answer(self._handler, question, form, subject)
            for key, (question, form) in asked.items()
        }

    async def _question(
        self, request: Any, subject: Subject
    ) -> tuple[MCPQuestion, SchemaReading | None]:
        """*request* as the host is asked it, with its form's schema as read."""
        method = request.get("method") if isinstance(request, dict) else None
        if not isinstance(method, str):
            raise asked_wrongly(subject, "a request has no method")
        if method != "elicitation/create":
            raise RuntimeError(
                f"The MCP server asks for {method[:_SHOWN]} to answer {subject}, "
                "which the provider does not answer"
            )
        params = request.get("params")
        message = params.get("message") if isinstance(params, dict) else None
        if not isinstance(message, str):
            raise asked_wrongly(subject, "a question has no message")
        question = MCPQuestion(self._server, message, subject.tool, subject.resource)
        mode = params.get("mode", "form")
        if mode == "url":
            url = web_page(params.get("url"))
            if url is None:
                raise asked_wrongly(subject, "a page to open has no http or https URL")
            return replace(question, url=url), None
        schema = params.get("requestedSchema")
        if mode != "form" or not isinstance(schema, dict):
            raise asked_wrongly(subject, "a question is neither a form nor a page")
        form = await off_loop(read_schema, subject.name, schema)
        if form.invalid is not None:
            raise asked_wrongly(subject, f"a form's schema is invalid: {form.invalid}")
        # A copy: the host's changes do not reach what the answer is checked with.
        return replace(question, schema=copy.deepcopy(schema)), form


def _read(asked: InputRequired, subject: Subject) -> tuple[dict[str, Any], str | None]:
    """What the server asks, by key, and its state, which goes back as it
    came: one of the two at least."""
    requests = {} if asked.requests is None else asked.requests
    if not isinstance(requests, dict):
        raise asked_wrongly(subject, "inputRequests is no object")
    if asked.state is not None and not isinstance(asked.state, str):
        raise asked_wrongly(subject, "requestState is no string")
    if not requests and asked.state is None:
        raise asked_wrongly(subject, "it holds neither inputRequests nor requestState")
    return requests, asked.state


async def _answer(
    handler: MCPQuestionHandler,
    question: MCPQuestion,
    form: SchemaReading | None,
    subject: Subject,
) -> dict[str, Any]:
    """The host's answer to *question*, as it goes to the server."""
    answer = await handler(question)
    if not isinstance(answer, MCPAnswer):
        raise TypeError(f"a question_handler returns an MCPAnswer, not {type(answer).__name__}")
    if answer.action != "accept":
        return {"action": answer.action}
    if form is None:
        if answer.content is not None:
            raise _not_sent(subject, "a page to open takes no content")
        return {"action": "accept"}
    content = answer.content or {}
    await _check_form(content, form, subject)
    return {"action": "accept", "content": content}


async def _check_form(content: dict[str, Any], form: SchemaReading, subject: Subject) -> None:
    """Raise when *content* does not fill in *form*. The error names the field
    and the rule, never the value: the person gave it to the server, not to
    who reads the error or the log."""
    for field, value in content.items():
        if not isinstance(field, str) or not _fills_in(value):
            raise _not_sent(
                subject,
                f"field {field} is neither a text, a number, a boolean nor a list of texts",
            )
    words = str(asked_wrongly(subject, "a form's schema is invalid"))
    error = await off_loop(first_error, content, form, words, "answer", private=True)
    if error is not None:
        raise _not_sent(
            subject, f"{_broken_at(error)} breaks the form's schema ({error.validator})"
        )


def _broken_at(error: Any) -> str:
    """Where the ``jsonschema`` *error* is in a form: the field, the one left
    out included, or the form as a whole."""
    if error.absolute_path:
        return f"field {error.absolute_path[0]}"
    if error.validator == "required":
        return (
            f"field {next(name for name in error.validator_value if name not in error.instance)}"
        )
    return "it"


def _fills_in(value: Any) -> bool:
    """Whether a form's field takes *value*: MCP's forms are flat."""
    if isinstance(value, list):
        return all(isinstance(each, str) for each in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return value is None or isinstance(value, str | int)


def asked_wrongly(subject: Subject, why: str) -> RuntimeError:
    """What a call fails with when its server asks in a shape MCP has not."""
    return RuntimeError(f"The MCP server asks wrongly for input to answer {subject}: {why}")


def _not_sent(subject: Subject, why: str) -> RuntimeError:
    return RuntimeError(
        f"The answer to the MCP server's question for {subject} is not sent: {why}"
    )
