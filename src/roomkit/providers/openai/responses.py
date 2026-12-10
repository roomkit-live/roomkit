"""The Responses wire (``POST <base_url>/responses``) of the OpenAI provider:
the body of a stateless request, the conversation as its input, and the
events of its answer folded into the stream every provider hands the tool
loop (RFC §6.4, §6.7).

A request stores nothing (``store: false``) and is always streamed. Text goes
on as it is written; the calls wait for the answer's terminal event, which
alone releases them, so an answer that ends before it, or fails, runs no
tool. The answer's output items (its encrypted reasoning, its messages and
their phases, its calls' item ids) end in the done event's metadata under
:data:`OUTPUT`; the tool loop keeps it on the round's message, and the next
request of the loop sends them back as they came, with the ids and arguments
the loop gave the calls. What cannot go back so is refused before any
request.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from roomkit.providers.ai.base import (
    AIImagePart,
    AIMessage,
    AITextPart,
    AITool,
    AIToolCallPart,
    AIToolResultPart,
    ProviderError,
    StreamDone,
    StreamEvent,
    StreamTextDelta,
    StreamThinkingDelta,
    StreamToolCall,
    answered_by,
    provider_error,
)
from roomkit.providers.ai.finish_reason import FinishReason
from roomkit.providers.ai.image_parts import image_part_uri
from roomkit.providers.ai.tool_calls import CallIds, call_garbled, call_partial, tool_arguments
from roomkit.providers.ai.tool_declaration import declared_parameters

OUTPUT = "openai.responses.output"
"""The done event's metadata key holding the answer's output items, as the
next request of the tool loop sends them back."""

INCLUDE = ["reasoning.encrypted_content"]
"""What every request asks back: the reasoning as an opaque payload, the only
form of it a request that stores nothing can send again."""

_MAX_OUTPUT_INDEX = 4096
"""Past this an item event's index is no answer's: its output is never that
long, and a list built up to it would be the server's to size."""


def malformed(reason: str, *, provider: str) -> ProviderError:
    """The failure of an answer that is not the Responses wire's: final."""
    return ProviderError(reason, retryable=False, provider=provider)


def unwritable(reason: str, *, provider: str) -> ProviderError:
    """The failure of a request the provider cannot write: final, and nothing
    is sent."""
    return ProviderError(
        reason, retryable=False, provider=provider, context_overflow=False, before_request=True
    )


class _FailedError(Exception):
    """A failed or cancelled answer, its error object kept for the status it
    describes (:func:`provider_error`)."""

    def __init__(self, message: str, body: Any) -> None:
        super().__init__(message)
        self.body = body


def failed(value: Mapping[str, Any], *, provider: str) -> ProviderError:
    """The failure a failed or cancelled response, or an ``error`` event,
    names: its code and its message. The status it describes decides whether
    it is retried, else its words (RFC §6.7)."""
    error = value.get("error")
    if error is None:
        error = value
    described = error if isinstance(error, Mapping) else {}
    code = described.get("code")
    message = described.get("message")
    said = (
        f"{code if isinstance(code, str) else 'provider_error'}: "
        f"{message if isinstance(message, str) else 'Responses generation failed'}"
    )
    return provider_error(_FailedError(said, error), provider=provider)


# -- The request ---------------------------------------------------------------


@dataclass
class _Entry:
    """One message of the conversation as the input writes it: a round
    that called, a tool result, or a message of text and images."""

    role: str
    text: str = ""
    parts: list[dict[str, Any]] = field(default_factory=list)
    calls: list[AIToolCallPart] = field(default_factory=list)
    call_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


def responses_input(messages: Sequence[AIMessage], *, provider: str) -> list[dict[str, Any]]:
    """The conversation as Responses input. Every image is read before an
    earlier answer's output is: an image that does not read is reported as
    such (RFC §6.4)."""
    entries = [entry for message in messages for entry in _entries(message, provider)]
    items: list[dict[str, Any]] = []
    for entry in entries:
        _append(items, entry, provider)
    return items


def _entries(message: AIMessage, provider: str) -> list[_Entry]:
    """The entries *message* is: a round that called, whatever results it
    also holds (left out, as on Chat Completions); one tool result per
    result, then their images on a user message (a tool result carries text
    only); or the message itself."""
    content = message.content
    if isinstance(content, str):
        return [_Entry(role=message.role, text=content, metadata=message.metadata)]
    if any(isinstance(part, AIToolCallPart) for part in content):
        return [_entry(message, provider)]
    results = [part for part in content if isinstance(part, AIToolResultPart)]
    if not results:
        return [_entry(message, provider)]
    entries: list[_Entry] = []
    images: list[dict[str, Any]] = []
    for result in results:
        text, result_images = result.split_for_message()
        entries.append(
            _Entry(role="tool", text=text, call_id=result.tool_call_id, metadata=message.metadata)
        )
        images.extend(_image(image, provider) for image in result_images)
    if images:
        entries.append(_Entry(role="user", parts=images))
    return entries


def _entry(message: AIMessage, provider: str) -> _Entry:
    """A message of parts: what it says, its images in their place, its
    calls; a message that calls is the assistant's round."""
    texts: list[str] = []
    parts: list[dict[str, Any]] = []
    calls: list[AIToolCallPart] = []
    for part in message.content:
        if isinstance(part, AITextPart):
            texts.append(part.text)
            parts.append({"type": "input_text", "text": part.text})
        elif isinstance(part, AIImagePart):
            parts.append(_image(part, provider))
        elif isinstance(part, AIToolCallPart):
            calls.append(part)
    text = "".join(texts)
    if calls:
        return _Entry(role="assistant", text=text, calls=calls, metadata=message.metadata)
    return _Entry(role=message.role, text=text, parts=parts, metadata=message.metadata)


def _image(part: AIImagePart, provider: str) -> dict[str, Any]:
    return {"type": "input_image", "image_url": image_part_uri(part, provider=provider)}


def _append(items: list[dict[str, Any]], entry: _Entry, provider: str) -> None:
    """Add *entry* to the input: an assistant's earlier output as it came
    when its message keeps it, else what it said and its calls; a tool
    result; anything else a user's message, a system message's included,
    never promoted to instructions."""
    if entry.role == "assistant":
        output = entry.metadata.get(OUTPUT)
        if output is not None:
            _replay(items, entry, output, provider)
            return
        if entry.text:
            items.append({"role": "assistant", "content": entry.text})
        items.extend(_function_call(call) for call in entry.calls)
    elif entry.role == "tool":
        if entry.call_id is None:
            raise unwritable("a tool result has no call id", provider=provider)
        items.append(
            {"type": "function_call_output", "call_id": entry.call_id, "output": entry.text}
        )
    else:
        content: str | list[dict[str, Any]] = entry.parts or entry.text
        items.append({"role": "user", "content": content})


def _replay(items: list[dict[str, Any]], entry: _Entry, output: Any, provider: str) -> None:
    """An answer's output items sent back as they came, without letting them
    say more than its round did: a call goes with the id and the arguments
    the loop gave it, keeping its item id, and one the loop dropped (past its
    bound on a round's calls) goes no more; the text must still be the
    round's."""
    if not isinstance(output, list):
        raise unwritable("invalid Responses output metadata", provider=provider)
    text: list[str] = []
    calls = iter(entry.calls)
    for item in output:
        kind = item.get("type") if isinstance(item, Mapping) else None
        if kind == "reasoning":
            _check(_reasoning_refusal(item), unwritable, provider)
            items.append(deepcopy(dict(item)))
        elif kind == "message":
            _check(_message_text(item, text, []), unwritable, provider)
            items.append(deepcopy(dict(item)))
        elif kind == "function_call":
            call = next(calls, None)
            if call is None:
                continue
            if item.get("name") != call.name:
                raise unwritable("Responses replay changed a tool name", provider=provider)
            replayed = _function_call(call)
            if isinstance(item.get("id"), str):
                replayed["id"] = item["id"]
            items.append(replayed)
        else:
            raise unwritable("unsupported Responses replay item", provider=provider)
    if "".join(text) != entry.text or next(calls, None) is not None:
        raise unwritable(
            "Responses replay does not match the assistant message", provider=provider
        )


def _function_call(call: AIToolCallPart) -> dict[str, Any]:
    return {
        "type": "function_call",
        "call_id": call.id,
        "name": call.name,
        "arguments": json.dumps(call.arguments),
    }


def request_body(
    *,
    model: str,
    items: list[dict[str, Any]],
    tools: Sequence[AITool],
    namespace: tuple[str, str] | None,
    schema: dict[str, Any] | None,
    instructions: str | None,
    effort: str | None,
    extra_body: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """The body of a stateless, streamed request: *items* as its input, the
    function *tools* flat or under *namespace* (each call of the input then
    carries it), the answer constrained to *schema* strictly when there is
    one, the system prompt as ``instructions``, *effort* as the reasoning's,
    and *extra_body* over all of it."""
    declared: list[dict[str, Any]] = [
        {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": declared_parameters(tool.parameters),
            "strict": False,
        }
        for tool in tools
    ]
    if namespace is not None:
        name, description = namespace
        for item in items:
            if item.get("type") == "function_call":
                item["namespace"] = name
        declared = (
            [{"type": "namespace", "name": name, "description": description, "tools": declared}]
            if declared
            else []
        )
    body: dict[str, Any] = {
        "model": model,
        "input": items,
        "stream": True,
        "store": False,
        "include": list(INCLUDE),
        "tools": declared,
    }
    if schema is not None:
        format_ = {"type": "json_schema", "name": "response", "schema": schema, "strict": True}
        body["text"] = {"format": format_}
    if instructions is not None:
        body["instructions"] = instructions
    if effort is not None:
        body["reasoning"] = {"effort": effort}
    body.update(extra_body or {})
    return body


# -- The answer ----------------------------------------------------------------


@dataclass
class _Whole:
    """A terminal response as the wire reads it: its reasoning, its text, its
    calls (id, name, arguments as text), its end."""

    thinking: str
    text: str
    calls: list[tuple[Any, str, str]]
    done: StreamDone


def _check(refusal: str | None, failure: Any, provider: str) -> None:
    if refusal is not None:
        raise failure(refusal, provider=provider)


def _reasoning_refusal(item: Mapping[str, Any]) -> str | None:
    """Why *item* is no reasoning item a request that stores nothing can
    send back: it has no opaque payload, and an id alone names nothing."""
    payload = item.get("encrypted_content")
    if item.get("type") != "reasoning" or not isinstance(payload, str) or not payload:
        return "stateless reasoning replay requires an encrypted reasoning item"
    return None


def _message_text(message: Mapping[str, Any], text: list[str], refusal: list[str]) -> str | None:
    """Add to *text* what an output message says, its refusals included,
    which *refusal* also gathers; or say why the message does not read."""
    if message.get("role") != "assistant":
        return "Responses output message has an invalid role"
    parts = message.get("content")
    if not isinstance(parts, list):
        return "Responses output message has no content array"
    for part in parts:
        kind = part.get("type") if isinstance(part, Mapping) else None
        if kind not in ("output_text", "refusal"):
            return "unsupported Responses output content"
        said = part.get("text" if kind == "output_text" else "refusal")
        if not isinstance(said, str):
            return "Responses text part has no text"
        text.append(said)
        if kind == "refusal":
            refusal.append(said)
    return None


def _reasoning_text(item: Mapping[str, Any]) -> str:
    """What a reasoning item shows of the model's reasoning: its ``summary``
    parts, then its ``content`` parts. Most show none, the reasoning itself
    in their opaque payload."""
    said: list[str] = []
    for member in ("summary", "content"):
        parts = item.get(member)
        for part in parts if isinstance(parts, list) else []:
            text = part.get("text") if isinstance(part, Mapping) else None
            if isinstance(text, str):
                said.append(text)
    return "".join(said)


def _count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _usage(value: Any) -> dict[str, int]:
    """A response's usage in roomkit's counters, a cache read apart from the
    input it is a share of (RFC §6.4); a counter not reported stays unknown."""
    if not isinstance(value, Mapping):
        return {}
    details = value.get("input_tokens_details")
    cached = _count(details.get("cached_tokens")) if isinstance(details, Mapping) else None
    cached = cached or 0
    usage: dict[str, int] = {}
    input_tokens = _count(value.get("input_tokens"))
    if input_tokens is not None:
        usage["input_tokens"] = max(input_tokens - cached, 0)
        if cached:
            usage["cache_read_input_tokens"] = min(cached, input_tokens)
    output_tokens = _count(value.get("output_tokens"))
    if output_tokens is not None:
        usage["output_tokens"] = output_tokens
    details = value.get("output_tokens_details")
    reasoning = _count(details.get("reasoning_tokens")) if isinstance(details, Mapping) else None
    if reasoning is not None:
        usage["reasoning_tokens"] = reasoning
    return usage


def _incomplete(reason: Any) -> FinishReason | None:
    """Why an incomplete response stopped, in the contract's words (RFC
    §6.7): its output cap, as one that gives no reason; a filter's stop; no
    reason for a word the contract does not hold."""
    if reason is None or reason == "max_output_tokens" or not isinstance(reason, str):
        return FinishReason.LENGTH
    if reason == "content_filter":
        return FinishReason.CONTENT_FILTER
    return None


def _response(value: Mapping[str, Any], *, asked: str, provider: str) -> _Whole:
    """A terminal response read whole: only one that completed or stopped
    incomplete gives its calls."""
    status = value.get("status")
    if not isinstance(status, str):
        raise malformed("Responses answer has no status", provider=provider)
    if status in ("failed", "cancelled"):
        raise failed(value, provider=provider)
    if status not in ("completed", "incomplete"):
        raise malformed("Responses answer is not terminal", provider=provider)
    output = value.get("output")
    if not isinstance(output, list):
        raise malformed("Responses answer has no output array", provider=provider)
    text: list[str] = []
    refusal: list[str] = []
    thinking: list[str] = []
    calls: list[tuple[Any, str, str]] = []
    replay: list[Any] = []
    for item in output:
        kind = item.get("type") if isinstance(item, Mapping) else None
        if kind == "message":
            _check(_message_text(item, text, refusal), malformed, provider)
        elif kind == "function_call":
            calls.append(_raw_call(item, provider))
        elif kind == "reasoning":
            thinking.append(_reasoning_text(item))
            # A reasoning item the cap cut has no payload and goes back no
            # more; a whole one needs its payload.
            if status == "incomplete" and item.get("encrypted_content") is None:
                continue
            _check(_reasoning_refusal(item), malformed, provider)
        else:
            raise malformed("unsupported Responses output item", provider=provider)
        replay.append(deepcopy(item))
    if status == "incomplete":
        details = value.get("incomplete_details")
        finish = _incomplete(details.get("reason") if isinstance(details, Mapping) else None)
    else:
        finish = FinishReason.TOOL_CALLS if calls else FinishReason.STOP
    model = value.get("model")
    # A refusal stays the answer's text, and the end names it, as Chat's
    # ``refusal`` does: a constrained answer then fails as a refusal.
    metadata: dict[str, Any] = {
        **answered_by(model if isinstance(model, str) else None, asked, "".join(refusal)),
        OUTPUT: replay,
    }
    done = StreamDone(finish_reason=finish, usage=_usage(value.get("usage")), metadata=metadata)
    return _Whole(thinking="".join(thinking), text="".join(text), calls=calls, done=done)


def _raw_call(item: Mapping[str, Any], provider: str) -> tuple[Any, str, str]:
    name = item.get("name")
    if not isinstance(name, str):
        raise malformed("function call has no name", provider=provider)
    arguments = item.get("arguments")
    if arguments is None:
        arguments = ""
    elif not isinstance(arguments, str):
        arguments = json.dumps(arguments, separators=(",", ":"))
    call_id = item.get("call_id")
    return (call_id if isinstance(call_id, str) else ""), name, arguments


def _check_namespace(value: Mapping[str, Any], expected: str | None, provider: str) -> None:
    """Refuse an answer that calls in a namespace the request did not
    declare, before any of its calls is released."""
    output = value.get("output")
    for item in output if isinstance(output, list) else []:
        if not isinstance(item, Mapping) or item.get("type") != "function_call":
            continue
        namespace = item.get("namespace")
        if namespace is not None and (not isinstance(namespace, str) or namespace != expected):
            raise malformed(
                "Responses function call has an unexpected namespace", provider=provider
            )


def _end(whole: _Whole, *, thinking: bool, text: str) -> list[StreamEvent]:
    """The end of an answer: its reasoning when *thinking* (not streamed),
    *text* (what was not), its calls, each under an id of its own and read
    for its ending as every provider reads them (RFC §6.4), then its done
    event."""
    events: list[StreamEvent] = []
    if thinking and whole.thinking:
        events.append(StreamThinkingDelta(thinking=whole.thinking))
    if text:
        events.append(StreamTextDelta(text=text))
    ids = CallIds()
    finish = whole.done.finish_reason
    final = len(whole.calls) - 1
    for n, (call_id, name, raw) in enumerate(whole.calls):
        events.append(
            StreamToolCall(
                id=ids(call_id, name),
                name=name,
                arguments=tool_arguments(raw),
                partial=call_partial(raw, finish, last=n == final),
                garbled=call_garbled(raw, finish, last=n == final),
            )
        )
    events.append(whole.done)
    return events


class ResponsesFold:
    """The events of one answer folded into the provider's stream: text and
    reasoning as they come, the calls and the end once the terminal event
    came. Completed item events stand for a terminal output the server left
    empty, in their index order."""

    def __init__(self, *, namespace: str | None, asked: str, provider: str) -> None:
        self._namespace = namespace
        self._asked = asked
        self._provider = provider
        self._text: list[str] = []
        self._reasoned = False
        """Whether the reasoning came as it was written: the terminal
        response then has nothing to add of it."""
        self._completed: dict[int, Any] = {}
        self._pending: set[int] = set()

    def take(self, data: Any) -> tuple[list[StreamEvent], bool]:
        """What one event gives, and whether it ended the answer."""
        kind = data.get("type") if isinstance(data, Mapping) else None
        if not isinstance(kind, str):
            raise malformed("Responses event has no type", provider=self._provider)
        if kind in ("response.output_item.added", "response.output_item.done"):
            self._record(data, done=kind.endswith(".done"))
        elif kind in ("response.output_text.delta", "response.refusal.delta"):
            delta = data.get("delta")
            if not isinstance(delta, str):
                raise malformed("Responses text delta is not text", provider=self._provider)
            self._text.append(delta)
            return ([StreamTextDelta(text=delta)] if delta else []), False
        elif kind in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
            # One that is no text or empty has nothing to read: the terminal
            # response's reasoning then stands.
            delta = data.get("delta")
            if isinstance(delta, str) and delta:
                self._reasoned = True
                return [StreamThinkingDelta(thinking=delta)], False
        elif kind in ("response.completed", "response.incomplete"):
            return self._terminal(data, kind.removeprefix("response.")), True
        elif kind in ("response.failed", "response.cancelled"):
            response = data.get("response")
            said = response if isinstance(response, Mapping) else data
            raise failed(said, provider=self._provider)
        elif kind == "error":
            raise failed(data, provider=self._provider)
        # Any other event is the answer's lifecycle or composition: the
        # terminal response owns the calls.
        return [], False

    def whole(self, value: Any) -> list[StreamEvent]:
        """A JSON response answered in place of its stream, read as a terminal
        event's is."""
        if not isinstance(value, Mapping):
            raise malformed("Responses answer has no status", provider=self._provider)
        _check_namespace(value, self._namespace, self._provider)
        whole = _response(value, asked=self._asked, provider=self._provider)
        return _end(whole, thinking=True, text=whole.text)

    def _record(self, event: Mapping[str, Any], *, done: bool) -> None:
        index = event.get("output_index")
        if type(index) is not int or not 0 <= index < _MAX_OUTPUT_INDEX:
            raise malformed("Responses item has an invalid output index", provider=self._provider)
        item = event.get("item")
        if not isinstance(item, Mapping):
            raise malformed("Responses item event has no item", provider=self._provider)
        if done:
            previous = self._completed.get(index)
            if previous is not None and previous != item:
                raise malformed("Responses completed items conflict", provider=self._provider)
            self._completed[index] = deepcopy(dict(item))
            self._pending.discard(index)
        elif index not in self._completed:
            self._pending.add(index)

    def _terminal(self, data: Mapping[str, Any], expected: str) -> list[StreamEvent]:
        response = data.get("response")
        if response is None:
            raise malformed("terminal Responses event has no response", provider=self._provider)
        if not isinstance(response, Mapping) or response.get("status") != expected:
            raise malformed(
                "Responses terminal event and status disagree", provider=self._provider
            )
        response = self._filled(dict(response))
        _check_namespace(response, self._namespace, self._provider)
        whole = _response(response, asked=self._asked, provider=self._provider)
        streamed = "".join(self._text)
        if not whole.text.startswith(streamed):
            raise malformed(
                "Responses terminal text differs from its streamed text", provider=self._provider
            )
        return _end(whole, thinking=not self._reasoned, text=whole.text[len(streamed) :])

    def _filled(self, response: dict[str, Any]) -> dict[str, Any]:
        """*response* with the completed items as its output when it came
        with none. A full output stands; a missing one is no invitation to
        repair a format not known."""
        output = response.get("output")
        if not isinstance(output, list) or output:
            return response
        if self._pending and response.get("status") == "completed":
            raise malformed(
                "Responses ended with unfinished output items", provider=self._provider
            )
        indices = sorted(self._completed)
        if indices != list(range(len(indices))):
            raise malformed(
                "Responses completed output has missing items", provider=self._provider
            )
        response["output"] = [self._completed[index] for index in indices]
        return response
