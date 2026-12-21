"""The scripted agent of a scenario: the Python core's own AI channel over a
scripted model and scripted tools.

roomkit-specs ``conformance/README.md`` ("Scripted agents") defines it: an
``ai`` channel with a ``model`` is the implementation's AI channel, whose
provider answers its n-th generation with the model's n-th round, and whose
tools each answer every call one way.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from roomkit import (
    Agent,
    AIChannelTurnConfig,
    AIRouter,
    FallbackRouter,
    RouteRequest,
)
from roomkit.channels.ai import AIChannel
from roomkit.core.exceptions import ToolFailedError, ToolRefusedError, UnservedToolCallError
from roomkit.models.channel import RetryPolicy
from roomkit.models.event import RoomEvent
from roomkit.models.tool_call import ToolCallEvent
from roomkit.providers.ai import (
    AIContext,
    AIImagePart,
    AIProvider,
    AIResponse,
    AITextPart,
    AIThinkingPart,
    AITool,
    AIToolCall,
    ChatDialect,
    FinishReason,
    ModelInfo,
    ModelPricing,
    ServedCall,
    chat_messages,
)
from roomkit.providers.ai.base import (
    AIMessage,
    ProviderError,
    StreamDone,
    StreamEvent,
    StreamTextDelta,
    StreamThinkingDelta,
    StreamToolCallDelta,
    StreamUsage,
    response_stream_events,
    stream_call_of,
)
from roomkit.providers.ai.response_schema import (
    check_schema_answer,
    checked_stream,
    schema_for_generate,
)
from roomkit.providers.ai.tool_calls import is_malformed_call
from roomkit.providers.utils import _aclose_stream
from roomkit.tasks import CancelTaskTool, TaskStatusTool, post_task_progress
from roomkit.tools import (
    ConsecutiveRounds,
    ToolRepeatPolicy,
    current_response_metadata,
    current_tool_actor_id,
    current_tool_allowed_names,
    current_tool_call,
    current_tool_report,
    current_tool_requester,
    wait_for_steering,
)
from roomkit.tools.compose import compose_tool_handlers
from roomkit.tools.concurrency import ExclusiveToolGroup
from roomkit.tools.human_input import HumanInputToolHandler
from roomkit.tools.policy import ToolPolicy
from tests.conformance._acp_handler import ScriptedExternalHandler
from tests.conformance._classifier import ClassifierRecords
from tests.conformance._continuation import continuation_options
from tests.conformance._host_verbs import call_from_tool
from tests.conformance._mcp import Connected, host_tools, tool_handlers
from tests.conformance._memory import Compacted, scripted_memory
from tests.conformance._sandbox import sandbox_options
from tests.conformance._script_executor import ScriptedScriptExecutor
from tests.conformance._skills import scripted_skill_registry
from tests.conformance._speaking import speaking_options
from tests.conformance._thinking import thinking_options

if TYPE_CHECKING:
    from roomkit.channels._turn_config import ConfigProvider
    from roomkit.core.framework import RoomKit
    from roomkit.models.channel import ChannelBinding
    from roomkit.models.context import RoomContext
    from roomkit.skills import SkillRegistry
    from tests.conformance._audits import Auditors
    from tests.conformance._script import Gates


TOOL_SEARCH_SETTINGS = (
    "tool_search",
    "tool_search_pinned",
    "tool_search_threshold",
    "tool_search_threshold_pct",
    "tool_search_miss_hint",
    "tool_search_threshold_tokens",
)


CHAT_DIALECT_OPTIONS: dict[str, type] = {
    "thinking_field": str,
    "names_tool_results": bool,
    "flattens_text": bool,
    "round_thinking_required": bool,
    "round_thinking_placeholder": str,
}
"""The core's ``ChatDialect`` options a scripted model's ``chat_dialect``
states, each with its type."""


def chat_dialect_of(options: Any) -> ChatDialect:
    """The core's ``ChatDialect`` under the options *options* states (README,
    ``model.chat_dialect``); one that does not read, or that the core
    refuses, fails the scenario."""
    if not isinstance(options, Mapping):
        raise TypeError(f"chat_dialect {options!r}: not an object of options")
    for name, value in options.items():
        kind = CHAT_DIALECT_OPTIONS.get(name)
        if kind is None:
            raise TypeError(f"chat_dialect.{name}: no such option")
        if not isinstance(value, kind):
            raise TypeError(f"chat_dialect.{name}: {value!r} is not of its type")
    return ChatDialect(**options)


class ModelPastItsScriptError(Exception):
    """The agent asked the scripted model for a generation its script lacks."""


class ModelFailedError(Exception):
    """What a round's ``fails`` raises, once its deltas are written."""


class ConstructionRefusedError(Exception):
    """The implementation refused to build a scripted agent's channel: a
    ``register_channel`` call's ``invalid_argument`` (README, "Errors")."""


_IMAGE_REFUSED = "the model's provider cannot send this image"
"""What a model that cannot send an author's image refuses a request with
(README, ``model.refuses_images``)."""


class ScriptedModel(AIProvider):
    """A provider answering each generation with the next round of a script,
    and keeping what each request carried; *labelled* reads a call's
    arguments as it is written, each ``$<label>`` naming what the run made."""

    def __init__(
        self,
        rounds: list[Mapping[str, Any]],
        gates: Gates,
        *,
        vision: bool = False,
        deferred_tools: bool = False,
        labelled: Callable[[Any], Any] | None = None,
        pricing: Mapping[str, Any] | None = None,
        context_window: int | None = None,
        max_tools: int | None = None,
        name: str = "scripted",
        provider: str = "scripted",
        chat_dialect: Mapping[str, Any] | None = None,
        response_schema: bool = False,
        response_schema_with_tools: bool = False,
        streaming: bool = True,
        fails_once_closed: bool = False,
        stream_text_only: bool = False,
        refuses_images: bool = False,
    ) -> None:
        self._fails_once_closed = fails_once_closed
        self._stream_text_only = stream_text_only
        self._refuses_images = refuses_images
        self._closed = False
        self._chat_dialect = None if chat_dialect is None else chat_dialect_of(chat_dialect)
        self._response_schema = response_schema
        self._streaming = streaming
        self._response_schema_with_tools = response_schema_with_tools
        self._context_window = context_window
        self._max_tools = max_tools
        self._name = name
        self._provider = provider
        self._rounds = list(rounds)
        self._gates = gates
        self._vision = vision
        self._deferred_tools = deferred_tools
        self._pricing = ModelPricing.model_validate(pricing) if pricing is not None else None
        self._labelled = labelled
        self.requests: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return self._provider

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def supports_vision(self) -> bool:
        return self._vision

    @property
    def supports_deferred_tools(self) -> bool:
        return self._deferred_tools

    @property
    def max_tools(self) -> int | None:
        return self._max_tools

    @property
    def supports_structured_streaming(self) -> bool:
        return self._streaming and not self._stream_text_only

    @property
    def supports_streaming(self) -> bool:
        """Whether the model streams text alone (README, ``model.stream_text_only``),
        the contract's default otherwise."""
        return self._stream_text_only or super().supports_streaming

    @property
    def supports_response_schema(self) -> bool:
        return self._response_schema

    @property
    def supports_response_schema_with_tools(self) -> bool:
        return self._response_schema_with_tools

    def catalog_entry(self) -> ModelInfo | None:
        """The model's catalogue entry, with the price and the context window
        the scenario gives it; none for a model the scenario gives neither."""
        if self._pricing is None and self._context_window is None:
            return None
        return ModelInfo(
            id=self.model_name, pricing=self._pricing, context_window=self._context_window
        )

    async def close(self) -> None:
        """Closed for good when the scenario says so, as a client its close
        released (README, ``model.fails_once_closed``)."""
        self._closed = self._fails_once_closed

    def _refuse_closed(self) -> None:
        if self._closed:
            raise ProviderError("the model was closed", provider=self._provider)

    async def generate(self, context: AIContext) -> AIResponse:
        self._refuse_closed()
        self._refuse_unsupported(context)
        self._refuse_images(context)
        round_ = self._next_round(context, "generate")
        await self._hold(round_)
        if "fails" in round_:
            raise ModelFailedError(round_["fails"])
        _refuse(round_)
        response = _response(round_, self._labelled)
        # As a real provider: a round that calls, or that ended on a call its
        # provider could not hand over, is no answer (RFC §6.7).
        if not response.tool_calls and not is_malformed_call(response.finish_reason):
            _check_answer(context, response.content, response.finish_reason, self._provider)
        return response

    def _refuse_images(self, context: AIContext) -> None:
        """Refuse, before the request is made or kept, a request carrying an
        image the model's provider cannot send (README, ``model.refuses_images``):
        a refusal of the content, neither retryable nor before any request."""
        if self._refuses_images and any(
            isinstance(part, AIImagePart)
            for message in context.messages
            if isinstance(message.content, list)
            for part in message.content
        ):
            raise ProviderError(_IMAGE_REFUSED, provider=self._provider)

    async def generate_stream(self, context: AIContext) -> AsyncIterator[str]:
        """The round's text in its deltas, the model waiting between two
        (README, ``model.stream_text_only``); a round that ``fails`` raises
        once they are written, one that ``refuses`` then refuses."""
        self._refuse_closed()
        self._refuse_images(context)
        round_ = self._next_round(context, "generate_stream")
        await self._hold(round_)
        for position, delta in enumerate(_deltas(round_)):
            if position:
                await asyncio.sleep(0)
            yield delta
        if (message := round_.get("fails")) is not None:
            raise ModelFailedError(message)
        _refuse(round_)

    def _refuse_unsupported(self, context: AIContext) -> None:
        """Refuse, before the request is made or kept, a schema the model
        cannot take (README, ``model.response_schema``)."""
        schema_for_generate(
            context,
            supported=self._response_schema,
            with_tools=self._response_schema_with_tools,
            provider=self._provider,
        )

    async def _hold(self, round_: Mapping[str, Any]) -> None:
        """Hold the round at its ``gate``, before it writes anything."""
        if (gate := round_.get("gate")) is not None:
            await self._gates.hold(gate)

    async def generate_structured_stream(self, context: AIContext) -> AsyncIterator[StreamEvent]:
        """The round's events, under a response schema refused before the
        request when the model takes none, and checked before its done event
        (README, ``model.response_schema``)."""
        self._refuse_closed()
        if not self.supports_structured_streaming:
            stream = super().generate_structured_stream(context)
        else:
            self._refuse_unsupported(context)
            self._refuse_images(context)
            stream = checked_stream(
                self._scripted_stream(context), context, provider=self._provider, refusal=_refused
            )
        try:
            async for event in stream:
                yield event
        finally:
            await _aclose_stream(stream)

    async def _scripted_stream(self, context: AIContext) -> AsyncIterator[StreamEvent]:
        """The round's text as its deltas, then its calls and its end; a round
        that ``fails`` raises once its deltas are written, once its calls are
        with ``failure_after_calls``, or once its end is with
        ``failure_after_done``. The model waits between two deltas,
        so each reaches the reader apart: deltas yielded without waiting may
        cross as one (RFC §10.6.4)."""
        round_ = self._next_round(context, "generate_structured_stream")
        # What the model tells it used as its stream starts, before its gate.
        if (told := round_.get("usage_at_start")) is not None:
            yield StreamUsage(usage=dict(told))
        await self._hold(round_)
        if "whole_response" in round_:
            for event in response_stream_events(_response(round_, self._labelled)):
                yield event
            return
        if "stream" in round_:
            for event in _stream_events(round_, self._labelled):
                if isinstance(event, StreamDone) and "before_done_gate" in round_:
                    await self._gates.hold(round_["before_done_gate"])
                yield event
                await asyncio.sleep(0)
            return
        for piece in round_.get("thinking", []):
            yield StreamThinkingDelta(thinking=piece)
            await asyncio.sleep(0)
        for position, delta in enumerate(_deltas(round_)):
            if position:
                await asyncio.sleep(0)
            yield StreamTextDelta(text=delta)
        # The calls and the end as generate()'s whole response gives them.
        response = _response(round_, self._labelled)
        events = list(response_stream_events(response.model_copy(update={"content": ""})))
        if round_.get("failure_after_calls"):
            for event in events:
                if not isinstance(event, StreamDone):
                    yield event
            events = [event for event in events if isinstance(event, StreamDone)]
        if round_.get("failure_after_done"):
            for event in events:
                yield event
            events = []
        if (message := round_.get("fails")) is not None:
            raise ModelFailedError(message)
        _refuse(round_)
        # A round that ends without its done event stops after its calls.
        for event in events:
            if isinstance(event, StreamDone) and round_.get("done") is False:
                return
            if isinstance(event, StreamDone) and "before_done_gate" in round_:
                await self._gates.hold(round_["before_done_gate"])
            yield event

    def _next_round(self, context: AIContext, method: str) -> Mapping[str, Any]:
        self.requests.append(
            {
                "method": method,
                "messages": messages(context),
                "tool_results": tool_results(context),
                "deferred_tools": [tool.name for tool in context.tools if tool.defer_loading],
                "capability_prompt": context.metadata.get("capability_prompt"),
                "system_prompt": context.system_prompt,
                "temperature": context.temperature,
                "max_tokens": context.max_tokens,
                "reasoning_effort": context.reasoning_effort,
                "thinking_budget": context.thinking_budget,
                "enable_thinking": context.enable_thinking,
                "response_schema": context.response_schema,
                **provider_room_context(context),
                "tools": {
                    tool.name: position for position, tool in enumerate(context.tools or [])
                },
                "tool_names": [tool.name for tool in context.tools or []],
                "tool_definitions": {
                    tool.name: {"description": tool.description, "parameters": tool.parameters}
                    for tool in context.tools or []
                },
            }
        )
        if self._chat_dialect is not None:
            self.requests[-1]["chat_messages"] = chat_messages(
                context.messages,
                context.system_prompt,
                self._chat_dialect,
                provider=self._provider,
            )
        position = len(self.requests) - 1
        if position >= len(self._rounds):
            raise ModelPastItsScriptError(f"generation {position + 1} is past the script")
        return self._rounds[position]


def provider_room_context(context: AIContext) -> dict[str, Any]:
    """Snapshot the room and outgoing-target metadata the provider is handed."""
    return {
        "room": context.room.model_dump(mode="json") if context.room is not None else None,
        "target_capabilities": (
            context.target_capabilities.model_dump(mode="json")
            if context.target_capabilities is not None
            else None
        ),
        "target_media_types": [kind.value for kind in context.target_media_types],
    }


def _refused(done: StreamDone) -> str | None:
    """Why a scripted round declined to answer: its ``refusal`` finish reason."""
    return "refusal" if done.finish_reason == "refusal" else None


def _check_answer(
    context: AIContext, content: str, finish_reason: FinishReason | None, provider: str
) -> None:
    """Refuse a whole answer that did not deliver the JSON document its
    schema asks for (RFC §6.7); none is checked without a schema."""
    if context.response_schema is None:
        return
    check_schema_answer(
        content,
        schema=context.response_schema,
        provider=provider,
        refusal="refusal" if finish_reason == "refusal" else None,
        finish_reason=finish_reason,
    )


def _refuse(round_: Mapping[str, Any]) -> None:
    """Raise the provider's refusal a round's ``refuses`` names: an error with
    its HTTP status and its provider, worth another try when it says so (RFC
    §6.4)."""
    if (refusal := round_.get("refuses")) is not None:
        raise ProviderError(
            refusal["message"],
            retryable=bool(refusal.get("retryable", False)),
            status_code=refusal["status"],
            context_overflow=refusal.get("context_overflow"),
            provider=refusal.get("provider", ""),
            retry_after=refusal.get("retry_after"),
            vendor_error=refusal.get("vendor_error"),
        )


def _deltas(round_: Mapping[str, Any]) -> list[str]:
    """The pieces a round writes its text in: its ``deltas``, or its whole text."""
    if "deltas" in round_:
        return list(round_["deltas"])
    text = round_.get("text", "")
    return [text] if text else []


def _tool_call(call: Mapping[str, Any], labelled: Callable[[Any], Any] | None) -> AIToolCall:
    written = labelled or (lambda arguments: arguments)
    return AIToolCall(
        id=call["id"],
        name=call["name"],
        arguments=written(dict(call.get("arguments", {}))),
        metadata=dict(call.get("metadata", {})),
        served=None if call.get("served") is None else ServedCall(**call["served"]),
        partial=bool(call.get("cut", False)),
    )


def _response(
    round_: Mapping[str, Any], labelled: Callable[[Any], Any] | None = None
) -> AIResponse:
    calls = [_tool_call(call, labelled) for call in round_.get("calls", [])]
    whole = round_.get("whole_response", {})
    parts = whole.get("thinking_parts")
    return AIResponse(
        content="".join(_deltas(round_)),
        thinking=whole.get("thinking"),
        thinking_signature=whole.get("thinking_signature"),
        thinking_parts=None if parts is None else [AIThinkingPart(**part) for part in parts],
        finish_reason=round_.get("finish_reason", "tool_calls" if calls else "stop"),
        usage=dict(round_.get("usage", {})),
        tool_calls=calls,
    )


def _stream_events(
    round_: Mapping[str, Any], labelled: Callable[[Any], Any] | None
) -> Iterator[StreamEvent]:
    """A round's ``stream``, in its order, then its end."""
    called = False
    for event in round_["stream"]:
        if "call" in event:
            called = True
            yield stream_call_of(_tool_call(event["call"], labelled))
        elif "text" in event:
            yield StreamTextDelta(text=event["text"])
        elif "tool_call_delta" in event:
            yield StreamToolCallDelta(**event["tool_call_delta"])
        else:
            yield StreamThinkingDelta(**event)
    if not round_.get("failure_after_done"):
        if "fails" in round_:
            raise ModelFailedError(round_["fails"])
        _refuse(round_)
    yield StreamDone(
        finish_reason=round_.get("finish_reason", "tool_calls" if called else "stop"),
        usage=dict(round_.get("usage", {})),
    )

    if round_.get("failure_after_done"):
        if "fails" in round_:
            raise ModelFailedError(round_["fails"])
        _refuse(round_)


def messages(context: AIContext) -> list[dict[str, Any]]:
    """The messages a request carries, in order: each one's role, its text
    parts joined, empty for a message that has none, and its text and image
    parts in order, None for a text content."""
    return message_records(context.messages)


def message_records(messages: list[AIMessage]) -> list[dict[str, Any]]:
    """*messages* as ``models`` reads a request's (:func:`messages`)."""
    return [
        {
            "role": message.role,
            "text": _text_of(message.content),
            "parts": _parts_of(message.content),
            "round": _round_of(message.content),
        }
        for message in messages
    ]


def _round_of(content: Any) -> list[dict[str, Any]] | None:
    """A message's reasoning, text and call parts in order, None for a text
    content."""
    if isinstance(content, str):
        return None
    read: list[dict[str, Any]] = []
    for part in content:
        kind = getattr(part, "type", None)
        if kind == "thinking":
            read.append(
                {"thinking": part.thinking, "signature": part.signature, "redacted": part.redacted}
            )
        elif kind == "text":
            read.append({"text": part.text})
        elif kind == "tool_call":
            read.append({"call": part.id, "arguments": part.arguments, "metadata": part.metadata})
    return read


def _parts_of(content: Any) -> list[dict[str, Any]] | None:
    if isinstance(content, str):
        return None
    parts: list[dict[str, Any]] = []
    for part in content:
        kind = getattr(part, "type", None)
        if kind == "text":
            parts.append({"text": part.text})
        elif kind == "image":
            parts.append({"image": part.url, "mime_type": part.mime_type})
    return parts


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(part.text for part in content if getattr(part, "type", None) == "text")


def tool_results(context: AIContext) -> list[dict[str, Any]]:
    """The tool results a request carries, in order, as the model reads them,
    and whether it reads each call as failed."""
    found: list[dict[str, Any]] = []
    for message in context.messages:
        if isinstance(message.content, str):
            continue
        for part in message.content:
            if getattr(part, "type", None) == "tool_result":
                found.append(
                    {
                        "tool_call_id": part.tool_call_id,
                        "name": part.name,
                        "content": result_content(part.result),
                        "is_error": part.is_error,
                        "references": part.references,
                    }
                )
    return found


def result_content(result: Any) -> Any:
    """A result as the model reads it: its text, or its text and image
    parts in order, as a message's ``parts`` are written; anything else (no
    result yet) as it is."""
    return _parts_of(result) if isinstance(result, list) else result


def returned_parts(parts: list[Mapping[str, Any]]) -> list[AITextPart | AIImagePart]:
    """The parts a tool that ``returns_parts`` answers, in order."""
    return [
        AITextPart(text=part["text"])
        if "text" in part
        else AIImagePart(url=part["image"], mime_type=part.get("mime_type"))
        for part in parts
    ]


_KINDS: dict[str, type[Exception]] = {}


def _error_of_kind(kind: str) -> type[Exception]:
    """An exception class named *kind*: what a tool that ``raises`` raises."""
    if kind not in _KINDS:
        _KINDS[kind] = type(kind, (Exception,), {})
    return _KINDS[kind]


_NATIVE_KINDS: dict[str, type[Exception]] = {"TimeoutError": TimeoutError}
"""The built-in classes a tool's ``raises_native`` names (README, Scripted agents)."""


def _raise_as_scripted(tool: Mapping[str, Any]) -> None:
    """Raises what a tool that ``raises`` names, an error of a class named
    after its kind, or what one that ``raises_native`` names, the built-in
    class itself: a ``TimeoutError`` is the class an expired bound is read
    from too (RFC §21.6)."""
    if "raises" in tool:
        raise _error_of_kind(tool["raises"]["kind"])(tool["raises"]["message"])
    if "raises_native" in tool:
        native = tool["raises_native"]
        raise _NATIVE_KINDS[native["kind"]](native["message"])


def _write_record(spec: Mapping[str, Any]) -> None:
    """Writes a tool's ``writes_record`` on the turn's record, when it answers one."""
    record = current_response_metadata()
    if record is not None:
        record.update(spec.get("writes_record", {}))


def _tool_handler(tools: list[Mapping[str, Any]], gates: Gates, kit: RoomKit | None = None) -> Any:
    from tests.conformance._report_claims import ReportClaims

    by_name = {tool["name"]: tool for tool in tools}
    claims = ReportClaims()

    async def handler(name: str, arguments: dict[str, Any]) -> Any:
        tool = by_name.get(name)
        if tool is None:
            # A name the scripted tools do not define: the kit's tools the
            # agent is given serve it (README, "Scripted agents").
            raise UnservedToolCallError(f"{name} is not this handler's")
        _write_record(tool)
        _write_structured_content(tool)
        if "posts_progress" in tool:
            assert kit is not None, "a tool posting progress needs the kit"
            await post_task_progress(kit, tool["posts_progress"])
        if tool.get("report_claim_probe") == "claim_then_gate":
            # The report claimed before the gate: a cut while the call is
            # held cuts it between its report and its end row (RFC §9.3).
            claimed = claims.claim()
            await gates.hold(tool["gate"])
            return [claimed]
        if (gate := tool.get("gate")) is not None:
            await gates.hold(gate)
        if tool.get("wait_for_steering"):
            await wait_for_steering()
        if "report_claim_probe" in tool:
            return claims.answer(tool["report_claim_probe"])
        if "host_calls" in tool:
            return await call_from_tool(tool["host_calls"], gates)
        if tool.get("returns_requester"):
            return json.dumps(current_tool_requester(), ensure_ascii=False)
        if tool.get("returns_report"):
            report = current_tool_report()
            return json.dumps(
                None if report is None else report.model_dump(mode="json"),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
        if tool.get("returns_actor"):
            return json.dumps(current_tool_actor_id(), ensure_ascii=False)
        if "returns" in tool:
            return str(tool["returns"])
        if "returns_json" in tool:
            return tool["returns_json"]
        if tool.get("returns_allowed_names"):
            names = current_tool_allowed_names()
            return None if names is None else sorted(names)
        if "returns_parts" in tool:
            return returned_parts(tool["returns_parts"])
        _raise_as_scripted(tool)
        if "fails" in tool:
            raise ToolFailedError(tool["fails"])
        if "refuses" in tool:
            raise ToolRefusedError(tool["refuses"])
        if tool.get("declines"):
            raise UnservedToolCallError(f"{name} is not this handler's")
        await asyncio.Event().wait()
        raise AssertionError("a tool that hangs never answers")

    return handler


def _write_structured_content(spec: Mapping[str, Any]) -> None:
    """Publish a scripted tool's copy through its actual public call context."""
    if "writes_structured_content" not in spec:
        return
    call = current_tool_call()
    if call is None:
        raise AssertionError("a scripted tool publishing a copy must run inside a call")
    call.structured_content = deepcopy(spec["writes_structured_content"])


class ScriptedAIRouter(AIRouter):
    """A router picking from a script (README, ``router``): each turn's start
    the next of ``turns``, each retry the next of ``retries``, the last of
    each repeating; a pick names a model as ``expect.models`` does. Keeps
    what each request carried, as ``expect.ai_routes`` reads it."""

    def __init__(self, spec: Mapping[str, Any], models: Mapping[str, ScriptedModel]) -> None:
        self._models = dict(models)
        self._picks = {"turn": list(spec["turns"]), "retry": list(spec.get("retries", [None]))}
        self._asked = {"turn": 0, "retry": 0}
        self._name = spec.get("name")
        self.requests: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        """The router's name (README, ``router.name``), its type's by default."""
        return self._name if self._name is not None else super().name

    async def route(self, request: RouteRequest) -> AIProvider | None:
        self.requests.append(
            {
                "reason": request.reason,
                "text": request.text,
                "previous": self._key(request.previous),
                "failed": _refusal(request.failed),
            }
        )
        picks = self._picks[request.reason]
        pick = picks[min(self._asked[request.reason], len(picks) - 1)]
        self._asked[request.reason] += 1
        return self._models[pick] if pick is not None else None

    def _key(self, provider: AIProvider | None) -> str | None:
        return next((key for key, model in self._models.items() if model is provider), None)


def _refusal(error: ProviderError | None) -> dict[str, Any] | None:
    """A retry's refusal as ``expect.ai_routes`` reads it."""
    if error is None:
        return None
    return {"status": error.status_code, "message": error.args[0] if error.args else str(error)}


def _scripted_model(
    spec: Mapping[str, Any], gates: Gates, labelled: Callable[[Any], Any] | None
) -> ScriptedModel:
    """The scripted model *spec* describes (README, "Scripted agents")."""
    return ScriptedModel(
        spec["rounds"],
        gates,
        streaming=spec.get("streaming", True),
        vision=bool(spec.get("vision", False)),
        labelled=labelled,
        pricing=spec.get("pricing"),
        context_window=spec.get("context_window"),
        max_tools=spec.get("max_tools"),
        name=spec.get("name", "scripted"),
        provider=spec.get("provider", "scripted"),
        chat_dialect=spec.get("chat_dialect"),
        deferred_tools=spec.get("deferred_tools", False),
        response_schema=bool(spec.get("response_schema", False)),
        response_schema_with_tools=bool(spec.get("response_schema_with_tools", False)),
        fails_once_closed=bool(spec.get("fails_once_closed", False)),
        stream_text_only=bool(spec.get("stream_text_only", False)),
        refuses_images=bool(spec.get("refuses_images", False)),
    )


def _thinker_model(
    spec: Mapping[str, Any],
    gates: Gates,
    labelled: Callable[[Any], Any] | None,
    shared: Mapping[str, ScriptedModel],
) -> ScriptedModel | None:
    """The scripted model an LLM thinker asks (README, "Scripted agents",
    ``thinker.llm``), whose requests ``expect.models`` holds under
    ``<agent>/thinker``; None for another thinker."""
    thinker = spec.get("thinker")
    if not isinstance(thinker, Mapping) or not isinstance(thinker.get("llm"), Mapping):
        return None
    key = f"{spec['id']}/thinker"
    return shared.get(key) or _scripted_model(thinker["llm"]["model"], gates, labelled)


def scripted_agent(
    spec: Mapping[str, Any],
    gates: Gates,
    kit: RoomKit,
    labelled: Callable[[Any], Any] | None = None,
    auditors: Auditors | None = None,
    ingested: Callable[[str, str, RoomEvent], None] | None = None,
    shared: Mapping[str, ScriptedModel] | None = None,
    compacted: Callable[[str, str, dict[str, Any]], None] | None = None,
    script_executors: dict[str, Any] | None = None,
    mcp: Connected = (),
    continuation_calls: dict[str, list[str]] | None = None,
    external_handlers: dict[str, ScriptedExternalHandler] | None = None,
    skills: SkillRegistry | None = None,
    sandbox_executors: dict[str, Any] | None = None,
    speak_turns: dict[str, list[Any]] | None = None,
    thinker_calls: dict[str, list[Any]] | None = None,
    host_handler: bool = True,
    classifiers: ClassifierRecords | None = None,
    footprints: dict[str, dict[str, list[Any]]] | None = None,
) -> tuple[AIChannel, dict[str, ScriptedModel]]:
    """The AI channel of a scripted agent, and its models by the name
    ``expect.models`` gives them: its own under its id, its memory's
    summarizer under ``<id>/summarizer``, its fallback under
    ``<id>/fallback``; a round or a tool with a ``gate``
    holds at it; the tools *kit* makes that it is given, after its own; its
    calls' arguments read by *labelled* as the model writes them. A model
    *shared* holds under its name is answered from, as another process's
    channel of the same id is (README, ``processes``). Its *mcp* servers,
    connected, are declared before its own tools and serve before them.
    Without *host_handler*, it is given no tool handler of the host's: a
    reasoning backend's agent (README, ``realtime.reasoning.agent``)."""
    if spec["model"] is None:
        return config_only_agent(spec), {}
    if spec.get("mcp_servers") and not mcp:
        raise ValueError("mcp_servers: only a setup channel's servers are connected")
    shared = shared or {}
    model = shared.get(spec["id"]) or _scripted_model(spec["model"], gates, labelled)
    models = {spec["id"]: model}
    tools = spec.get("tools", [])
    kwargs = continuation_options(spec, continuation_calls)
    kwargs.update(speaking_options(spec, gates, speak_turns, classifiers))
    thinker_model = _thinker_model(spec, gates, labelled, shared)
    if thinker_model is not None:
        models[f"{spec['id']}/thinker"] = thinker_model
    kwargs.update(thinking_options(spec, gates, thinker_calls, thinking_context, thinker_model))
    kwargs.update(_external_handler_options(spec, external_handlers, gates))
    if "tool_policy" in spec:
        kwargs["tool_policy"] = _tool_policy(spec["tool_policy"])
    if "max_tool_rounds" in spec:
        kwargs["max_tool_rounds"] = spec["max_tool_rounds"]
    if "max_empty_retries" in spec:
        kwargs["max_empty_retries"] = spec["max_empty_retries"]
    if "max_context_events" in spec:
        kwargs["max_context_events"] = spec["max_context_events"]
    if "tool_loop_timeout_ms" in spec:
        kwargs["tool_loop_timeout_seconds"] = _seconds(spec["tool_loop_timeout_ms"])
    if "tool_timeout_ms" in spec:
        kwargs["tool_timeout_seconds"] = _seconds(spec["tool_timeout_ms"])
    if "turn_budget_tokens" in spec:
        kwargs["turn_budget_tokens"] = spec["turn_budget_tokens"]
    for setting in (
        "system_prompt",
        "temperature",
        "max_tokens",
        "reasoning_effort",
        "response_schema",
        "thinking_budget",
        "enable_thinking",
        "enable_planning",
        "thinking_coalesce_ms",
        "thinking_coalesce_chars",
        "publish_thinking_text",
        "publish_tool_call_text",
        "text_coalesce_ms",
        "text_coalesce_chars",
        "publish_text_deltas",
        "tool_call_intents",
        "tool_call_intents_required",
        "tool_call_intents_only",
        "server_instructions",
    ):
        if setting in spec:
            kwargs[setting] = spec[setting]
    if "config_provider" in spec:
        kwargs["config_provider"] = _config_provider(spec["config_provider"], gates)
    if skills is not None:
        kwargs["skills"] = skills
    if "skills" in spec:
        kwargs["skills"] = scripted_skill_registry(
            spec["skills"], spec.get("skills_requires_match", "exact")
        )
    if "script_executor" in spec:
        if script_executors is None:
            raise AssertionError("script_executor: no observation sink")
        record = script_executors.setdefault(spec["id"], {"calls": [], "closes": 0})
        kwargs["script_executor"] = ScriptedScriptExecutor(spec["script_executor"], record)
    kwargs.update(sandbox_options(spec, sandbox_executors))
    if "capability_prompt" in spec:
        kwargs["capability_prompt"] = spec["capability_prompt"]
    if "skills_in_prompt" in spec:
        kwargs["skills_in_prompt"] = spec["skills_in_prompt"]
    if "turn_budget_usd" in spec:
        kwargs["turn_budget_usd"] = spec["turn_budget_usd"]
    if "retry_policy" in spec:
        kwargs["retry_policy"] = _retry_policy(spec["retry_policy"])
    if "fallback_model" in spec:
        key = f"{spec['id']}/fallback"
        fallback = shared.get(key) or _scripted_model(spec["fallback_model"], gates, labelled)
        models[key] = fallback
        kwargs["router"] = FallbackRouter(model, fallback)
    if "router" in spec:
        for name, model_spec in spec["router"].get("models", {}).items():
            key = f"{spec['id']}/{name}"
            models[key] = shared.get(key) or _scripted_model(model_spec, gates, labelled)
        kwargs["router"] = ScriptedAIRouter(spec["router"], models)
    if "max_author_images" in spec:
        kwargs["max_author_images"] = spec["max_author_images"]
    if "evict_threshold_tokens" in spec:
        kwargs["evict_threshold_tokens"] = spec["evict_threshold_tokens"]
    if "describe_empty_event" in spec:
        says = spec["describe_empty_event"]["says"]
        kwargs["describe_empty_event"] = lambda event: says
    kwargs.update(tool_schedule(spec))
    failing = spec.get("failing_callbacks", ())

    def check_callback(name: str) -> None:
        if name in failing:
            raise RuntimeError(f"scripted {name} failure")

    if "observations" in spec:
        from roomkit import ModelObservation, ObservationPolicy, ObservationRequest

        config = spec["observations"]
        samples = iter(config["samples"])

        async def observe(request: ObservationRequest) -> ModelObservation | None:
            check_callback("observe")
            item = next(samples, None)
            return ModelObservation(**item) if item else None

        kwargs["observations"] = ObservationPolicy(observe, frozenset(config["invalidate_after"]))
    if "tool_barriers" in spec:

        def barrier(args: dict[str, Any]) -> bool:
            check_callback("tool_barriers")
            return args.get("barrier") is True

        kwargs["tool_barriers"] = dict.fromkeys(spec["tool_barriers"], barrier)
    if "tool_repeat_policy" in spec:
        kwargs["tool_repeat_policy"] = ToolRepeatPolicy(spec["tool_repeat_policy"])
        if spec["tool_repeat_policy"] == "consecutive_rounds" and "is_wait" in failing:

            def is_wait(_name: str, _args: dict[str, Any], _elapsed: float) -> bool:
                check_callback("is_wait")
                return False

            kwargs["tool_repeat_policy"] = ConsecutiveRounds(is_wait)
    if "early_tools" in spec:
        kwargs["early_tools"] = spec["early_tools"]
    if "tool_timeouts_ms" in spec:
        kwargs["tool_timeouts"] = {
            name: _seconds(bound) for name, bound in spec["tool_timeouts_ms"].items()
        }
    for flag in ("serialize_room_turns", "steer_room_turns"):
        if flag in spec:
            kwargs[flag] = bool(spec[flag])
    if "memory" in spec:
        memory = spec["memory"]
        summarizer = None
        if "summarizer" in memory:
            summarizer = shared.get(f"{spec['id']}/summarizer") or ScriptedModel(
                memory["summarizer"]["rounds"], gates
            )
            models[f"{spec['id']}/summarizer"] = summarizer
        kwargs["memory"] = scripted_memory(
            memory,
            spec.get("max_context_events", 50),
            summarizer,
            _told(ingested, spec["id"]),
            _told_compacted(compacted, spec["id"]),
            gates,
            _told_footprint(footprints, spec["id"]),
        )
    if "human_input" in spec:
        kwargs["human_input_handler"] = human_input_handler(spec["human_input"])
    for setting in TOOL_SEARCH_SETTINGS:
        if setting in spec:
            kwargs[setting] = spec[setting]
    # An identity makes the scripted agent an Agent (README, "Scripted agents").
    build: Callable[..., AIChannel] = AIChannel
    if "agent" in spec:
        build = Agent
        kwargs.update(spec["agent"])
    _serve(kwargs, spec.get("serving"), model)
    handler = _tool_handler(tools, gates, kit)
    if handlers := tool_handlers(mcp):
        handler = compose_tool_handlers(*handlers, handler)
    given = host_tools(mcp)
    kit_tools = _kit_tools(spec.get("kit_tools", []), kit)
    # ``tool_handler: false``: its tools declared, served by nobody of its own.
    host_handler = host_handler and spec.get("tool_handler", True) is not False
    tool_handler = _audited(handler, spec, auditors) if host_handler else None
    channel = _built(
        lambda: build(
            spec["id"],
            tools=given + _defined_tools(tools) + kit_tools,
            tool_handler=tool_handler,
            **kwargs,
        )
    )
    return channel, models


def _defined_tools(tools: list[Mapping[str, Any]]) -> list[AITool]:
    """The definitions of the scripted tools the agent declares."""
    return [
        AITool(
            name=tool["name"],
            description=tool.get("description", ""),
            parameters=dict(tool.get("parameters", {})),
            tags=list(tool.get("tags", [])),
            changes_state=bool(tool.get("changes_state", False)),
        )
        for tool in tools
        if tool.get("declared", True)
    ]


def _built(construct: Callable[[], AIChannel]) -> AIChannel:
    """The channel *construct* builds. The implementation's refusal to build it,
    its tools' definitions included, is a ``register_channel`` call's
    ``invalid_argument`` (README, "Errors"); a value of another type than a
    model takes stays the runner's failure."""
    try:
        return construct()
    except ValidationError as error:
        if any(item["type"] != "value_error" for item in error.errors()):
            raise
        raise ConstructionRefusedError(str(error)) from error
    except ValueError as error:
        raise ConstructionRefusedError(str(error)) from error


def _serve(kwargs: dict[str, Any], serving: str | None, model: ScriptedModel) -> None:
    """What serves the agent's turns (README, ``serving``): its router when it
    has one, its model otherwise; ``both`` gives it both, ``neither`` none."""
    if serving == "neither":
        kwargs.pop("router", None)
        return
    if serving == "both" or "router" not in kwargs:
        kwargs["provider"] = model


_CONFIG_ONLY = {"id", "type", "category", "agent", "model", "system_prompt"}
"""The members a configuration-only Agent takes (README, Scripted agents)."""


def config_only_agent(spec: Mapping[str, Any]) -> Agent:
    """The implementation's configuration-only Agent an ``ai`` channel with an
    ``agent`` and ``"model": null`` is: an Agent given no AI provider, its
    identity and its system prompt what it holds (README, Scripted agents)."""
    if "agent" not in spec:
        raise ValueError("model: null needs an agent: a configuration-only Agent")
    if extra := sorted(set(spec) - _CONFIG_ONLY):
        raise ValueError(f"a configuration-only Agent takes no {', '.join(extra)}")
    agent = Agent(spec["id"], system_prompt=spec.get("system_prompt"), **spec["agent"])
    if not agent.is_config_only:
        raise AssertionError(f"Agent {spec['id']!r} with no provider is not configuration-only")
    return agent


def _told_footprint(
    footprints: dict[str, dict[str, list[Any]]] | None, channel_id: str
) -> Callable[[str, dict[str, Any] | None], None] | None:
    """Where a scripted memory of *channel_id* tells its footprint at each read."""
    if footprints is None:
        return None

    def told(room_id: str, footprint: dict[str, Any] | None) -> None:
        footprints.setdefault(room_id, {}).setdefault(channel_id, []).append(footprint)

    return told


def _told(
    ingested: Callable[[str, str, RoomEvent], None] | None, channel_id: str
) -> Callable[[str, RoomEvent], None] | None:
    """What a scripted memory of *channel_id* tells each event it is handed."""
    if ingested is None:
        return None
    return lambda room_id, event: ingested(room_id, channel_id, event)


def _told_compacted(
    compacted: Callable[[str, str, dict[str, Any]], None] | None, channel_id: str
) -> Compacted | None:
    """What a scripted memory of *channel_id* tells each compaction it is
    asked: the history as ``models`` reads a request's messages."""
    if compacted is None:
        return None

    def told(room_id: str, history: list[AIMessage], usage: dict[str, int]) -> None:
        compacted(room_id, channel_id, {"history": message_records(history), "usage": usage})

    return told


def _tool_policy(spec: Mapping[str, Any]) -> ToolPolicy:
    """Construct the public policy, including its validated role overrides."""
    return ToolPolicy.model_validate(spec)


def _audited(handler: Any, spec: Mapping[str, Any], auditors: Auditors | None) -> Any:
    """*handler* wrapped to record to the auditor the agent's `audit` names."""
    return handler if auditors is None else auditors.audited(handler, spec)


def _config_provider(by_room: Mapping[str, Any], gates: Gates) -> ConfigProvider:
    """A scripted agent's per-turn configuration: the one the scenario gives
    the binding's room, none for a room it does not name (README, "Scripted
    agents")."""

    turns: dict[str, int] = {}

    async def provider(
        binding: ChannelBinding, context: RoomContext
    ) -> AIChannelTurnConfig | None:
        if context.room.id != binding.room_id:
            raise AssertionError(f"called for {binding.room_id} in {context.room.id}")
        spec = by_room.get(binding.room_id)
        if isinstance(spec, list):
            turn = turns.get(binding.room_id, 0)
            turns[binding.room_id] = turn + 1
            spec = spec[min(turn, len(spec) - 1)]
        if spec is None:
            return None
        settings = {
            key: value
            for key, value in spec.items()
            if key
            not in ("tools", "tool_handler", "skills", "skills_requires_match", "tool_timeouts_ms")
        }
        config = AIChannelTurnConfig(**settings)
        if (bounds := spec.get("tool_timeouts_ms")) is not None:
            config.tool_timeouts = {name: _seconds(bound) for name, bound in bounds.items()}
        if "skills" in spec:
            config.skills = scripted_skill_registry(
                spec["skills"], spec.get("skills_requires_match", "exact")
            )
        if (tools := spec.get("tools")) is not None:
            config.tools = [
                AITool(
                    name=tool["name"],
                    description=tool.get("description", ""),
                    parameters=dict(tool.get("parameters", {})),
                )
                for tool in tools
            ]
        if "tool_handler" in spec:
            config.tool_handler = _tool_handler(spec["tool_handler"], gates)
        return config

    return provider


def _retry_policy(spec: Mapping[str, Any]) -> RetryPolicy:
    """A scripted agent's retry policy, its delays given in milliseconds
    (README, "Scripted agents")."""
    defaults = RetryPolicy()
    return RetryPolicy(
        max_retries=spec.get("max_retries", defaults.max_retries),
        base_delay_seconds=spec.get("base_delay_ms", defaults.base_delay_seconds * 1000) / 1000,
        max_delay_seconds=spec.get("max_delay_ms", defaults.max_delay_seconds * 1000) / 1000,
        exponential_base=spec.get("exponential_base", defaults.exponential_base),
    )


def _seconds(milliseconds: int | None) -> float | None:
    """A bound in milliseconds as the channel takes it, in seconds."""
    return None if milliseconds is None else milliseconds / 1000


def _kit_tools(names: list[str], kit: RoomKit) -> list[Any]:
    """The tools the kit makes that a scripted agent is given as its own
    (README, "Scripted agents")."""
    made = {"task_status": TaskStatusTool, "cancel_task": CancelTaskTool}
    return [made[name](kit) for name in names]


def human_input_handler(spec: Mapping[str, Any]) -> HumanInputToolHandler:
    """A scripted agent's human-input tools (README, "Scripted agents"), or
    a realtime channel's, written as an agent's."""
    return HumanInputToolHandler(
        set(spec["tool_names"]),
        timeout=spec.get("timeout_ms", 300_000) / 1000,
        tool_definitions=[
            AITool(
                name=tool["name"],
                description=tool.get("description", ""),
                parameters=dict(tool.get("parameters", {})),
            )
            for tool in spec.get("tools", [])
        ],
    )


def tool_call_record(payload: ToolCallEvent) -> dict[str, Any]:
    """A tool hook's payload as a scenario reads it (README, "Expectations")."""
    return {
        "name": payload.name,
        "tool_call_id": payload.tool_call_id,
        "arguments": payload.arguments,
        "result": result_content(payload.result),
        "is_error": payload.is_error,
        "refused": payload.refused,
        "refused_but_ran": payload.refused_but_ran,
        "cancelled": payload.cancelled,
        "error_detail": payload.error_detail,
        "structured_content": payload.structured_content,
    }


def patched_tool_call(payload: ToolCallEvent, patch: Mapping[str, Any]) -> ToolCallEvent:
    """A modify's ``event`` read as a patch on a tool hook's payload."""
    return dataclasses.replace(payload, **dict(patch))


def _external_handler_options(
    spec: Mapping[str, Any], handlers: dict[str, ScriptedExternalHandler] | None, gates: Gates
) -> dict[str, Any]:
    if "external_tool_handler" not in spec:
        return {}
    if handlers is None:
        raise ValueError("external_tool_handler: an observation sink is required")
    handler = ScriptedExternalHandler(spec["external_tool_handler"], gates.hold)
    handlers[spec["id"]] = handler
    return {"external_tool_handler": handler}


def thinking_context(context: AIContext) -> dict[str, Any]:
    """The real context handed to a scripted thinker, using model observations."""
    return {
        "messages": messages(context),
        "system_prompt": context.system_prompt,
        "tools": [tool.name for tool in context.tools or []],
        **provider_room_context(context),
    }


def tool_schedule(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Shared per-channel scheduling settings for AI and realtime fixtures."""
    kwargs: dict[str, Any] = {}
    if "tool_invalidation" in spec:
        kwargs["tool_invalidation"] = spec["tool_invalidation"]
    if "tool_concurrency" in spec:
        groups: dict[str, ExclusiveToolGroup] = {}
        kwargs["tool_concurrency"] = {
            name: groups.setdefault(mode["exclusive"], ExclusiveToolGroup())
            if isinstance(mode, dict)
            else mode
            for name, mode in spec["tool_concurrency"].items()
        }
    return kwargs
