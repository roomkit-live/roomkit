"""The kit's calls a scenario names, made on the Python core.

Each call takes the RFC's name and arguments (roomkit-specs
``conformance/README.md``, "Calls"); its result is written in the RFC's
serialized form, and an error it raises is named by its RFC meaning
("Errors"), with the table of roomkit-rs ``docs/rfc-gaps.md`` G-085.
"""

from __future__ import annotations

import base64
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Any

from pydantic import TypeAdapter, ValidationError

from roomkit import ACPChannel, Agent, AIChannel, HostChannel, RoomKit, WebSocketChannel
from roomkit.channels.base import Channel
from roomkit.core.exceptions import (
    AddressLinkedError,
    ChangeRefusedError,
    ChannelNotFoundError,
    ChannelNotRegisteredError,
    ConferenceAlreadyAttachedError,
    ConferenceCapabilityError,
    ConferenceCloseError,
    EventIndexTakenError,
    EventNotFoundError,
    IdempotencyKeyTakenError,
    IdentityNotFoundError,
    KitClosedError,
    ParticipantExistsError,
    ParticipantNotFoundError,
    ProcessTimeoutError,
    ReentrantCallError,
    ReentryLoopCapError,
    RoomAlreadyExistsError,
    RoomClosedError,
    RoomNotAttachedError,
    RoomNotFoundError,
    ShutdownCancelledError,
    TaskNotFoundError,
    TransitionRefusedError,
    TurnLinkError,
    VerificationRefusedError,
    VoiceSessionEndedError,
)
from roomkit.models.delivery import DeliveryOutcome, DeliveryStatus, InboundMessage, InboundResult
from roomkit.models.enums import (
    Access,
    AgentResponsePolicy,
    ChannelCategory,
    ChannelType,
    EventDirection,
    EventType,
    HookExecution,
    HookTrigger,
)
from roomkit.models.event import EventContent, EventSource, RoomEvent
from roomkit.models.room import Room, RoomTimers
from roomkit.models.steering import SteeringDirective
from roomkit.models.trace import ProtocolTrace
from roomkit.providers.sms import WebhookMeta
from roomkit.tasks import DelegatedTask
from roomkit.voice import VoiceSession, parse_voice_session
from tests.conformance._acp import scripted_acp_channel
from tests.conformance._agent import ConstructionRefusedError, ScriptedAIRouter, scripted_agent
from tests.conformance._conference_faults import ScriptedBackendError
from tests.conformance._delivery_strategy import call_strategy
from tests.conformance._extra_tools import read as read_extra_tools
from tests.conformance._extra_tools import replace as replace_extra_tool
from tests.conformance._platform import channel_declaration
from tests.conformance._realtime_io import ScriptedProviderError
from tests.conformance._realtime_session import ScriptedRealtimeSession
from tests.conformance._realtime_tools import channel_options
from tests.conformance._recording_room import room_bindings
from tests.conformance._room_queries import call as room_query
from tests.conformance._script import (
    ScriptedChannel,
    ScriptedFailureError,
    addressed_transport,
    complete_event,
    complete_participant,
    hook_handler,
)
from tests.conformance._store_faults import StoreFaultError
from tests.conformance._strategies import room_orchestration
from tests.conformance._task_runner import RunnerRefusedError
from tests.conformance._voice_synthesis import UnsupportedError

if TYPE_CHECKING:
    from roomkit.skills import SkillRegistry
    from tests.conformance._harness import Harness

_CONTENT = TypeAdapter(EventContent)
_DIRECTIVE: TypeAdapter[SteeringDirective] = TypeAdapter(SteeringDirective)


class HandleWaitsForItselfError(Exception):
    """A handle's cancel from where its cleanup would wait for its caller."""


class CleanupIncompleteError(Exception):
    """A handle's cancel or wait that finds its cleanup not known to be done."""


class ChannelCloseFailedError(Exception):
    """The kit's close raised the ``ExceptionGroup`` of the channels that
    failed to close (RFC §12.10.4)."""


# The Python class of each error the suite names (README, "Errors").
_ERRORS: tuple[tuple[type[Exception], str], ...] = (
    (KitClosedError, "kit_closed"),
    (RoomNotFoundError, "room_not_found"),
    (RoomClosedError, "room_closed"),
    (ChannelNotRegisteredError, "channel_not_registered"),
    (ChannelNotFoundError, "channel_not_bound"),
    (ChangeRefusedError, "change_refused"),
    (TransitionRefusedError, "transition_refused"),
    (ProcessTimeoutError, "process_timeout"),
    (ParticipantNotFoundError, "participant_not_found"),
    (IdentityNotFoundError, "identity_not_found"),
    (AddressLinkedError, "address_linked"),
    (ParticipantExistsError, "participant_exists"),
    (RoomAlreadyExistsError, "room_exists"),
    (EventIndexTakenError, "event_index_taken"),
    (ReentrantCallError, "reentrant"),
    (ReentryLoopCapError, "reentry_loop_cap"),
    (EventNotFoundError, "event_not_found"),
    (IdempotencyKeyTakenError, "idempotency_key_taken"),
    (TaskNotFoundError, "task_not_found"),
    (VerificationRefusedError, "verification_refused"),
    (TurnLinkError, "turn_link"),
    (ValueError, "invalid_argument"),
    # The implementation refused to build a register_channel call's channel.
    (ConstructionRefusedError, "invalid_argument"),
    (ConferenceCapabilityError, "capability_missing"),
    (HandleWaitsForItselfError, "waits_for_itself"),
    (CleanupIncompleteError, "cleanup_incomplete"),
    (StoreFaultError, "store_failed"),
    (RunnerRefusedError, "runner_failed"),
    (ChannelCloseFailedError, "channel_close_failed"),
    (ShutdownCancelledError, "shutdown_cancelled"),
    (ConferenceAlreadyAttachedError, "conference_already_attached"),
    (RoomNotAttachedError, "room_not_attached"),
    (ScriptedBackendError, "backend_failed"),
    (ConferenceCloseError, "conference_close_failed"),
    # A state set on a session that ended, which only its renegotiation
    # leaves (RFC §12.2).
    (VoiceSessionEndedError, "session_ended"),
)


class UnmappedError(Exception):
    """A call raised something the suite has no name for: a defect to look at."""


class UnreadableError(Exception):
    """The runner could not build a call's arguments from the scenario."""


class RefusedArgumentError(Exception):
    """A roomkit model's own validator refused a call's argument."""


def read[T](build: Callable[[], T]) -> T:
    """Builds a call's argument from the scenario. A roomkit validator's
    refusal (a pydantic ``value_error``) is the call's ``invalid_argument``;
    anything else that fails is the runner's, never mapped to an RFC name."""
    try:
        return build()
    except ValidationError as error:
        if all(item["type"] == "value_error" for item in error.errors()):
            raise RefusedArgumentError(str(error)) from error
        raise UnreadableError(str(error)) from error
    except (ValueError, KeyError, TypeError) as error:
        raise UnreadableError(f"{type(error).__name__}: {error}") from error


class ChannelNotBoundError(Exception):
    """A detach the room does not bind, which the Python API answers ``False``."""


def error_of(error: Exception) -> dict[str, Any]:
    """The suite's name of *error*, with its reason when it has one."""
    if isinstance(error, ConnectionError) or getattr(error, "kind", "").endswith(
        ":ConnectionError"
    ):
        return {"name": "acp_connection_closed"}
    if getattr(error, "kind", "").endswith(":RequestError"):
        return {"name": "acp_request_refused"}
    if (
        isinstance(error, RuntimeError)
        and str(error).startswith("ACP session for room ")
        and "it is not prompted. Set another value with set_config_option" in str(error)
    ):
        return {"name": "acp_setup_refused"}
    if isinstance(error, RuntimeError) and (
        "setup_handoff() already called" in str(error)
        or "setup_delegation() already called" in str(error)
    ):
        return {"name": "already_set_up"}
    if isinstance(error, RuntimeError) and " needs a turn: " in str(error):
        # A verb of the turn's host refused once the turn is over (RFC
        # §10.6.5), its error naming the verb first.
        return {"name": "needs_turn", "reason": str(error).split(" needs a turn: ", 1)[0]}
    if isinstance(error, RuntimeError) and "has reached max bridge participants" in str(error):
        # A voice or video join the bridge has no room for (RFC §12.7.2,
        # §12.8.9).
        return {"name": "bridge_full"}
    if isinstance(error, RuntimeError) and str(error) == "Released before an answer arrived":
        # A human-input request given up before an answer, as its waiter
        # reads it: withdrawn with its turn, or released (RFC §10.6.5).
        return {"name": "input_released"}
    if isinstance(error, RuntimeError) and "(supports_language_override is false)" in str(error):
        # A session's STT language chosen for a provider that cannot honour
        # it, refused so that no language reaches it (RFC §12.2).
        return {"name": "language_override_unsupported"}
    if isinstance(error, UnsupportedError):
        # A method the voice transport, the TTS provider or a combined
        # transport's video facet does not support: out-of-band DTMF, a
        # dialogue, a session (RFC §12.3.6, §12.2, §12.8.3).
        return {"name": "not_supported"}
    if isinstance(error, RuntimeError) and str(error).startswith(
        "Cannot send DTMF on ended session "
    ):
        return {"name": "session_ended"}
    if isinstance(error, TypeError) and "not a strategy stored with the room" in str(error):
        return {"name": "kind_not_stored"}
    if isinstance(error, ChannelNotBoundError):
        return {"name": "channel_not_bound"}
    if isinstance(error, ValueError) and str(error).startswith("No connection "):
        # A WebSocket registry call refused for the organization it acts for:
        # another organization's connection, one for none, or none (§17.2).
        return {"name": "connection_not_found"}
    if isinstance(error, RefusedArgumentError):
        return {"name": "invalid_argument"}
    if isinstance(error, ScriptedFailureError):
        return {"name": "channel_failed"}
    if isinstance(error, ScriptedProviderError):
        # A scripted provider's own failure: a realtime provider's connect
        # (§12.4), a room recorder's start (§12.11), a video recorder's start
        # (§12.8.10).
        return {"name": "provider_failed"}
    for cls, name in _ERRORS:
        if isinstance(error, cls):
            reason = getattr(error, "reason", None)
            return {"name": name, "reason": reason} if reason else {"name": name}
    raise UnmappedError(f"{type(error).__name__}: {error}") from error


def dump(value: Any) -> Any:
    """A result in the RFC's serialized form."""
    if isinstance(value, InboundResult):
        return {
            "event": dump(value.event),
            "blocked": value.blocked,
            "duplicate": value.duplicate,
            "reason": value.reason,
            "error": None if value.error is None else str(value.error),
            "response_metadata": dump(dict(value.response_metadata)),
            "response_events": [dump(event) for event in value.response_events],
            "unavailable_targets": list(value.unavailable_targets or ()),
            "delivery_results": {k: dump(v) for k, v in (value.delivery_results or {}).items()},
            "cancellation_reason": value.cancellation_reason,
            "delivery_outcome": dump(value.delivery_outcome),
        }
    if isinstance(value, DelegatedTask):
        return {
            "id": value.id,
            "child_room_id": value.child_room_id,
            "parent_room_id": value.parent_room_id,
            "agent_id": value.agent_id,
            "task": value.task,
            "brief": value.brief,
            "description": value.description,
            "hand_back": value.hand_back,
            "status": str(value.status),
            "result": dump(value.result),
        }
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [dump(item) for item in value]
    if isinstance(value, dict):
        return {key: dump(item) for key, item in value.items()}
    return value


Call = Callable[[RoomKit, "Harness", Mapping[str, Any]], Awaitable[Any]]


def _org(spec: Mapping[str, Any]) -> dict[str, Any]:
    return {"organization_id": spec["organization_id"]} if "organization_id" in spec else {}


async def _parse_voice_session(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    session = read(lambda: VoiceSession(**spec["session"]))
    return parse_voice_session(session, spec["channel_id"], metadata=spec.get("metadata"))


async def _emit_protocol_trace(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    fields = dict(spec["trace"])
    if isinstance(raw := fields.get("raw"), dict):
        fields["raw"] = read(lambda: base64.b64decode(raw["base64"], validate=True))
    trace = read(lambda: ProtocolTrace(**fields))
    channel = kit.get_channel(trace.channel_id)
    if channel is None:
        raise UnreadableError(f"no registered channel for trace: {trace.channel_id}")
    channel.emit_trace(trace)


async def _process_inbound(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    fields = dict(spec["message"])
    if isinstance(session := fields.get("session"), dict):
        fields["session"] = read(lambda: VoiceSession(**session))
    message = read(lambda: InboundMessage.model_validate(fields))
    if not spec.get("defer_delivery"):
        return await kit.process_inbound(message, room_id=spec.get("room_id"), **_org(spec))
    result = await kit.process_inbound(
        message, room_id=spec.get("room_id"), defer_delivery=True, **_org(spec)
    )
    # Its completion handle (RFC §10.1 step 18), which `delivery.*` calls
    # name by the call's label.
    if "as" in spec and result.delivery is not None:
        harness.handles[spec["as"]] = result.delivery
    return result


async def _delivery_cancel(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    handle = harness.handles[spec["of"]]
    options: dict[str, Any] = {"reason": spec["reason"]} if "reason" in spec else {}
    if "timeout_ms" in spec:
        options["timeout"] = spec["timeout_ms"] / 1000
    try:
        return await handle.cancel(**options)
    except RuntimeError as error:
        raise HandleWaitsForItselfError(str(error)) from error
    except TimeoutError as error:
        raise CleanupIncompleteError(str(error)) from error


async def _delivery_wait(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    try:
        return await harness.handles[spec["of"]].wait()
    except TimeoutError as error:
        raise CleanupIncompleteError(str(error)) from error


_SEND_ARGS = (
    "participant_id",
    "visibility",
    "response_visibility",
    "addressed_to",
    "parent_event_id",
    "idempotency_key",
    "metadata",
    "chain_depth",
    "standalone",
)


async def _send_event(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    kwargs = {key: spec[key] for key in _SEND_ARGS if key in spec}
    if "event_type" in spec:
        kwargs["event_type"] = read(lambda: EventType(spec["event_type"]))
    content = read(lambda: _CONTENT.validate_python(spec["content"]))
    return await kit.send_event(
        spec["room_id"],
        spec["channel_id"],
        content,
        **kwargs,
        **_org(spec),
    )


_POST_ARGS = (
    "participant_id",
    "addressed_to",
    "metadata",
    "channel_id",
    "idempotency_key",
    "chain_depth",
)


async def _post(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    kwargs = {key: spec[key] for key in _POST_ARGS if key in spec}
    content = read(lambda: _CONTENT.validate_python(spec["content"]))
    return await kit.post(spec["room_id"], content, **kwargs, **_org(spec))


async def _commit_event(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    source = {"channel_id": "system", "channel_type": "system", "direction": "inbound"}
    record = read(lambda: complete_event(spec["event"], spec["room_id"], source))
    return await kit.commit_event(spec["room_id"], record, **_org(spec))


async def _update_event(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    kwargs: dict[str, Any] = {}
    if "content" in spec:
        kwargs["content"] = read(lambda: _CONTENT.validate_python(spec["content"]))
    if "source" in spec:
        kwargs["source"] = read(lambda: EventSource.model_validate(spec["source"]))
    if "metadata" in spec:
        kwargs["metadata"] = spec["metadata"]
    return await kit.update_event(spec["room_id"], spec["event_id"], **kwargs, **_org(spec))


async def _delete_event(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    kwargs = {"cascade_replies": spec["cascade_replies"]} if "cascade_replies" in spec else {}
    return await kit.delete_event(spec["room_id"], spec["event_id"], **kwargs, **_org(spec))


async def _create_room(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    extra = room_orchestration(spec, harness)
    if "recorders" in spec:
        # The recorders bound at its creation (README, "Video sessions and
        # room recording").
        extra["recorders"] = room_bindings(spec, harness)
    return await create_room(kit, spec["room"], extra)


async def create_room(
    kit: RoomKit, room: Mapping[str, Any], extra: Mapping[str, Any] | None = None
) -> Room:
    kwargs: dict[str, Any] = {"room_id": room["id"], **(extra or {})}
    if "metadata" in room:
        kwargs["metadata"] = room["metadata"]
    if room.get("organization_id") is not None:
        kwargs["organization_id"] = room["organization_id"]
    if "timers" in room:
        kwargs["timers"] = read(lambda: RoomTimers.model_validate(room["timers"]))
    return await kit.create_room(**kwargs)


async def add_participant(kit: RoomKit, room_id: str, participant: Mapping[str, Any]) -> None:
    """Seeds a participant record (§5.5) of the setup, as the store keeps it."""
    record = read(lambda: complete_participant(participant, room_id))
    await kit.store.add_participant(record)


async def _attach_channel(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    return await attach_channel(kit, spec["room_id"], spec, **_org(spec))


async def attach_channel(
    kit: RoomKit, room_id: str, binding: Mapping[str, Any], **org: Any
) -> Any:
    kwargs: dict[str, Any] = dict(org)
    if "category" in binding:
        kwargs["category"] = read(lambda: ChannelCategory(binding["category"]))
    if "access" in binding:
        kwargs["access"] = read(lambda: Access(binding["access"]))
    for key in ("visibility", "muted", "output_muted", "metadata", "participant_id"):
        if key in binding:
            kwargs[key] = binding[key]
    return await kit.attach_channel(room_id, binding["channel_id"], **kwargs)


async def _detach_channel(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    if not await kit.detach_channel(spec["room_id"], spec["channel_id"], **_org(spec)):
        raise ChannelNotBoundError()
    return None


async def _mute(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    return await kit.mute(spec["room_id"], spec["channel_id"], **_org(spec))


async def _unmute(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    return await kit.unmute(spec["room_id"], spec["channel_id"], **_org(spec))


async def _set_access(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    access = read(lambda: Access(spec["access"]))
    return await kit.set_access(spec["room_id"], spec["channel_id"], access, **_org(spec))


async def _set_visibility(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    return await kit.set_visibility(
        spec["room_id"], spec["channel_id"], spec["visibility"], **_org(spec)
    )


async def _update_binding_metadata(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    return await kit.update_binding_metadata(
        spec["room_id"], spec["channel_id"], spec["metadata"], **_org(spec)
    )


async def _close_room(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    return await kit.close_room(spec["room_id"], **_org(spec))


async def _pause_room(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    return await kit.pause_room(spec["room_id"], **_org(spec))


async def _resume_room(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    return await kit.resume_room(spec["room_id"], **_org(spec))


async def _reopen_room(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    return await kit.reopen_room(spec["room_id"], **_org(spec))


async def _regenerate_response(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    trigger = {"trigger_id": spec["trigger_id"]} if "trigger_id" in spec else {}
    return await kit.regenerate_response(spec["room_id"], **trigger, **_org(spec))


async def _regenerate_target(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    return await kit.regenerate_target(spec["room_id"], **_org(spec))


async def _send_greeting(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    names = {key: spec[key] for key in ("channel_id", "agent_id", "greeting") if key in spec}
    return await kit.send_greeting(spec["room_id"], **names, **_org(spec))


async def _build_identity_block(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    """The agent's ``build_identity_block(language)`` (RFC §19.1)."""
    agent = kit.get_channel(spec["channel_id"])
    if not isinstance(agent, Agent):
        raise UnreadableError(f"agent.build_identity_block: {spec['channel_id']!r} is no Agent")
    return agent.build_identity_block(spec.get("language"))


async def _archive_room(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    return await kit.archive_room(spec["room_id"], **_org(spec))


async def _check_timers(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    return await kit.check_room_timers(spec["room_id"], **_org(spec))


async def _set_room_timers(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    timers = read(lambda: RoomTimers.model_validate(spec["timers"]))
    return await kit.set_room_timers(spec["room_id"], timers, **_org(spec))


async def _set_agent_response_policy(
    kit: RoomKit, harness: Harness, spec: Mapping[str, Any]
) -> Any:
    policy = read(lambda: AgentResponsePolicy(spec["policy"]))
    return await kit.set_agent_response_policy(spec["room_id"], policy, **_org(spec))


async def _direct_prompt(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> bool:
    """Call the live AI channel with the kit's wiring and this room's current binding."""
    channel = kit.get_channel(spec["channel_id"])
    assert isinstance(channel, AIChannel)
    kit.turn_executor.wire(channel)
    room_id = spec["room_id"]
    context = await kit.turn_executor.wiring.env.context(room_id)
    binding = context.get_binding(channel.channel_id)
    assert binding is not None
    output = await channel.on_event(complete_event(spec["event"], room_id, {}), binding, context)
    if output.response_stream is not None:
        async for _ in output.response_stream:
            pass
    return output.responded


async def _channel_provider(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    """What the registered channel says serves it (README, ``channel.provider``):
    an AI channel's provider by its name, none for another channel."""
    channel = kit.get_channel(spec["channel_id"])
    if channel is None:
        raise UnreadableError(f"no registered channel {spec['channel_id']!r}")
    provider = channel.provider if isinstance(channel, AIChannel) else None
    return {
        "provider": None if provider is None else provider.name,
        "provider_name": channel.provider_name,
    }


async def _channel_read(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    """What the registered channel declares (README, ``channel.read``)."""
    channel = kit.get_channel(spec["channel_id"])
    if channel is None:
        raise UnreadableError(f"no registered channel {spec['channel_id']!r}")
    return channel_declaration(channel)


async def _register_channel(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    register_channel(kit, harness, spec["channel"])


def register_channel(
    kit: RoomKit,
    harness: Harness,
    channel: Mapping[str, Any],
    *,
    process: bool = False,
    skills: SkillRegistry | None = None,
) -> None:
    """Registers *channel* on *kit*, by its declaration alone when the setup
    runs it on executors of their own (README, ``executors``)."""
    built = scripted_channel(kit, harness, channel, process=process, skills=skills)
    if not channel.get("declared"):
        kit.register_channel(built)
        return
    declaration = built.declaration()
    if "takes_owner_tools" in channel:
        update = {"takes_owner_tools": bool(channel["takes_owner_tools"])}
        declaration = declaration.model_copy(update=update)
    kit.register_channel(declaration)


def scripted_channel(
    kit: RoomKit,
    harness: Harness,
    channel: Mapping[str, Any],
    *,
    process: bool = False,
    skills: SkillRegistry | None = None,
) -> Channel:
    """The channel the scenario describes; in a *process* of the setup or on
    an executor, a scripted agent answers from the model the run's kit's agent
    of its id has."""
    if channel["type"] == ChannelType.HOST:
        return HostChannel(channel["id"])
    if "platform" in channel:
        # The implementation's own channel of its type (README, `platform`).
        return harness.platform.build(channel)
    if "websocket" in channel:
        # The implementation's WebSocket channel (README, `websocket`).
        return WebSocketChannel(channel["id"])
    if "acp" in channel:
        if process and "process" in channel["acp"]:
            # One fixture agent per channel the run's kit holds (README,
            # `acp.process`).
            raise UnreadableError("acp.process: no executor or process builds a fixture agent")
        acp_channel, acp_agent, transport, mcp, handler, context = read(
            lambda: scripted_acp_channel(channel, harness.gates, harness.fixtures)
        )
        harness.acp_agents[channel["id"]] = acp_agent
        if "process" not in channel["acp"]:
            harness.acp_transports[channel["id"]] = transport
        harness.acp_mcp[channel["id"]] = mcp
        if handler is not None:
            harness.acp_handlers[channel["id"]] = handler
        if context is not None:
            harness.acp_context[channel["id"]] = context
        return acp_channel
    if "realtime" in channel:
        options = read(lambda: channel_options(channel["id"], channel["realtime"], harness))
        if skills is not None:
            # The registry a registry session installs (README, "Served skill
            # registries").
            options["skills"] = skills
        # Built outside `read`: a backend the implementation refuses refuses
        # the channel, the call's invalid_argument (README, `realtime.reasoning`).
        session = ScriptedRealtimeSession(
            channel["id"],
            channel["realtime"],
            harness.gates,
            kit,
            harness,
            options,
            audio_video=channel["type"] == ChannelType.REALTIME_AUDIO_VIDEO,
        )
        # Each kit holds its own fixture of the channel (README, "Scripted
        # realtime sessions": a process's).
        harness.realtime_fixtures(kit)[channel["id"]] = session
        return session.channel
    if "model" in channel:
        agent, models = read(
            lambda: scripted_agent(
                channel,
                harness.gates,
                kit,
                harness.labelled,
                harness.auditors,
                lambda room_id, channel_id, event: harness.record(
                    "ingested", room_id, channel_id, event
                ),
                harness.models if process else None,
                harness.record_compacted,
                harness.observed.script_executors,
                harness.mcp.by_channel.get(channel["id"], ()),
                continuation_calls=harness.observed.continuations,
                speak_turns=harness.observed.speak_turns,
                thinker_calls=harness.observed.thinker_calls,
                classifiers=harness.observed.classifiers,
                external_handlers=harness.external_handlers,
                skills=skills,
                sandbox_executors=harness.observed.sandbox_executors,
                footprints=harness.observed.footprints,
            )
        )
        harness.models.update(models)
        if isinstance(agent.router, ScriptedAIRouter):
            harness.ai_routers[channel["id"]] = agent.router
        return agent
    # Built outside `read`: a channel type the grammar refuses refuses the
    # channel, the call's invalid_argument (README, "Errors").
    channel_type = ChannelType(channel["type"])
    # Built outside `read`: a country code the implementation refuses
    # refuses the channel, the call's invalid_argument (README, `addressing`).
    transport = addressed_transport(channel, channel_type)
    return read(lambda: ScriptedChannel(channel, harness, transport))


async def _unregister_channel(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    kit.unregister_channel(spec["channel_id"])


async def _register_hook(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    register_hook(kit, harness, spec["hook"])


def register_hook(kit: RoomKit, harness: Harness, hook: Mapping[str, Any]) -> None:
    kwargs: dict[str, Any] = {
        "execution": read(lambda: HookExecution(hook.get("execution", "sync"))),
        "priority": hook.get("priority", 0),
        "name": hook.get("name", ""),
        "fail_closed": hook.get("fail_closed", False),
        "needs_lock": hook.get("needs_lock", True),
    }
    if "timeout_ms" in hook:
        kwargs["timeout"] = hook["timeout_ms"] / 1000
    if "channel_types" in hook:
        kwargs["channel_types"] = read(lambda: {ChannelType(t) for t in hook["channel_types"]})
    if "channel_ids" in hook:
        kwargs["channel_ids"] = set(hook["channel_ids"])
    if "directions" in hook:
        kwargs["directions"] = read(lambda: {EventDirection(d) for d in hook["directions"]})
    trigger = read(lambda: HookTrigger(hook["trigger"]))
    kit.hook(trigger, **kwargs)(hook_handler(hook, harness))


async def _add_room_hook(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    hook = spec["hook"]
    execution = read(lambda: HookExecution(hook.get("execution", "sync")))
    trigger = read(lambda: HookTrigger(hook["trigger"]))
    await kit.add_room_hook(
        spec["room_id"],
        trigger,
        execution,
        hook_handler(hook, harness),
        priority=hook.get("priority", 0),
        name=hook.get("name", ""),
        fail_closed=hook.get("fail_closed", False),
        needs_lock=hook.get("needs_lock", True),
        **_org(spec),
    )


async def _remove_room_hook(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    return await kit.remove_room_hook(spec["room_id"], spec["name"], **_org(spec))


async def _mute_output(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    return await kit.mute_output(spec["room_id"], spec["channel_id"], **_org(spec))


async def _unmute_output(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    return await kit.unmute_output(spec["room_id"], spec["channel_id"], **_org(spec))


async def _process_delivery_status(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    status = read(lambda: DeliveryStatus.model_validate(spec["status"]))
    return await kit.process_delivery_status(status, **_org(spec))


async def _process_webhook(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    meta = read(lambda: WebhookMeta(**spec["meta"]))
    return await kit.process_webhook(meta, spec["channel_id"], **_org(spec))


_DELIVER_ARGS = (
    "channel_id",
    "metadata",
    "addressed_to",
    "idempotency_key",
    "session_id",
    "chain_depth",
    "instruction",
    "report",
    "silent",
)


async def _deliver(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    kwargs = {key: spec[key] for key in _DELIVER_ARGS if key in spec}
    if kwargs.get("session_id") is not None:
        # A name a realtime.start gave stands for its session's id (README).
        kwargs["session_id"] = harness.realtime_session_id(kwargs["session_id"])
    strategy = call_strategy(spec)
    return await kit.deliver(
        spec["room_id"], spec["content"], strategy=strategy, **kwargs, **_org(spec)
    )


async def _cancel_delivery(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    reason = {"reason": spec["reason"]} if "reason" in spec else {}
    return await kit.cancel_delivery(spec["key"], **reason, **_org(spec))


async def _acp_close(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    channel = kit.get_channel(spec["channel_id"])
    if not isinstance(channel, ACPChannel):
        raise UnreadableError("acp.close requires an ACP channel")
    await channel.close()


async def _acp_cancel(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> bool:
    channel = kit.get_channel(spec["channel_id"])
    if not isinstance(channel, ACPChannel):
        raise UnreadableError("acp.cancel requires an ACP channel")
    return await channel.cancel(spec["room_id"])


async def _steer(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    directive = _DIRECTIVE.validate_python(spec["directive"])
    return await kit.steer(spec["room_id"], spec["channel_id"], directive, **_org(spec))


async def _close(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    """Closes the kit the call names: a process that stops (README, ``close``)."""
    harness.closed(kit)
    try:
        await kit.close()
    except ExceptionGroup as failures:
        raise ChannelCloseFailedError(str(failures)) from failures


async def _enter(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    """Enters the kit's context, as an integrator's ``async with`` opens it
    (README, ``enter``)."""
    await kit.__aenter__()


CALLS: dict[str, Call] = {
    **dict.fromkeys(
        (
            "get_room",
            "get_binding",
            "list_bindings",
            "list_members",
            "get_timeline",
            "check_all_timers",
        ),
        room_query,
    ),
    "close": _close,
    "enter": _enter,
    "process_inbound": _process_inbound,
    "parse_voice_session": _parse_voice_session,
    "emit_protocol_trace": _emit_protocol_trace,
    "send_event": _send_event,
    "post": _post,
    "commit_event": _commit_event,
    "update_event": _update_event,
    "delete_event": _delete_event,
    "create_room": _create_room,
    "attach_channel": _attach_channel,
    "detach_channel": _detach_channel,
    "mute": _mute,
    "unmute": _unmute,
    "set_access": _set_access,
    "set_visibility": _set_visibility,
    "update_binding_metadata": _update_binding_metadata,
    "close_room": _close_room,
    "pause_room": _pause_room,
    "resume_room": _resume_room,
    "reopen_room": _reopen_room,
    "send_greeting": _send_greeting,
    "agent.build_identity_block": _build_identity_block,
    "regenerate_response": _regenerate_response,
    "regenerate_target": _regenerate_target,
    "archive_room": _archive_room,
    "check_timers": _check_timers,
    "set_room_timers": _set_room_timers,
    "set_agent_response_policy": _set_agent_response_policy,
    "register_channel": _register_channel,
    "unregister_channel": _unregister_channel,
    "register_hook": _register_hook,
    "add_room_hook": _add_room_hook,
    "remove_room_hook": _remove_room_hook,
    "mute_output": _mute_output,
    "unmute_output": _unmute_output,
    "process_delivery_status": _process_delivery_status,
    "process_webhook": _process_webhook,
    "deliver": _deliver,
    "cancel_delivery": _cancel_delivery,
    "delivery.cancel": _delivery_cancel,
    "delivery.wait": _delivery_wait,
    "steer": _steer,
    "acp.cancel": _acp_cancel,
    "acp.close": _acp_close,
    "agent.direct_prompt": _direct_prompt,
    "channel.provider": _channel_provider,
    "channel.read": _channel_read,
    "agent.extra_tools": read_extra_tools,
    "agent.replace_extra_tool": replace_extra_tool,
}


def result_event_id(result: Any) -> str | None:
    """The id of the event a call's result names, for ``$label`` references."""
    if isinstance(result, InboundResult):
        return None if result.event is None else result.event.id
    if isinstance(result, RoomEvent):
        return result.id
    if isinstance(result, DeliveryOutcome):
        return result.event_id
    if isinstance(result, DelegatedTask):
        return result.id
    return None
