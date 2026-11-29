"""The implementation's WebSocket channel and its connection registry.

roomkit-specs ``conformance/README.md`` (Setup, ``websocket``; the calls
``websocket.register_connection``, ``websocket.subscribe``,
``websocket.unsubscribe``, ``websocket.unregister_connection``,
``connect_websocket`` and ``disconnect_websocket``; the expectation
``websocket_sends``) defines them: the channel is roomkit's own
``WebSocketChannel``, and each registration hands it recording send and
stream functions, which react as their reactions say.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from roomkit import WebSocketChannel
from roomkit.channels import StreamChunk, StreamEnd, StreamStart
from roomkit.models.event import RoomEvent
from tests.conformance._calls import UnreadableError
from tests.conformance._script import Reactions, ScriptedFailureError, event_subject

if TYPE_CHECKING:
    from roomkit import RoomKit
    from tests.conformance._calls import Call
    from tests.conformance._harness import Harness

# The framework events of a WebSocket connection (RFC §8.2, Appendix A.8).
WEBSOCKET_EVENTS = ("channel_connected", "channel_disconnected")

# The members a connection function's reaction takes (README, Calls,
# ``websocket.register_connection``), and those of its ``when``.
CONNECTION_REACTION = {"when", "repeat", "gate", "fail"}
CONNECTION_CONDITION = {"room_id", "text", "stream"}

_REGISTRATION = {
    "channel_id",
    "connection_id",
    "room_id",
    "send_fn",
    "stream_send_fn",
    "record_as",
    "stream_record_as",
}

# Each call's arguments, for the shape check.
WEBSOCKET_ARGUMENTS: dict[str, set[str]] = {
    "websocket.register_connection": _REGISTRATION,
    "connect_websocket": _REGISTRATION,
    "websocket.subscribe": {"channel_id", "connection_id", "room_id"},
    "websocket.unsubscribe": {"channel_id", "connection_id", "room_id"},
    "websocket.unregister_connection": {"channel_id", "connection_id"},
    "disconnect_websocket": {"channel_id", "connection_id"},
}


def websocket_problems(channel: Mapping[str, Any], path: str) -> list[str]:
    """What the runner cannot read of a ``websocket`` channel: another type,
    an option, another member."""
    found = [f"{path}: {name}" for name in channel if name not in {"id", "type", "websocket"}]
    if channel.get("type") != "websocket":
        found.append(f"{path}.type: a websocket channel is of type 'websocket'")
    if channel["websocket"] != {}:
        found.append(f"{path}.websocket: expected {{}}")
    return found


def connection_problems(call: Mapping[str, Any], path: str) -> list[str]:
    """What the runner cannot read of a registration's function reactions."""
    found: list[str] = []
    for member in ("send_fn", "stream_send_fn"):
        reactions = call.get(member, [])
        if not isinstance(reactions, list):
            found.append(f"{path}.{member}: expected a list of reactions")
            continue
        for index, reaction in enumerate(reactions):
            at = f"{path}.{member}[{index}]"
            if not isinstance(reaction, Mapping):
                found.append(f"{at}: expected an object")
                continue
            found += [f"{at}: {name}" for name in reaction if name not in CONNECTION_REACTION]
            found += [
                f"{at}.when: {name}"
                for name in reaction.get("when", {})
                if name not in CONNECTION_CONDITION
            ]
    return found


def _stream_record(message: Any) -> dict[str, Any]:
    """A stream message as ``websocket_sends`` writes it."""
    if isinstance(message, StreamStart):
        return {"stream": "start"}
    if isinstance(message, StreamChunk):
        return {"stream": "delta", "text": message.delta}
    if isinstance(message, StreamEnd):
        return {"stream": "end", "event": message.event.model_dump(mode="json")}
    return {"stream": "error", "error": message.error}


class _Recorder:
    """A registration's recording functions: each records the call it is
    handed under the registration's name (its stream function's own, when
    it names one), then reacts."""

    def __init__(self, harness: Harness, spec: Mapping[str, Any]) -> None:
        self._harness = harness
        channel_sends = harness.observed.websocket_sends.setdefault(spec["channel_id"], {})
        name = spec.get("record_as", spec["connection_id"])
        self._sends = channel_sends.setdefault(name, [])
        # The stream function records apart under its own name when given.
        self._streamed = channel_sends.setdefault(spec.get("stream_record_as", name), [])
        self._send_reactions = Reactions(spec.get("send_fn"))
        self._stream_reactions = Reactions(spec.get("stream_send_fn"))

    async def send(self, connection_id: str, event: RoomEvent) -> None:
        self._sends.append({"event": event.model_dump(mode="json")})
        await self._react(self._send_reactions.pick(event_subject(event, event.room_id)))

    async def stream(self, connection_id: str, message: Any) -> None:
        record = _stream_record(message)
        self._streamed.append(record)
        subject = {"stream": record["stream"], "text": record.get("text")}
        await self._react(self._stream_reactions.pick(subject))

    async def _react(self, reaction: Mapping[str, Any] | None) -> None:
        if reaction is None:
            return
        if (gate := reaction.get("gate")) is not None:
            await self._harness.gates.hold(gate)
        if (message := reaction.get("fail")) is not None:
            raise ScriptedFailureError(message)


def _channel(kit: RoomKit, spec: Mapping[str, Any]) -> WebSocketChannel:
    channel = kit.get_channel(spec["channel_id"])
    if not isinstance(channel, WebSocketChannel):
        raise UnreadableError(f"{spec['channel_id']!r} is no websocket channel of the setup")
    return channel


def _functions(harness: Harness, spec: Mapping[str, Any]) -> dict[str, Any]:
    recorder = _Recorder(harness, spec)
    functions: dict[str, Any] = {"send_fn": recorder.send}
    if "stream_send_fn" in spec:
        functions["stream_send_fn"] = recorder.stream
    return functions


def _org(spec: Mapping[str, Any]) -> dict[str, Any]:
    return {"organization_id": spec["organization_id"]} if "organization_id" in spec else {}


async def _register(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    functions = _functions(harness, spec)
    _channel(kit, spec).register_connection(
        spec["connection_id"],
        functions.pop("send_fn"),
        room_id=spec["room_id"],
        **functions,
        **_org(spec),
    )


async def _subscribe(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    _channel(kit, spec).subscribe(spec["connection_id"], spec["room_id"], **_org(spec))


async def _unsubscribe(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    _channel(kit, spec).unsubscribe(spec["connection_id"], spec["room_id"], **_org(spec))


async def _unregister(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    _channel(kit, spec).unregister_connection(spec["connection_id"], **_org(spec))


async def _connect(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    # The kit reads the channel itself: a channel that is no WebSocket one is
    # its refusal, never the runner's.
    functions = _functions(harness, spec)
    await kit.connect_websocket(
        spec["channel_id"],
        spec["connection_id"],
        functions.pop("send_fn"),
        room_id=spec["room_id"],
        **functions,
        **_org(spec),
    )


async def _disconnect(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> None:
    await kit.disconnect_websocket(spec["channel_id"], spec["connection_id"], **_org(spec))


WEBSOCKET_CALLS: dict[str, Call] = {
    "websocket.register_connection": _register,
    "websocket.subscribe": _subscribe,
    "websocket.unsubscribe": _unsubscribe,
    "websocket.unregister_connection": _unregister,
    "connect_websocket": _connect,
    "disconnect_websocket": _disconnect,
}
