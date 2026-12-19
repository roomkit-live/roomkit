"""A scripted speech-to-speech provider behind a real realtime voice channel."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator, Mapping
from typing import TYPE_CHECKING, Any

from roomkit import RealtimeAudioVideoChannel, RoomKit, UnservedToolCallError
from roomkit.channels.realtime_voice import RealtimeVoiceChannel
from roomkit.providers.ai.base import AIImagePart, AITextPart
from roomkit.tools import compose_tool_handlers
from roomkit.voice.base import VoiceSession, VoiceSessionState
from roomkit.voice.realtime.injection import VoiceInjectionResult
from roomkit.voice.realtime.reasoning import ReasoningBackend, ReasoningOutput, ReasoningRequest
from tests.conformance._agent import result_content, returned_parts
from tests.conformance._capture import CAPTURE_SINCE
from tests.conformance._conference_model import MODEL_CALLS
from tests.conformance._handler_scripts import act as script_act
from tests.conformance._handler_scripts import context_answer
from tests.conformance._mcp import declared_dicts, tool_handlers
from tests.conformance._realtime_io import (
    IO_ARGUMENTS,
    READ_MEMBERS,
    START_MEMBERS,
    IOProvider,
    channel_options,
    io_call,
)
from tests.conformance._realtime_io import read as io_read
from tests.conformance._realtime_reads import (
    CONFIGURATION,
    READS_ARGUMENTS,
    RecordingTransport,
    configuration,
    on_usage,
    prompt_and_voice,
    reads_call,
)
from tests.conformance._realtime_reads import read as reads_read
from tests.conformance._realtime_tools import (
    BackendRecord,
    act,
    declaration,
    declared_names,
    nameless_tools,
    reasoning_backend,
)
from tests.conformance._voice_pipeline import Trace

if TYPE_CHECKING:
    from tests.conformance._harness import Harness
    from tests.conformance._script import Gates

# The members of a channel's ``realtime`` spec this module reads.
STATE_MEMBERS = {"reconnects_on_reconfigure", "accepts_images"}


class _Provider(IOProvider):
    """Expose the provider's outbound wire and its connection-scoped call ids."""

    def __init__(self, spec: Mapping[str, Any], gates: Gates) -> None:
        super().__init__(spec, gates)
        self.accepts_images = bool(spec.get("accepts_images", False))
        self.image: dict[str, Any] | None = None
        self.injections: list[dict[str, Any]] = []
        self.outstanding: set[str] = set()
        self.declared: list[dict[str, int]] = []
        # Per declaration, the tools it declares that name nothing.
        self.nameless: list[list[dict[str, Any]]] = []
        self.reconfigures: list[dict[str, Any]] = []
        # Each result the provider received, in order: its text, or the parts
        # submit_tool_parts was handed (README, ``results``).
        self.answers: list[dict[str, Any]] = []

    def _declare(self, tools: Any) -> None:
        self.declared.append(declared_names(tools))
        self.nameless.append(nameless_tools(tools))

    async def connect(self, session: VoiceSession, **kwargs: Any) -> None:
        self._declare(kwargs.get("tools"))
        await super().connect(session, **kwargs)

    async def inject_image(
        self,
        session: VoiceSession,
        image_data: bytes,
        mime_type: str = "image/png",
        *,
        prompt: str = "",
        silent: bool = False,
    ) -> None:
        if not self.accepts_images:
            await super().inject_image(
                session, image_data, mime_type, prompt=prompt, silent=silent
            )
            return
        self.image = {
            "image": base64.b64encode(image_data).decode("ascii"),
            "mime_type": mime_type,
            "prompt": prompt,
            "silent": silent,
        }

    async def inject_text(
        self, session: VoiceSession, text: str, *, role: str = "user", silent: bool = False
    ) -> VoiceInjectionResult | None:
        result = await super().inject_text(session, text, role=role, silent=silent)
        # A not_sent result submitted nothing (README, "Scripted realtime sessions").
        if result is None or result.status != "not_sent":
            self.injections.append(
                {"session_id": session.id, "text": text, "role": role, "silent": silent}
            )
        return result

    async def submit_tool_result(self, session: VoiceSession, call_id: str, result: str) -> None:
        self.outstanding.discard(call_id)
        await super().submit_tool_result(session, call_id, result)
        self.answers.append({"call_id": call_id, "result": result})

    async def submit_tool_parts(
        self, session: VoiceSession, call_id: str, parts: list[AITextPart | AIImagePart]
    ) -> None:
        self.outstanding.discard(call_id)
        await super().submit_tool_parts(session, call_id, parts)
        self.answers.append({"call_id": call_id, "parts": result_content(parts)})

    async def reconfigure(self, session: VoiceSession, **kwargs: Any) -> None:
        self.reconfigures.append(configuration(session, kwargs))
        if self._spec.get("reconnects_on_reconfigure"):
            # The provider interface's default: disconnect, renegotiate and
            # connect again, the connect recording what it declares (README,
            # ``reconnects_on_reconfigure``).
            await super().reconfigure(session, **kwargs)
        elif kwargs.get("tools") is not None:
            self._declare(kwargs["tools"])
        orphaned = sorted(self.outstanding)
        self.outstanding.clear()
        await self.simulate_tool_call_cancellation(session, orphaned)


class _FailingBackend(ReasoningBackend):
    def __init__(self, message: str) -> None:
        self.message = message

    def run(self, request: ReasoningRequest) -> AsyncIterator[ReasoningOutput]:
        raise RuntimeError(self.message)


class ScriptedRealtimeSession:
    """One session per fixture, retained after its end to script late callbacks."""

    def __init__(
        self,
        channel_id: str,
        spec: Mapping[str, Any],
        gates: Gates,
        kit: RoomKit,
        harness: Harness,
        options: Mapping[str, Any],
        *,
        audio_video: bool = False,
    ) -> None:
        self.provider = _Provider(spec, gates)
        self.trace: Trace = []
        self._tools = spec.get("tools", {})
        self._gates = gates
        self._kit = kit
        self._harness = harness
        self._session: VoiceSession | None = None
        # The first session started in each room, and each session a start
        # named (README, ``realtime.start``'s ``session_id``).
        self._rooms: dict[str, VoiceSession] = {}
        self._named: dict[str, VoiceSession] = {}
        self.handlers: list[dict[str, str]] = []
        self.backend = BackendRecord()
        options = dict(options) | channel_options(spec, self.trace) | prompt_and_voice(spec)
        self.usage_reports = on_usage(self.provider, spec, gates)
        source_id = spec.get("capture_source")
        self.transport = (
            RecordingTransport() if source_id is None else harness.capture.transport(source_id)
        )
        self._capture = harness.capture
        if "reasoning" in spec:
            options["reasoning_backend"] = reasoning_backend(
                spec["reasoning"], harness, kit, self.backend
            )
        if "reasoning_error" in spec:
            options["reasoning_backend"] = _FailingBackend(spec["reasoning_error"])
        # The audio-video channel of a realtime model, or its voice channel
        # (README, "Scripted realtime sessions").
        kind = RealtimeAudioVideoChannel if audio_video else RealtimeVoiceChannel
        mcp = harness.mcp.by_channel.get(channel_id, ())
        self.channel = kind(
            channel_id,
            provider=self.provider,
            transport=self.transport,
            tools=[
                *(
                    declaration(name, tool)
                    for name, tool in self._tools.items()
                    if tool.get("declared", True)
                ),
                *declared_dicts(mcp),
                # Provider-native tools, which name nothing (README, ``native_tools``).
                *(dict(tool) for tool in spec.get("native_tools", [])),
            ],
            tool_handler=self._tool_handler(spec, tool_handlers(mcp)),
            **options,
        )
        if source_id is not None:
            harness.capture.attach(source_id, self.channel)

    @property
    def session(self) -> VoiceSession:
        """The session started, or the one a held start is creating."""
        session = self._session or self.provider.connecting
        if session is None:
            raise ValueError("start the realtime session first")
        return session

    async def start(self, spec: Mapping[str, Any]) -> None:
        held = self._session is None and self.provider.connecting is not None
        name = spec.get("session_id")
        if held or (spec["room_id"] in self._rooms and name is None):
            raise ValueError("this scripted channel already started a session in that room")
        self.provider.hold = {key: spec[key] for key in START_MEMBERS if key in spec}
        # The session's own prompt, voice and tools, given as it opens
        # (README, ``realtime.start``).
        metadata = prompt_and_voice(spec)
        if (tools := spec.get("tools")) is not None:
            metadata["tools"] = [self.declare(name) for name in tools]
        if "capture_since" in spec:
            # The caller's mark, which the transport subscribes with (RFC §12.12).
            metadata[CAPTURE_SINCE] = self._capture.mark(spec["capture_since"])
        organization = {k: spec[k] for k in ("organization_id",) if k in spec}
        session = await self.channel.start_session(
            spec["room_id"],
            spec["participant_id"],
            object(),
            metadata=metadata or None,
            **organization,
        )
        self._session = self._session or session
        self._rooms.setdefault(spec["room_id"], session)
        if name is not None:
            # Another room's start or a session of a restarted process may
            # not take a name already given (README, Normalization).
            self._harness.name_session(name, session.id)
            self._named[name] = session

    async def end(self, name: str | None) -> None:
        """Ends the session a start named *name*, the first when ``None``."""
        await self.channel.end_session(self.session if name is None else self.named(name))

    def named(self, name: str) -> VoiceSession:
        """The session a ``realtime.start`` of this channel named *name*."""
        if name not in self._named:
            raise AssertionError(f"no session named {name} on this channel")
        return self._named[name]

    def session_in(self, room_id: str) -> VoiceSession:
        """The session this channel started in *room_id*. A room with no
        session started fails the scenario: the runner cannot read the
        call, never the implementation's ``invalid_argument``."""
        if room_id not in self._rooms:
            raise AssertionError(f"no session of this channel in room {room_id}")
        return self._rooms[room_id]

    def declare(self, name: str) -> dict[str, Any]:
        """The declaration of the channel's scripted tool *name*."""
        return declaration(name, self._tools.get(name, {}))

    def configure(self, spec: Mapping[str, Any]) -> None:
        self.channel.configure(
            tools=[self.declare(name) for name in spec["tools"]],
            system_prompt=spec.get("system_prompt"),
            voice=spec.get("voice"),
        )

    def _tool_handler(self, spec: Mapping[str, Any], mcp: list[Any]) -> Any:
        """The channel's tool handler: none with ``tool_handler: false``; its
        MCP servers' handlers chained before the scripted tools' (README,
        ``mcp_servers``), which then decline a name they do not hold."""
        if spec.get("tool_handler") is False:
            return None
        if not mcp:
            return self._handle
        return compose_tool_handlers(*mcp, self._scripted)

    async def _scripted(self, name: str, arguments: dict[str, Any]) -> str:
        if name not in self._tools:
            raise UnservedToolCallError(name)
        return await self._handle(name, arguments)

    async def _handle(self, name: str, arguments: dict[str, Any]) -> str:
        tool = self._tools[name]
        try:
            if "gate" in tool:
                await self._gates.hold(tool["gate"])
            if mode := tool.get("reconnect"):
                change = self.channel.reconfigure_session(
                    self.session, system_prompt="Reconfigured"
                )
                if mode == "child":
                    await asyncio.create_task(change)
                else:
                    await change
            await act(tool, self.channel, self.session, self._kit)
            # Declines the call, or delegates a task (README, a tool's
            # ``declines`` and ``delegate``).
            await script_act(name, tool, self._kit)
            if "after_gate" in tool:
                await self._gates.hold(tool["after_gate"])
            if "delay_ms" in tool:
                # Still working a while past its ending (README, a tool's ``delay_ms``).
                await asyncio.sleep(tool["delay_ms"] / 1000)
        except asyncio.CancelledError:
            self.handlers.append({"name": name, "outcome": "interrupted"})
            raise
        except UnservedToolCallError:
            self.handlers.append({"name": name, "outcome": "declined"})
            raise
        if tool.get("returns_context"):
            # The call's tool context, read where it runs, which ``handlers``
            # shows too (README, ``returns_context``).
            context = context_answer()
            self.handlers.append({"name": name, "outcome": "returned", "context": context})
            return json.dumps(context)
        if "fails" in tool:
            self.handlers.append({"name": name, "outcome": "raised"})
            raise RuntimeError(tool["fails"])
        self.handlers.append({"name": name, "outcome": "returned"})
        if "returns_parts" in tool:
            # A text and its images (README, a tool's ``returns_parts``).
            return returned_parts(tool["returns_parts"])
        return tool["result"]

    def state(self) -> str | None:
        """The state of the session the steps address, null before any start."""
        session = self._session or self.provider.connecting
        return None if session is None else session.state.value

    def end_reason(self) -> str | None:
        """Why the framework ended that session by itself, null otherwise."""
        reason = self._session.end_reason if self._session else None
        return None if reason is None else reason.value

    def read(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "state": self.state(),
            "end_reason": self.end_reason(),
            "injections": list(self.provider.injections),
            "results": list(self.provider.answers),
            "handlers": list(self.handlers),
            "declared": list(self.provider.declared),
            "declared_nameless": list(self.provider.nameless),
            "backend_requests": list(self.backend.requests),
            "backend_calls": list(self.backend.calls),
            **io_read(self.provider, self.channel, self.trace, spec),
            **reads_read(
                self.provider,
                self.transport,
                self._session,
                self.provider.reconfigures,
                self.usage_reports,
            ),
        }


REALTIME_ARGUMENTS = {
    "realtime.start": {
        "channel_id",
        "room_id",
        "participant_id",
        "tools",
        "capture_since",
        "session_id",
    }
    | START_MEMBERS
    | set(CONFIGURATION),
    "realtime.end": {"channel_id", "session_id"},
    "realtime.hang_up": {"channel_id", "within"},
    "realtime.read": {"channel_id"} | READ_MEMBERS,
    "realtime.image": {"channel_id", "image", "mime_type", "prompt", "silent"},
    "realtime.inject": {"channel_id", "text", "role"},
    "realtime.tool_call": {
        "channel_id",
        "call_id",
        "name",
        "arguments",
        "arguments_text",
        "session_id",
    },
    "realtime.cancel": {"channel_id", "call_ids"},
    "realtime.delegate": {"channel_id", "delegation_id", "target"},
    "realtime.error": {"channel_id", "code", "message", "reconnect"},
    "realtime.configure": {"channel_id", "tools", "system_prompt", "voice"},
    "realtime.set_state": {"channel_id", "state"},
    **IO_ARGUMENTS,
    **READS_ARGUMENTS,
}


async def realtime_call(kit: RoomKit, harness: Harness, spec: Mapping[str, Any]) -> Any:
    if spec["call"] in MODEL_CALLS and spec["channel_id"] in harness.conferences:
        # A conference's model (README, "Scripted conference model").
        return await io_call(kit, harness, spec)
    fixture = harness.realtime_fixture(kit, spec["channel_id"])
    provider = fixture.provider
    match spec["call"]:
        case "realtime.start":
            await fixture.start(spec)
        case "realtime.end":
            await fixture.end(spec.get("session_id"))
        case "realtime.hang_up":
            within = {"within": spec["within"]} if "within" in spec else {}
            await fixture.channel.hang_up(fixture.session, **within)
        case "realtime.read":
            return fixture.read(spec)
        case "realtime.image":
            options = {key: spec[key] for key in ("mime_type", "prompt", "silent") if key in spec}
            fixture.provider.image = None
            await fixture.channel.inject_image(
                fixture.session, base64.b64decode(spec["image"], validate=True), **options
            )
            return fixture.provider.image
        case "realtime.inject":
            await fixture.channel.inject_text(fixture.session, spec["text"], role=spec["role"])
        case "realtime.tool_call":
            provider.outstanding.add(spec["call_id"])
            # Text in place of an object: arguments as the model wrote them.
            arguments = spec.get("arguments_text", spec.get("arguments", {}))
            # The session a start named makes the call, else the first.
            name = spec.get("session_id")
            session = fixture.session if name is None else fixture.named(name)
            await provider.simulate_tool_call(session, spec["call_id"], spec["name"], arguments)
        case "realtime.cancel":
            provider.outstanding.difference_update(spec["call_ids"])
            await provider.simulate_tool_call_cancellation(fixture.session, spec["call_ids"])
        case "realtime.delegate":
            await provider.simulate_delegation(
                fixture.session, spec["delegation_id"], spec["target"]
            )
        case "realtime.error":
            if spec.get("reconnect"):
                pending = True

                async def reconnect(session: VoiceSession, _code: str, _message: str) -> None:
                    nonlocal pending
                    if not pending:
                        return
                    pending = False
                    session.renegotiate()
                    await provider.connect(session)

                provider.on_error(reconnect)
                await provider.disconnect(fixture.session)
            await provider.simulate_error(fixture.session, spec["code"], spec["message"])
        case "realtime.configure":
            fixture.configure(spec)
        case "realtime.set_state":
            # As the integrator sets it: on the session itself (RFC §12.2).
            fixture.session.state = VoiceSessionState[spec["state"].upper()]
        case _:
            raise ValueError(f"Unknown realtime call {spec['call']}")
    return None


REALTIME_CALLS = (
    dict.fromkeys(REALTIME_ARGUMENTS, realtime_call)
    | dict.fromkeys(IO_ARGUMENTS, io_call)
    | dict.fromkeys(READS_ARGUMENTS, reads_call)
)
