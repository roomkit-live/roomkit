"""Mock realtime voice provider and transport for testing."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from roomkit.providers.ai.base import AIImagePart, AITextPart
from roomkit.providers.ai.tool_calls import CutArguments, realtime_call_arguments
from roomkit.voice.backends.base import (
    AudioReceivedCallback,
    TransportDisconnectCallback,
    VoiceBackend,
)
from roomkit.voice.base import (
    AudioChunk,
    VoiceSession,
    VoiceSessionState,
)
from roomkit.voice.realtime.injection import VoiceInjectionResult
from roomkit.voice.realtime.provider import (
    RealtimeAudioCallback,
    RealtimeAudioVideoProvider,
    RealtimeDelegationCallback,
    RealtimeErrorCallback,
    RealtimeResponseEndCallback,
    RealtimeResponseStartCallback,
    RealtimeSpeechEndCallback,
    RealtimeSpeechStartCallback,
    RealtimeToolCallCallback,
    RealtimeToolCallCancelledCallback,
    RealtimeTranscriptionCallback,
    RealtimeVideoCallback,
    RealtimeVoiceProvider,
)


@dataclass
class MockCall:
    """Record of a method call for test assertions."""

    method: str
    args: dict[str, Any] = field(default_factory=dict)


class MockRealtimeProvider(RealtimeVoiceProvider):
    """Mock realtime voice provider for testing.

    Tracks all method calls and provides helpers to simulate
    provider events (transcriptions, audio, tool calls, etc.).

    Example:
        provider = MockRealtimeProvider()

        # Track calls
        await provider.connect(session, system_prompt="Hello")
        assert provider.calls[-1].method == "connect"

        # Simulate events
        await provider.simulate_transcription(session, "Hi there", "user", True)
        await provider.simulate_audio(session, b"audio-data")
        await provider.simulate_tool_call(session, "call-1", "get_weather", {"city": "NYC"})
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        full_duplex: bool = False,
        tool_result_images: bool = False,
    ) -> None:
        # Left None by default so a test sees what a provider that names no
        # model reports — the case ElevenLabs and PersonaPlex are really in.
        # Pass one to stand in for a provider that does name its model.
        self._model = model
        self.calls: list[MockCall] = []
        self.sent_audio: list[tuple[str, bytes]] = []
        self.injected_texts: list[tuple[str, str, str]] = []  # (session_id, text, role)
        self.tool_results: list[tuple[str, str, str]] = []  # (session_id, call_id, result)
        # (session_id, call_id, parts): the results submit_tool_parts received
        self.tool_parts: list[tuple[str, str, list[AITextPart | AIImagePart]]] = []
        self._tool_result_images = tool_result_images
        # (session_id, delegation_id, text, spoken)
        self.delegation_outputs: list[tuple[str, str, str, bool]] = []
        self._full_duplex = full_duplex
        self._sessions: dict[str, VoiceSession] = {}
        # Callbacks: the base holds one list per registration method, this mock
        # re-declared them and so missed every one the ABC gained afterwards.
        super().__init__()

    @property
    def name(self) -> str:
        return "MockRealtimeProvider"

    @property
    def model_name(self) -> str:
        return self._model or super().model_name

    @property
    def full_duplex(self) -> bool:
        return self._full_duplex

    @property
    def supports_integrator_delegation(self) -> bool:
        """The scripted provider can emit caller transcripts and integrator handoffs."""
        return True

    @property
    def supports_tool_result_images(self) -> bool:
        """``tool_result_images`` at construction: whether results with images
        come through :meth:`submit_tool_parts`."""
        return self._tool_result_images

    async def connect(
        self,
        session: VoiceSession,
        *,
        system_prompt: str | None = None,
        voice: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        input_sample_rate: int = 16000,
        output_sample_rate: int = 24000,
        server_vad: bool = True,
        provider_config: dict[str, Any] | None = None,
    ) -> None:
        self._refuse_session_id_in_use(session, held=session.id in self._sessions)
        session.state = VoiceSessionState.ACTIVE
        session.provider_session_id = f"mock-{session.id}"
        self._sessions[session.id] = session
        self.calls.append(
            MockCall(
                method="connect",
                args={
                    "session_id": session.id,
                    "system_prompt": system_prompt,
                    "voice": voice,
                    "tools": tools,
                    "temperature": temperature,
                    "input_sample_rate": input_sample_rate,
                    "output_sample_rate": output_sample_rate,
                    "server_vad": server_vad,
                },
            )
        )

    async def send_audio(self, session: VoiceSession, audio: bytes) -> None:
        self.sent_audio.append((session.id, audio))
        self.calls.append(
            MockCall(method="send_audio", args={"session_id": session.id, "size": len(audio)})
        )

    async def inject_text(
        self, session: VoiceSession, text: str, *, role: str = "user", silent: bool = False
    ) -> VoiceInjectionResult:
        self.injected_texts.append((session.id, text, role))
        self.calls.append(
            MockCall(
                method="inject_text",
                args={"session_id": session.id, "text": text, "role": role},
            )
        )
        return VoiceInjectionResult(status="sent")

    async def submit_tool_result(self, session: VoiceSession, call_id: str, result: str) -> None:
        self.tool_results.append((session.id, call_id, result))
        self.calls.append(
            MockCall(
                method="submit_tool_result",
                args={"session_id": session.id, "call_id": call_id, "result": result},
            )
        )

    async def submit_tool_parts(
        self, session: VoiceSession, call_id: str, parts: list[AITextPart | AIImagePart]
    ) -> None:
        self.tool_parts.append((session.id, call_id, list(parts)))
        self.calls.append(
            MockCall(
                method="submit_tool_parts",
                args={"session_id": session.id, "call_id": call_id, "parts": list(parts)},
            )
        )

    async def submit_delegation_output(
        self, session: VoiceSession, delegation_id: str, text: str, *, spoken: bool
    ) -> None:
        self.delegation_outputs.append((session.id, delegation_id, text, spoken))
        self.calls.append(
            MockCall(
                method="submit_delegation_output",
                args={
                    "session_id": session.id,
                    "delegation_id": delegation_id,
                    "text": text,
                    "spoken": spoken,
                },
            )
        )

    async def interrupt(self, session: VoiceSession) -> None:
        self.calls.append(MockCall(method="interrupt", args={"session_id": session.id}))

    async def truncate_audio(self, session: VoiceSession, audio_end_ms: int) -> None:
        self.calls.append(
            MockCall(
                method="truncate_audio",
                args={"session_id": session.id, "audio_end_ms": audio_end_ms},
            )
        )

    async def send_activity_start(self, session: VoiceSession) -> None:
        self.calls.append(MockCall(method="send_activity_start", args={"session_id": session.id}))

    async def send_activity_end(self, session: VoiceSession) -> None:
        self.calls.append(MockCall(method="send_activity_end", args={"session_id": session.id}))

    async def disconnect(self, session: VoiceSession) -> None:
        session.state = VoiceSessionState.ENDED
        # A disconnect acts on the connection of the session it is handed
        # only: the id may be a newer session's now (RMK-2510).
        if self._sessions.get(session.id) is session:
            del self._sessions[session.id]
        self.calls.append(MockCall(method="disconnect", args={"session_id": session.id}))

    async def close(self) -> None:
        self._sessions.clear()
        self.calls.append(MockCall(method="close"))

    # -- Callback registration --

    def on_audio(self, callback: RealtimeAudioCallback) -> None:
        self._audio_callbacks.append(callback)

    def on_transcription(self, callback: RealtimeTranscriptionCallback) -> None:
        self._transcription_callbacks.append(callback)

    def on_speech_start(self, callback: RealtimeSpeechStartCallback) -> None:
        self._speech_start_callbacks.append(callback)

    def on_speech_end(self, callback: RealtimeSpeechEndCallback) -> None:
        self._speech_end_callbacks.append(callback)

    def on_tool_call(self, callback: RealtimeToolCallCallback) -> None:
        self._tool_call_callbacks.append(callback)

    def on_tool_call_cancelled(self, callback: RealtimeToolCallCancelledCallback) -> None:
        self._tool_call_cancelled_callbacks.append(callback)

    def on_delegation(self, callback: RealtimeDelegationCallback) -> None:
        self._delegation_callbacks.append(callback)

    def on_response_start(self, callback: RealtimeResponseStartCallback) -> None:
        self._response_start_callbacks.append(callback)

    def on_response_end(self, callback: RealtimeResponseEndCallback) -> None:
        self._response_end_callbacks.append(callback)

    def on_error(self, callback: RealtimeErrorCallback) -> None:
        self._error_callbacks.append(callback)

    # -- Test helpers: simulate provider events --

    async def simulate_audio(self, session: VoiceSession, audio: bytes) -> None:
        """Simulate audio output from the provider."""
        for cb in self._audio_callbacks:
            result = cb(session, audio)
            if hasattr(result, "__await__"):
                await result

    async def simulate_transcription(
        self,
        session: VoiceSession,
        text: str,
        role: str = "assistant",
        is_final: bool = True,
    ) -> None:
        """Simulate a transcription event from the provider."""
        for cb in self._transcription_callbacks:
            result = cb(session, text, role, is_final)
            if hasattr(result, "__await__"):
                await result

    async def simulate_speech_start(self, session: VoiceSession) -> None:
        """Simulate speech start detection."""
        for cb in self._speech_start_callbacks:
            result = cb(session)
            if hasattr(result, "__await__"):
                await result

    async def simulate_speech_end(self, session: VoiceSession) -> None:
        """Simulate speech end detection."""
        for cb in self._speech_end_callbacks:
            result = cb(session)
            if hasattr(result, "__await__"):
                await result

    async def simulate_tool_call(
        self,
        session: VoiceSession,
        call_id: str,
        name: str,
        arguments: dict[str, Any] | str | None = None,
    ) -> None:
        """Simulate a tool call from the provider.

        *arguments* are read as a real provider reads the wire's
        (:func:`~roomkit.providers.ai.tool_calls.readable_arguments`): text
        that reads as an object becomes that mapping, and text that does not
        reaches the callbacks as text, an unreadable call. A
        :class:`~roomkit.providers.ai.tool_calls.CutArguments` is read as a
        call its response cut, by the rule real providers apply
        (:func:`~roomkit.providers.ai.tool_calls.realtime_call_arguments`).
        """
        args = realtime_call_arguments(arguments, cut=isinstance(arguments, CutArguments))
        for cb in self._tool_call_callbacks:
            result = cb(session, call_id, name, args)
            if hasattr(result, "__await__"):
                await result

    async def simulate_tool_call_cancellation(
        self, session: VoiceSession, call_ids: list[str]
    ) -> None:
        """Simulate the model abandoning outstanding tool calls (RFC §12.4)."""
        for cb in self._tool_call_cancelled_callbacks:
            result = cb(session, list(call_ids))
            if hasattr(result, "__await__"):
                await result

    async def simulate_usage(
        self,
        session: VoiceSession,
        input_tokens: int,
        output_tokens: int,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Simulate a usage report from the provider (RFC §12.4.2).

        Lands on ``session.last_usage`` and fires ``on_usage``, the way a real
        provider's own report does. ``details`` stands in for the breakdown an
        API sends beside its two totals.
        """
        self._record_usage(session, input_tokens, output_tokens, details=details)
        await asyncio.sleep(0)  # let the callbacks' task run

    async def simulate_delegation(
        self, session: VoiceSession, delegation_id: str, target: str = "integrator"
    ) -> None:
        """Simulate the model handing reasoning to a backend (RFC §12.4.1)."""
        for cb in self._delegation_callbacks:
            result = cb(session, delegation_id, target)
            if hasattr(result, "__await__"):
                await result

    async def simulate_response_start(self, session: VoiceSession) -> None:
        """Simulate response generation starting."""
        for cb in self._response_start_callbacks:
            result = cb(session)
            if hasattr(result, "__await__"):
                await result

    async def simulate_response_end(self, session: VoiceSession) -> None:
        """Simulate response generation ending."""
        for cb in self._response_end_callbacks:
            result = cb(session)
            if hasattr(result, "__await__"):
                await result

    async def simulate_error(self, session: VoiceSession, code: str, message: str) -> None:
        """Simulate a provider error."""
        for cb in self._error_callbacks:
            result = cb(session, code, message)
            if hasattr(result, "__await__"):
                await result


class MockRealtimeAudioVideoProvider(MockRealtimeProvider, RealtimeAudioVideoProvider):
    """Mock realtime audio+video provider for testing.

    Extends :class:`MockRealtimeProvider` with video callback support.
    Use ``simulate_video()`` to fire video frames in tests.

    Example:
        provider = MockRealtimeAudioVideoProvider()
        provider.on_video(handle_video)
        await provider.simulate_video(session, video_frame)
    """

    def __init__(self, model: str | None = None) -> None:
        super().__init__(model)
        self._video_callbacks: list[RealtimeVideoCallback] = []

    @property
    def name(self) -> str:
        return "MockRealtimeAudioVideoProvider"

    def on_video(self, callback: RealtimeVideoCallback) -> None:
        self._video_callbacks.append(callback)

    async def simulate_video(self, session: VoiceSession, video_frame: Any) -> None:
        """Simulate a video frame from the provider."""
        for cb in self._video_callbacks:
            result = cb(session, video_frame)
            if hasattr(result, "__await__"):
                await result


class MockRealtimeTransport(VoiceBackend):
    """Mock realtime audio transport for testing.

    Tracks all method calls and provides helpers to simulate
    client events (audio, disconnection).

    Example:
        transport = MockRealtimeTransport()

        await transport.accept(session, "fake-ws")
        assert transport.calls[-1].method == "accept"

        # Simulate client audio
        await transport.simulate_client_audio(session, b"audio-data")
    """

    def __init__(self) -> None:
        self.calls: list[MockCall] = []
        self.sent_audio: list[tuple[str, bytes]] = []
        self.sent_messages: list[tuple[str, dict[str, Any]]] = []
        self._connections: dict[str, Any] = {}
        # Callbacks
        self._audio_callbacks: list[AudioReceivedCallback] = []
        self._disconnect_callbacks: list[TransportDisconnectCallback] = []

    @property
    def name(self) -> str:
        return "MockRealtimeTransport"

    async def accept(self, session: VoiceSession, connection: Any) -> None:
        self._connections[session.id] = connection
        self.calls.append(MockCall(method="accept", args={"session_id": session.id}))

    async def send_audio(
        self,
        session: VoiceSession,
        audio: bytes | AsyncIterator[AudioChunk],
    ) -> None:
        if isinstance(audio, bytes):
            self.sent_audio.append((session.id, audio))
            self.calls.append(
                MockCall(
                    method="send_audio",
                    args={"session_id": session.id, "size": len(audio)},
                )
            )

    async def send_message(self, session: VoiceSession, message: dict[str, Any]) -> None:
        """Send a JSON message (not part of VoiceBackend ABC, used by tests)."""
        self.sent_messages.append((session.id, message))
        self.calls.append(
            MockCall(
                method="send_message",
                args={"session_id": session.id, "type": message.get("type")},
            )
        )

    async def disconnect(self, session: VoiceSession) -> None:
        self._connections.pop(session.id, None)
        self.calls.append(MockCall(method="disconnect", args={"session_id": session.id}))

    async def close(self) -> None:
        self._connections.clear()
        self.calls.append(MockCall(method="close"))

    def set_input_muted(self, session: VoiceSession, muted: bool) -> None:
        self.calls.append(
            MockCall(
                method="set_input_muted",
                args={"session_id": session.id, "muted": muted},
            )
        )

    # -- Callback registration --

    def on_audio_received(self, callback: AudioReceivedCallback) -> None:
        self._audio_callbacks.append(callback)

    def on_client_disconnected(self, callback: TransportDisconnectCallback) -> None:
        self._disconnect_callbacks.append(callback)

    # -- Test helpers --

    async def simulate_client_audio(self, session: VoiceSession, audio: bytes) -> None:
        """Simulate audio received from the client browser."""
        for cb in self._audio_callbacks:
            result = cb(session, audio)
            if hasattr(result, "__await__"):
                await result

    async def simulate_client_disconnect(self, session: VoiceSession) -> None:
        """Simulate the client disconnecting."""
        self._connections.pop(session.id, None)
        for cb in self._disconnect_callbacks:
            result = cb(session)
            if hasattr(result, "__await__"):
                await result
