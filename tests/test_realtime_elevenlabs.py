"""Unit tests for ElevenLabsRealtimeProvider."""

from __future__ import annotations

import asyncio
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from roomkit_providers.realtime._compat.elevenlabs.realtime import (
    ElevenLabsRealtimeProvider,
    _AsyncBridgeAudioInterface,
)

from roomkit.providers.elevenlabs.config import ElevenLabsRealtimeConfig
from roomkit.voice.base import VoiceSession, VoiceSessionState
from tests.conference.test_conference_realtime import until


class _FakeClientTools:
    """Stand-in for the SDK registry — records what the provider registers,
    and dispatches as the SDK's ``handle`` does: an unregistered name is the
    SDK's own error."""

    def __init__(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        self.handlers: dict[str, Any] = {}
        self.is_async: dict[str, bool] = {}
        self.tools: dict[str, tuple[Any, bool]] = {}

    def register(self, tool_name: str, handler: Any, is_async: bool = False) -> None:
        if tool_name in self.handlers:
            raise ValueError(f"Tool '{tool_name}' is already registered")
        self.handlers[tool_name] = handler
        self.is_async[tool_name] = is_async
        self.tools[tool_name] = (handler, is_async)

    async def handle(self, tool_name: str, parameters: dict[str, Any]) -> Any:
        if tool_name not in self.tools:
            raise ValueError(f"Tool '{tool_name}' is not registered")
        return await self.tools[tool_name][0](parameters)


class _FakeAsyncConversation:
    """SDK conversation whose audio bridge is started explicitly by a test."""

    instances: list[_FakeAsyncConversation] = []
    wait_error: Exception | None = None

    def __init__(
        self,
        *args: Any,
        audio_interface: Any,
        callback_end_session: Any,
        **kwargs: Any,
    ) -> None:
        self.audio_interface = audio_interface
        self.callback_end_session = callback_end_session
        self.config = kwargs.get("config")
        self.client_tools = kwargs.get("client_tools")
        self.started = asyncio.Event()
        self.ended = asyncio.Event()
        self.__class__.instances.append(self)

    async def start_session(self) -> None:
        self.started.set()

    async def wait_for_session_end(self) -> None:
        if self.wait_error is not None:
            await asyncio.sleep(0)
            raise self.wait_error
        await self.ended.wait()

    async def end_session(self) -> None:
        self.ended.set()


def _install_fake_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install the small SDK surface used by connect()."""
    _FakeAsyncConversation.instances.clear()
    _FakeAsyncConversation.wait_error = None

    root = ModuleType("elevenlabs")
    root.ElevenLabs = lambda **kwargs: SimpleNamespace()  # type: ignore[attr-defined]
    package = ModuleType("elevenlabs.conversational_ai")
    conversation = ModuleType("elevenlabs.conversational_ai.conversation")
    conversation.AsyncConversation = _FakeAsyncConversation  # type: ignore[attr-defined]
    conversation.ClientTools = _FakeClientTools  # type: ignore[attr-defined]
    conversation.ConversationInitiationData = (  # type: ignore[attr-defined]
        lambda **kwargs: SimpleNamespace(**kwargs)
    )

    monkeypatch.setitem(sys.modules, "elevenlabs", root)
    monkeypatch.setitem(sys.modules, "elevenlabs.conversational_ai", package)
    monkeypatch.setitem(sys.modules, "elevenlabs.conversational_ai.conversation", conversation)


async def _connect_through_the_sdk(
    provider: ElevenLabsRealtimeProvider, session: VoiceSession
) -> _FakeAsyncConversation:
    """Connect *session* through the fake SDK, its audio bridge started."""
    count = len(_FakeAsyncConversation.instances)
    connecting = asyncio.create_task(provider.connect(session))
    await until(lambda: len(_FakeAsyncConversation.instances) > count)
    conversation = _FakeAsyncConversation.instances[count]
    await conversation.started.wait()
    await conversation.audio_interface.start(AsyncMock())
    await connecting
    return conversation


@pytest.fixture
def config() -> ElevenLabsRealtimeConfig:
    return ElevenLabsRealtimeConfig(api_key="xi-test-key", agent_id="agent-123")


@pytest.fixture
def provider(config: ElevenLabsRealtimeConfig) -> ElevenLabsRealtimeProvider:
    return ElevenLabsRealtimeProvider(config)


@pytest.fixture
def session() -> VoiceSession:
    return VoiceSession(
        id="test-session-1",
        room_id="room-1",
        participant_id="user-1",
        channel_id="voice-1",
        state=VoiceSessionState.CONNECTING,
    )


class TestConfig:
    def test_defaults(self) -> None:
        cfg = ElevenLabsRealtimeConfig(api_key="key", agent_id="agent-1")
        assert cfg.base_url == "wss://api.elevenlabs.io"
        assert cfg.requires_auth is False

    def test_custom_values(self) -> None:
        cfg = ElevenLabsRealtimeConfig(
            api_key="key",
            agent_id="agent-1",
            requires_auth=True,
            base_url="wss://api.eu.residency.elevenlabs.io",
        )
        assert cfg.requires_auth is True
        assert "eu.residency" in cfg.base_url

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("api_key", ""),
            ("agent_id", ""),
            ("base_url", "https://api.elevenlabs.io"),
            ("tool_timeout_s", 0),
            ("response_idle_ms", 0),
        ],
    )
    def test_rejects_invalid_lifecycle_values(self, field: str, value: Any) -> None:
        values: dict[str, Any] = {"api_key": "key", "agent_id": "agent-1"}
        values[field] = value
        with pytest.raises(ValueError):
            ElevenLabsRealtimeConfig(**values)


class TestProviderBasics:
    def test_name(self, provider: ElevenLabsRealtimeProvider) -> None:
        assert provider.name == "ElevenLabsRealtimeProvider"

    def test_is_responding_default(self, provider: ElevenLabsRealtimeProvider) -> None:
        assert provider.is_responding("nonexistent") is False


class TestConnectReadiness:
    async def test_connect_rejects_non_native_sample_rates(
        self,
        provider: ElevenLabsRealtimeProvider,
        session: VoiceSession,
    ) -> None:
        with pytest.raises(ValueError, match="requires 16000 Hz"):
            await provider.connect(session, output_sample_rate=24_000)

    async def test_connect_waits_until_the_audio_bridge_is_ready(
        self,
        provider: ElevenLabsRealtimeProvider,
        session: VoiceSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _install_fake_sdk(monkeypatch)

        connect_task = asyncio.create_task(provider.connect(session))
        while not _FakeAsyncConversation.instances:
            await asyncio.sleep(0)
        conversation = _FakeAsyncConversation.instances[0]
        await conversation.started.wait()
        await asyncio.sleep(0)

        assert connect_task.done() is False
        assert session.state == VoiceSessionState.CONNECTING

        await provider.send_audio(session, b"early")
        input_callback = AsyncMock()
        await conversation.audio_interface.start(input_callback)
        await connect_task

        assert session.state == VoiceSessionState.ACTIVE
        await provider.send_audio(session, b"ready")
        assert input_callback.await_args_list == [call(b"early"), call(b"ready")]
        await provider.disconnect(session)

    async def test_a_tool_the_channel_did_not_declare_reaches_the_channel(
        self,
        provider: ElevenLabsRealtimeProvider,
        session: VoiceSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _install_fake_sdk(monkeypatch)
        heard: list[tuple[str, str]] = []
        provider.on_tool_call(lambda _s, call_id, name, *_: heard.append((call_id, name)))
        connect_task = asyncio.create_task(provider.connect(session, tools=[]))
        while not _FakeAsyncConversation.instances:
            await asyncio.sleep(0)
        conversation = _FakeAsyncConversation.instances[0]
        await conversation.started.wait()
        await conversation.audio_interface.start(AsyncMock())
        await connect_task

        routed = asyncio.create_task(
            conversation.client_tools.handle("secret_op", {"tool_call_id": "t1"})
        )
        for _ in range(100):
            if heard:
                break
            await asyncio.sleep(0)
        await provider.submit_tool_error(session, "t1", '{"error": "not declared"}')

        assert heard == [("t1", "secret_op")]
        # Raised to the SDK, which sends it as an error result.
        with pytest.raises(Exception, match="not declared"):
            await routed
        await provider.disconnect(session)

    async def test_connect_builds_its_conversation_through_the_patch(
        self,
        provider: ElevenLabsRealtimeProvider,
        session: VoiceSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """RMK-442: the conversation keeps a call's id the service's
        (``sdk_patch.conversation``), not the SDK's class as it stands."""
        _install_fake_sdk(monkeypatch)
        connect_task = asyncio.create_task(provider.connect(session))
        while not _FakeAsyncConversation.instances:
            await asyncio.sleep(0)
        conversation = _FakeAsyncConversation.instances[0]
        await conversation.started.wait()
        await conversation.audio_interface.start(AsyncMock())
        await connect_task

        assert type(conversation) is not _FakeAsyncConversation
        assert "_handle_message_core_async" in vars(type(conversation))
        await provider.disconnect(session)

    async def test_connect_clamps_voice_speed_into_the_tts_override(
        self,
        provider: ElevenLabsRealtimeProvider,
        session: VoiceSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _install_fake_sdk(monkeypatch)

        connect_task = asyncio.create_task(
            provider.connect(session, voice="voice-1", provider_config={"speed": 2.0})
        )
        while not _FakeAsyncConversation.instances:
            await asyncio.sleep(0)
        conversation = _FakeAsyncConversation.instances[0]
        await conversation.started.wait()
        await conversation.audio_interface.start(AsyncMock())
        await connect_task

        assert conversation.config is not None
        tts = conversation.config.conversation_config_override["tts"]
        assert tts == {"voice_id": "voice-1", "speed": 1.2}
        await provider.disconnect(session)

    async def test_connect_surfaces_a_background_failure_before_readiness(
        self,
        provider: ElevenLabsRealtimeProvider,
        session: VoiceSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _install_fake_sdk(monkeypatch)
        _FakeAsyncConversation.wait_error = RuntimeError("401 Unauthorized")

        with pytest.raises(RuntimeError, match="401 Unauthorized"):
            await provider.connect(session)

        assert session.state == VoiceSessionState.ENDED
        assert session.id not in provider._sessions

    async def test_end_callback_during_start_does_not_install_orphan_supervisor(
        self,
        provider: ElevenLabsRealtimeProvider,
        session: VoiceSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _install_fake_sdk(monkeypatch)

        async def end_during_start(conversation: _FakeAsyncConversation) -> None:
            await conversation.callback_end_session()

        monkeypatch.setattr(
            _FakeAsyncConversation,
            "start_session",
            end_during_start,
        )

        with pytest.raises(RuntimeError, match="closed by the service"):
            await provider.connect(session)

        assert session.id not in provider._supervisors
        assert session.id not in provider._sessions

    async def test_connect_does_not_reactivate_a_session_that_ends_after_readiness(
        self,
        provider: ElevenLabsRealtimeProvider,
        session: VoiceSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _install_fake_sdk(monkeypatch)

        connect_task = asyncio.create_task(provider.connect(session))
        while not _FakeAsyncConversation.instances:
            await asyncio.sleep(0)
        conversation = _FakeAsyncConversation.instances[0]
        await conversation.started.wait()
        await conversation.audio_interface.start(AsyncMock())

        # Complete teardown in this task before connect() can resume from the
        # readiness future, reproducing the narrow SDK-end/connect race.
        await provider._fail_session(
            session, conversation, "session_ended", "ended during connect"
        )

        with pytest.raises(RuntimeError, match="ended while connecting"):
            await connect_task
        assert session.state == VoiceSessionState.ENDED
        assert session.id not in provider._sessions

    async def test_connect_times_out_and_cleans_up_when_bridge_never_starts(
        self,
        provider: ElevenLabsRealtimeProvider,
        session: VoiceSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _install_fake_sdk(monkeypatch)
        monkeypatch.setattr(
            "roomkit_providers.realtime._compat.elevenlabs.realtime._CONNECT_TIMEOUT", 0.01
        )

        with pytest.raises(TimeoutError, match="was not ready"):
            await provider.connect(session)

        assert session.state == VoiceSessionState.ENDED
        assert session.id not in provider._sessions
        assert session.id not in provider._readiness

    async def test_preconnect_audio_is_bounded_and_fails_the_connection(
        self,
        provider: ElevenLabsRealtimeProvider,
        session: VoiceSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _install_fake_sdk(monkeypatch)
        monkeypatch.setattr(
            "roomkit_providers.realtime._compat.elevenlabs.realtime._PENDING_AUDIO_LIMIT", 3
        )

        connect_task = asyncio.create_task(provider.connect(session))
        while not _FakeAsyncConversation.instances:
            await asyncio.sleep(0)
        await _FakeAsyncConversation.instances[0].started.wait()

        with pytest.raises(RuntimeError, match="pre-connect audio exceeded"):
            await provider.send_audio(session, b"four")
        with pytest.raises(RuntimeError, match="pre-connect audio exceeded"):
            await connect_task

        assert session.state == VoiceSessionState.ENDED
        assert session.id not in provider._sessions


class TestCallbackRegistration:
    def test_on_audio(self, provider: ElevenLabsRealtimeProvider) -> None:
        cb = MagicMock()
        provider.on_audio(cb)
        assert cb in provider._audio_callbacks

    def test_on_transcription(self, provider: ElevenLabsRealtimeProvider) -> None:
        cb = MagicMock()
        provider.on_transcription(cb)
        assert cb in provider._transcription_callbacks

    def test_on_speech_start(self, provider: ElevenLabsRealtimeProvider) -> None:
        cb = MagicMock()
        provider.on_speech_start(cb)
        assert cb in provider._speech_start_callbacks

    def test_on_speech_end(self, provider: ElevenLabsRealtimeProvider) -> None:
        cb = MagicMock()
        provider.on_speech_end(cb)
        assert cb in provider._speech_end_callbacks

    def test_on_tool_call(self, provider: ElevenLabsRealtimeProvider) -> None:
        cb = MagicMock()
        provider.on_tool_call(cb)
        assert cb in provider._tool_call_callbacks

    def test_on_response_start(self, provider: ElevenLabsRealtimeProvider) -> None:
        cb = MagicMock()
        provider.on_response_start(cb)
        assert cb in provider._response_start_callbacks

    def test_on_response_end(self, provider: ElevenLabsRealtimeProvider) -> None:
        cb = MagicMock()
        provider.on_response_end(cb)
        assert cb in provider._response_end_callbacks

    def test_on_error(self, provider: ElevenLabsRealtimeProvider) -> None:
        cb = MagicMock()
        provider.on_error(cb)
        assert cb in provider._error_callbacks


class TestSendAudio:
    async def test_send_audio_calls_input_callback(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        cb = AsyncMock()
        provider._input_callbacks[session.id] = cb

        await provider.send_audio(session, b"\x00\x01\x02")

        cb.assert_awaited_once_with(b"\x00\x01\x02")

    async def test_send_audio_no_callback(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        # Should not raise
        await provider.send_audio(session, b"\x00")


class TestDisconnect:
    async def test_disconnect(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        mock_conversation = AsyncMock()

        provider._sessions[session.id] = session
        provider._conversations[session.id] = mock_conversation
        session.state = VoiceSessionState.ACTIVE

        await provider.disconnect(session)

        assert session.state == VoiceSessionState.ENDED
        mock_conversation.end_session.assert_awaited_once()
        mock_conversation.wait_for_session_end.assert_awaited_once()
        assert session.id not in provider._sessions
        assert session.id not in provider._conversations

    async def test_an_assistant_line_is_asked_for_not_heard_from_the_user(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        """No client event makes the agent speak a text: the line becomes an instruction."""
        mock_conversation = AsyncMock()
        provider._conversations[session.id] = mock_conversation

        await provider.inject_text(session, "Welcome!", role="assistant")

        (text,) = mock_conversation.send_user_message.await_args.args
        assert text.startswith("Say this to the user now") and "“Welcome!”" in text

    async def test_close_disconnects_all(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        mock_conversation = AsyncMock()

        provider._sessions[session.id] = session
        provider._conversations[session.id] = mock_conversation
        session.state = VoiceSessionState.ACTIVE

        await provider.close()

        assert session.state == VoiceSessionState.ENDED

    async def test_close_attempts_every_session_when_one_disconnect_fails(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        other = replace(session, id="test-session-2")
        failed = AsyncMock()
        failed.end_session.side_effect = RuntimeError("close failed")
        healthy = AsyncMock()
        provider._sessions = {session.id: session, other.id: other}
        provider._conversations = {session.id: failed, other.id: healthy}

        with pytest.raises(BaseExceptionGroup, match="Failed to close"):
            await provider.close()

        healthy.end_session.assert_awaited_once()
        assert provider._sessions == {}


class TestAsyncBridgeAudioInterface:
    """Test the _AsyncBridgeAudioInterface that connects SDK to RoomKit."""

    async def test_start_stores_input_callback(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        bridge = _AsyncBridgeAudioInterface(provider, session)

        mock_cb = AsyncMock()
        provider._audio_locks[session.id] = asyncio.Lock()
        provider._pending_audio[session.id] = bytearray()
        provider._readiness[session.id] = asyncio.get_running_loop().create_future()
        await bridge.start(mock_cb)

        assert provider._input_callbacks[session.id] is mock_cb

    async def test_stop_removes_input_callback(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        bridge = _AsyncBridgeAudioInterface(provider, session)

        provider._input_callbacks[session.id] = AsyncMock()
        await bridge.stop()

        assert session.id not in provider._input_callbacks

    async def test_output_fires_audio_callbacks(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        bridge = _AsyncBridgeAudioInterface(provider, session)
        provider._sessions[session.id] = session

        audio_cb = AsyncMock()
        provider.on_audio(audio_cb)

        await bridge.output(b"\x00\x01\x02")

        audio_cb.assert_awaited_once_with(session, b"\x00\x01\x02")

    async def test_output_fires_response_start_once(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        bridge = _AsyncBridgeAudioInterface(provider, session)
        provider._sessions[session.id] = session

        start_cb = AsyncMock()
        provider.on_response_start(start_cb)

        await bridge.output(b"\x00")
        await bridge.output(b"\x01")

        # response_start should fire only once
        assert start_cb.await_count == 1
        assert session.id in provider._responding

    async def test_interrupt_clears_responding(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        bridge = _AsyncBridgeAudioInterface(provider, session)
        provider._responding.add(session.id)

        await bridge.interrupt()

        assert session.id not in provider._responding

    async def test_late_output_after_disconnect_is_dropped(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        bridge = _AsyncBridgeAudioInterface(provider, session)
        audio_cb = AsyncMock()
        provider.on_audio(audio_cb)

        await bridge.output(b"late")

        audio_cb.assert_not_awaited()
        assert session.id not in provider._responding


class TestSDKCallbackHandlers:
    """Test the async callback factories."""

    async def test_agent_response_callback(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        """Agent text opens the turn; it must not close the response.

        ConvAI sends the text before the synthesis, so ending the response
        here would fire ``response_end`` ahead of the first audio chunk.
        """
        provider._responding.add(session.id)

        tx_cb = AsyncMock()
        end_cb = AsyncMock()
        provider.on_transcription(tx_cb)
        provider.on_response_end(end_cb)

        cb = provider._make_agent_response_cb(session)
        await cb("Hello there!")

        tx_cb.assert_awaited_once_with(session, "Hello there!", "assistant", True)
        end_cb.assert_not_awaited()
        assert session.id in provider._responding

    async def test_correction_callback(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        tx_cb = AsyncMock()
        provider.on_transcription(tx_cb)

        cb = provider._make_correction_cb(session)
        await cb("Original", "Corrected")

        tx_cb.assert_awaited_once_with(session, "Corrected", "assistant", True)

    async def test_user_transcript_callback(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        tx_cb = AsyncMock()
        provider.on_transcription(tx_cb)

        end_cb = AsyncMock()
        provider.on_speech_end(end_cb)

        cb = provider._make_user_transcript_cb(session)
        await cb("Hello world")

        tx_cb.assert_awaited_once_with(session, "Hello world", "user", True)
        # User transcript arrival also fires speech_end
        end_cb.assert_awaited_once_with(session)


class TestReconfigure:
    def test_mid_session_reconfigure_is_refused(
        self, provider: ElevenLabsRealtimeProvider
    ) -> None:
        """The base reconfigure reconnects, which on ConvAI is a new conversation."""
        assert provider.supports_mid_session_reconfigure is False


class TestClientToolBridge:
    """Tools reach the agent through the SDK's ClientTools registry."""

    @pytest.fixture(autouse=True)
    def connected(self, provider: ElevenLabsRealtimeProvider, session: VoiceSession) -> None:
        """The session holds its id, as connect() registers it before the
        SDK can call a tool."""
        provider._sessions[session.id] = session

    async def test_a_call_the_sdk_hands_on_after_the_disconnect_reaches_no_session(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        """RMK-2521: the SDK hands on a call its conversation received before
        the session's disconnect. No session is told of it, none books it,
        and the SDK reads an error."""
        heard: list[str] = []
        provider.on_tool_call(lambda _s, call_id, *_: heard.append(call_id))
        handler = provider._make_tool_handler(session, "lookup")
        await provider.disconnect(session)

        with pytest.raises(RuntimeError, match="the voice session ended"):
            await asyncio.wait_for(handler({"tool_call_id": "late"}), 1)

        assert heard == []
        assert not provider._holds_tool_call(session, "late")

    def test_registers_one_handler_per_declared_tool(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        registry = _FakeClientTools()

        provider._register_client_tools(
            registry,
            session,
            [
                {"name": "get_weather", "description": "Weather", "parameters": {}},
                {"name": "get_weather", "description": "Duplicate"},
                {"description": "nameless"},
            ],
        )

        # The SDK refuses a name twice, and a definition without a name has
        # nothing to register under.
        assert list(registry.handlers) == ["get_weather"]
        assert registry.is_async["get_weather"] is True

    def test_no_tools_registers_nothing(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        registry = _FakeClientTools()
        provider._register_client_tools(registry, session, None)
        assert registry.handlers == {}

    async def test_call_reaches_on_tool_call_and_returns_the_submitted_result(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        seen: dict[str, Any] = {}
        tasks: list[asyncio.Task[None]] = []

        def on_tool_call(
            s: VoiceSession, call_id: str, name: str, arguments: dict[str, Any]
        ) -> None:
            seen.update(session=s, call_id=call_id, name=name, arguments=arguments)
            tasks.append(
                asyncio.create_task(provider.submit_tool_result(s, call_id, '{"temp": 22}'))
            )

        provider.on_tool_call(on_tool_call)
        handler = provider._make_tool_handler(session, "get_weather")

        result = await handler({"tool_call_id": "call-1", "city": "Montreal"})

        assert result == '{"temp": 22}'
        assert seen["session"] is session
        assert seen["call_id"] == "call-1"
        assert seen["name"] == "get_weather"
        # tool_call_id is SDK plumbing, not a declared parameter of the tool.
        assert seen["arguments"] == {"city": "Montreal"}
        assert provider._open_tool_calls.get(session.id, {}) == {}
        await asyncio.gather(*tasks)

    async def test_a_call_without_an_id_goes_to_the_channel_and_sends_nothing(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        heard: list[str] = []
        provider.on_tool_call(lambda _s, call_id, *_: heard.append(call_id))
        handler = provider._make_tool_handler(session, "lookup")

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(handler({"tool_call_id": None}), 1)

        assert heard == [""]
        assert provider._open_tool_calls.get(session.id, {}) == {}

    async def test_a_duplicate_inflight_call_goes_to_the_channel_and_sends_nothing(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        heard: list[str] = []
        provider.on_tool_call(lambda _s, call_id, *_: heard.append(call_id))
        handler = provider._make_tool_handler(session, "lookup")
        first = asyncio.create_task(handler({"tool_call_id": "same"}))
        for _ in range(100):
            if provider._holds_tool_call(session, "same"):
                break
            await asyncio.sleep(0)

        # The channel refuses and reports it; the SDK sends nothing for a
        # cancellation, so the id's one result stays the first call's.
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(handler({"tool_call_id": "same"}), 1)
        assert heard == ["same", "same"]

        await provider.submit_tool_result(session, "same", "ok")
        assert await first == "ok"

    async def test_a_finished_call_leaves_a_newer_call_s_future_under_its_id(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        """Once its result went out, the id may name a newer call (RMK-441):
        the first handler's cleanup takes only its own future."""
        provider.on_tool_call(lambda *_: None)
        handler = provider._make_tool_handler(session, "lookup")
        first = asyncio.create_task(handler({"tool_call_id": "c1"}))
        for _ in range(100):
            if provider._holds_tool_call(session, "c1"):
                break
            await asyncio.sleep(0)

        await provider.submit_tool_result(session, "c1", "one")
        # The newer call's future, booked before the first handler resumes.
        newer: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        assert provider._book_tool_call(session, "c1", newer)
        assert await first == "one"

        assert provider._open_tool_calls[session.id].get("c1") is newer

    async def test_a_call_nobody_answers_times_out_as_an_error(
        self, session: VoiceSession
    ) -> None:
        provider = ElevenLabsRealtimeProvider(
            ElevenLabsRealtimeConfig(api_key="k", agent_id="a", tool_timeout_s=0.01)
        )
        provider.on_tool_call(lambda *_: None)
        provider._sessions[session.id] = session
        handler = provider._make_tool_handler(session, "slow")

        # Raising is what the SDK turns into is_error=True; a returned string
        # would reach the agent as a successful call.
        with pytest.raises(RuntimeError, match="did not return within"):
            await handler({"tool_call_id": "call-1"})

        assert provider._open_tool_calls.get(session.id, {}) == {}

    async def test_a_timed_out_call_frees_its_id_before_the_channel_hears(
        self, session: VoiceSession
    ) -> None:
        """A cancellation callback that suspends must find the id free: a call
        the agent issues under it meanwhile is a new call (RFC §12.4)."""
        provider = ElevenLabsRealtimeProvider(
            ElevenLabsRealtimeConfig(api_key="k", agent_id="a", tool_timeout_s=0.01)
        )
        provider.on_tool_call(lambda *_: None)
        provider._sessions[session.id] = session
        held: list[set[str]] = []

        async def cancelled(session: VoiceSession, call_ids: list[str]) -> None:
            held.append(set(provider._open_tool_calls.get(session.id, {})))
            await asyncio.sleep(0)

        provider.on_tool_call_cancelled(cancelled)
        with pytest.raises(RuntimeError, match="did not return within"):
            await provider._make_tool_handler(session, "slow")({"tool_call_id": "call-1"})

        assert held == [set()]

    async def test_by_default_a_call_waits_for_the_channel_to_answer(
        self, session: VoiceSession
    ) -> None:
        provider = ElevenLabsRealtimeProvider(ElevenLabsRealtimeConfig(api_key="k", agent_id="a"))
        provider.on_tool_call(lambda *_: None)
        provider._sessions[session.id] = session
        call = asyncio.ensure_future(
            provider._make_tool_handler(session, "slow")({"tool_call_id": "call-1"})
        )

        await asyncio.sleep(0.05)
        assert not call.done()  # no bound of its own: the channel's applies (RFC §21.6)
        await provider.submit_tool_result(session, "call-1", "late but answered")
        assert await call == "late but answered"

    async def test_result_for_an_unknown_call_is_dropped(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        # A late result from a call that already timed out must not raise.
        await provider.submit_tool_result(session, "gone", "late")

    async def test_disconnect_fails_the_calls_still_in_flight(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        future: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        provider._sessions[session.id] = session
        provider._book_tool_call(session, "call-1", future)

        await provider.disconnect(session)

        assert future.done()
        with pytest.raises(RuntimeError, match="abandoned"):
            future.result()


class TestResponseLifecycle:
    """ConvAI sends no end-of-audio marker, so silence closes the turn."""

    async def test_response_ends_once_the_audio_goes_quiet(self, session: VoiceSession) -> None:
        provider = ElevenLabsRealtimeProvider(
            ElevenLabsRealtimeConfig(api_key="k", agent_id="a", response_idle_ms=20)
        )
        end_cb = AsyncMock()
        provider.on_response_end(end_cb)
        bridge = _AsyncBridgeAudioInterface(provider, session)
        provider._sessions[session.id] = session

        await bridge.output(b"\x00")
        await until(lambda: end_cb.await_count > 0)
        await asyncio.sleep(0.04)  # two idle periods: a second end would be in

        end_cb.assert_awaited_once_with(session)
        assert session.id not in provider._responding

    async def test_a_pending_tool_call_holds_the_turn_open(self, session: VoiceSession) -> None:
        provider = ElevenLabsRealtimeProvider(
            ElevenLabsRealtimeConfig(api_key="k", agent_id="a", response_idle_ms=20)
        )
        end_cb = AsyncMock()
        provider.on_response_end(end_cb)
        bridge = _AsyncBridgeAudioInterface(provider, session)
        provider._sessions[session.id] = session

        await bridge.output(b"\x00")
        future: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        provider._book_tool_call(session, "call-1", future)
        await asyncio.sleep(0.06)  # three idle periods: an unheld turn would have ended

        # The agent resumes speaking on this same turn once it has the result.
        end_cb.assert_not_awaited()

        provider._drop_tool_call(session, "call-1", future)
        await until(lambda: end_cb.await_count > 0)
        await asyncio.sleep(0.04)  # two idle periods: a second end would be in

        end_cb.assert_awaited_once_with(session)

    async def test_interrupted_turn_still_ends(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        end_cb = AsyncMock()
        provider.on_response_end(end_cb)
        bridge = _AsyncBridgeAudioInterface(provider, session)
        provider._sessions[session.id] = session

        await bridge.output(b"\x00")
        await bridge.interrupt()

        end_cb.assert_awaited_once_with(session)
        assert session.id not in provider._responding


class TestSessionSupervision:
    """A session that dies on its own must not look healthy."""

    async def test_connect_failure_inside_the_sdk_task_surfaces(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        err_cb = AsyncMock()
        provider.on_error(err_cb)
        provider._sessions[session.id] = session
        session.state = VoiceSessionState.ACTIVE

        conversation = AsyncMock()
        conversation.wait_for_session_end.side_effect = RuntimeError("401 Unauthorized")
        provider._conversations[session.id] = conversation

        await provider._supervise_session(session, conversation)

        err_cb.assert_awaited_once_with(session, "connection_failed", "401 Unauthorized")
        assert session.state == VoiceSessionState.ENDED
        assert session.id not in provider._sessions

    async def test_service_closed_session_surfaces(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        err_cb = AsyncMock()
        provider.on_error(err_cb)
        provider._sessions[session.id] = session

        await provider._make_end_session_cb(session, lambda: None)()

        err_cb.assert_awaited_once()
        assert err_cb.await_args is not None
        assert err_cb.await_args.args[1] == "session_ended"

    async def test_our_own_disconnect_is_not_an_error(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        """The SDK tells the end of the conversation the disconnect closes."""
        err_cb = AsyncMock()
        provider.on_error(err_cb)
        conversation = AsyncMock()
        conversation.end_session.side_effect = provider._make_end_session_cb(
            session, lambda: conversation
        )
        provider._sessions[session.id] = session
        provider._conversations[session.id] = conversation

        await provider.disconnect(session)

        conversation.end_session.assert_awaited_once()
        err_cb.assert_not_awaited()

    async def test_failure_is_reported_once(
        self, provider: ElevenLabsRealtimeProvider, session: VoiceSession
    ) -> None:
        err_cb = AsyncMock()
        provider.on_error(err_cb)
        provider._sessions[session.id] = session

        await provider._fail_session(session, None, "session_ended", "gone")
        await provider._fail_session(session, None, "connection_failed", "gone again")

        assert err_cb.await_count == 1

    async def test_a_late_end_of_a_replaced_conversation_spares_the_new_one(
        self,
        provider: ElevenLabsRealtimeProvider,
        session: VoiceSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """RMK-2494: the SDK tells the end of the conversation RoomKit closed
        after the session connected again; the new conversation goes on."""
        _install_fake_sdk(monkeypatch)
        errors: list[str] = []
        provider.on_error(lambda s, code, message: errors.append(code))
        first = await _connect_through_the_sdk(provider, session)
        await provider.disconnect(session)
        session.renegotiate()
        second = await _connect_through_the_sdk(provider, session)

        await first.callback_end_session()

        assert errors == []
        assert session.state == VoiceSessionState.ACTIVE and not second.ended.is_set()
        await provider.disconnect(session)

    @pytest.mark.parametrize("same_session", [False, True], ids=["new-session", "same-session"])
    @pytest.mark.parametrize("failing", ["in-start", "before-ready"])
    async def test_a_failed_connect_spares_the_connection_its_error_callback_made(
        self,
        provider: ElevenLabsRealtimeProvider,
        session: VoiceSession,
        monkeypatch: pytest.MonkeyPatch,
        same_session: bool,
        failing: str,
    ) -> None:
        """RMK-2499: the SDK fails the conversation while it connects, and the
        application's error callback connects the session again. The first
        connect's rollback leaves the new connection alone."""
        _install_fake_sdk(monkeypatch)
        new = session if same_session else replace(session)

        async def application_connects_again(s: VoiceSession, code: str, message: str) -> None:
            if same_session:
                s.renegotiate()
            await provider.connect(new)

        provider.on_error(application_connects_again)
        if failing == "in-start":
            start = _FakeAsyncConversation.start_session

            async def start_then_fail(conversation: _FakeAsyncConversation) -> None:
                await start(conversation)
                if conversation is _FakeAsyncConversation.instances[0]:
                    await conversation.callback_end_session()
                    raise ConnectionError("the conversation failed to start")

            monkeypatch.setattr(_FakeAsyncConversation, "start_session", start_then_fail)
        first_connect = asyncio.create_task(provider.connect(session))
        await until(lambda: bool(_FakeAsyncConversation.instances))
        first = _FakeAsyncConversation.instances[0]
        await first.started.wait()
        if failing == "before-ready":
            failing_task = asyncio.create_task(first.callback_end_session())
        await until(lambda: len(_FakeAsyncConversation.instances) == 2)
        second = _FakeAsyncConversation.instances[1]
        await second.started.wait()
        heard = AsyncMock()
        await second.audio_interface.start(heard)
        await until(lambda: new.state == VoiceSessionState.ACTIVE)
        await asyncio.wait([first_connect])
        if failing == "before-ready":
            await failing_task

        assert first_connect.exception() is not None
        await provider.send_audio(new, b"caller audio")
        heard.assert_awaited_once_with(b"caller audio")
        assert not second.ended.is_set()
        await provider.disconnect(new)

    @pytest.mark.parametrize("same_session", [False, True], ids=["new-session", "same-session"])
    @pytest.mark.parametrize("ending", ["lost", "disconnected"])
    async def test_a_teardown_spares_a_newer_connection_of_its_id(
        self,
        provider: ElevenLabsRealtimeProvider,
        session: VoiceSession,
        monkeypatch: pytest.MonkeyPatch,
        same_session: bool,
        ending: str,
    ) -> None:
        """RMK-2494, RMK-2499: while the application hears the response end
        of the conversation lost or disconnected, the session connects again
        under its id. The new conversation keeps its readiness, its audio and
        its supervision."""
        _install_fake_sdk(monkeypatch)
        errors: list[VoiceSession] = []
        provider.on_error(lambda s, code, message: errors.append(s))
        reported, release = asyncio.Event(), asyncio.Event()

        async def application_hears_the_response_end(s: VoiceSession) -> None:
            reported.set()
            await release.wait()

        provider.on_response_end(application_hears_the_response_end)
        connecting = asyncio.create_task(provider.connect(session))
        await until(lambda: bool(_FakeAsyncConversation.instances))
        first = _FakeAsyncConversation.instances[0]
        await first.started.wait()
        await first.audio_interface.start(AsyncMock())
        await connecting
        first_supervisor = provider._supervisors[session.id]
        await first.audio_interface.output(b"agent audio")
        if ending == "lost":
            teardown = asyncio.create_task(first.callback_end_session())
        else:
            teardown = asyncio.create_task(provider.disconnect(session))
        await reported.wait()

        new = session if same_session else replace(session, state=VoiceSessionState.CONNECTING)
        connecting = asyncio.create_task(provider.connect(new))
        await until(lambda: len(_FakeAsyncConversation.instances) == 2)
        second = _FakeAsyncConversation.instances[1]
        await second.started.wait()
        release.set()
        await teardown
        first.ended.set()  # the SDK's task ends after its end callback
        await asyncio.wait([first_supervisor])
        heard = AsyncMock()
        await second.audio_interface.start(heard)
        await asyncio.wait([connecting])

        assert not connecting.cancelled() and connecting.exception() is None
        await provider.send_audio(new, b"caller audio")
        heard.assert_awaited_once_with(b"caller audio")
        second.ended.set()  # the service ends the new conversation
        await until(lambda: new.state == VoiceSessionState.ENDED)
        # Each loss is told once, of its own session; a disconnect is none.
        told_old = ending == "lost" and not same_session
        assert [s is new for s in errors] == ([False, True] if told_old else [True])
