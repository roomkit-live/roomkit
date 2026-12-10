"""Tests for OpenAIRealtimeProvider."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from roomkit import content_logging_enabled, set_content_logging
from roomkit.providers.ai.base import AIImagePart, AITextPart
from roomkit.voice.base import VoiceSession, VoiceSessionState
from tests.private_module import load_private_copy


@pytest.fixture
def content_logging_off():
    original = content_logging_enabled()
    set_content_logging(False)
    yield
    set_content_logging(original)


def _make_session(sid: str = "s1") -> VoiceSession:
    return VoiceSession(
        id=sid,
        room_id="room1",
        participant_id="p1",
        channel_id="ch1",
    )


def _load_provider():
    """Import the provider module with websockets mocked."""
    fake_ws = SimpleNamespace(
        connect=lambda *a, **kw: None,
    )
    mods = {"websockets": fake_ws}
    with patch.dict(sys.modules, mods):
        mod = load_private_copy("roomkit.providers.openai.realtime", mods)
        return mod


def _make_mock_ws() -> AsyncMock:
    """Build a mock WebSocket connection."""
    ws = AsyncMock()
    ws.send = AsyncMock()
    ws.close = AsyncMock()
    return ws


def _make_connected_provider(mod, session: VoiceSession | None = None):
    """Create a provider with a mock WebSocket already connected."""
    provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
    session = session or _make_session()
    ws = _make_mock_ws()
    provider._connections[session.id] = ws
    provider._sessions[session.id] = session
    session.state = VoiceSessionState.ACTIVE
    return provider, ws, session


async def _end_response(provider, session: VoiceSession) -> None:
    await provider._handle_server_event(
        session, {"type": "response.done", "response": {"status": "completed", "usage": {}}}
    )


async def _answer_call_b(provider, session: VoiceSession) -> None:
    await provider.submit_tool_result(session, "call-b", "ok")


class TestOpenAIRealtimeProvider:
    def test_constructor_and_name(self):
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        assert provider.name == "OpenAIRealtimeProvider"

    def test_constructor_with_model_and_base_url(self):
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(
            api_key="sk-test",
            model="gpt-realtime-2.1-mini",
            base_url="wss://custom.api.com/v1/realtime",
        )
        assert provider._model == "gpt-realtime-2.1-mini"
        assert provider._base_url == "wss://custom.api.com/v1/realtime"

    def test_default_model_is_current_generation(self):
        """The default silently aged two generations behind — pin it."""
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        assert provider._model == "gpt-realtime-2.1"

    def test_is_responding_default(self):
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        assert provider.is_responding("unknown-session") is False

    def test_callback_registration(self):
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")

        audio_cb = lambda session, audio: None  # noqa: E731
        transcription_cb = lambda session, text, role, final: None  # noqa: E731
        speech_start_cb = lambda session: None  # noqa: E731
        speech_end_cb = lambda session: None  # noqa: E731
        tool_call_cb = lambda session, cid, name, args: None  # noqa: E731
        response_start_cb = lambda session: None  # noqa: E731
        response_end_cb = lambda session: None  # noqa: E731
        error_cb = lambda session, code, msg: None  # noqa: E731

        provider.on_audio(audio_cb)
        provider.on_transcription(transcription_cb)
        provider.on_speech_start(speech_start_cb)
        provider.on_speech_end(speech_end_cb)
        provider.on_tool_call(tool_call_cb)
        provider.on_response_start(response_start_cb)
        provider.on_response_end(response_end_cb)
        provider.on_error(error_cb)

        assert audio_cb in provider._audio_callbacks
        assert transcription_cb in provider._transcription_callbacks
        assert speech_start_cb in provider._speech_start_callbacks
        assert speech_end_cb in provider._speech_end_callbacks
        assert tool_call_cb in provider._tool_call_callbacks
        assert response_start_cb in provider._response_start_callbacks
        assert response_end_cb in provider._response_end_callbacks
        assert error_cb in provider._error_callbacks

    async def test_disconnect_unknown_session_is_noop(self):
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        session = _make_session("unknown")
        # Should not raise
        await provider.disconnect(session)

    async def test_close_empty_provider(self):
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        # Should not raise when no sessions exist
        await provider.close()

    def test_build_turn_detection_semantic_vad(self):
        mod = _load_provider()
        result = mod.OpenAIRealtimeProvider._build_turn_detection(
            "semantic_vad", {"eagerness": "high"}
        )
        assert result is not None
        assert result["type"] == "semantic_vad"
        assert result["eagerness"] == "high"

    def test_build_turn_detection_server_vad(self):
        mod = _load_provider()
        result = mod.OpenAIRealtimeProvider._build_turn_detection(
            "server_vad", {"threshold": 0.5, "silence_duration_ms": 500}
        )
        assert result is not None
        assert result["type"] == "server_vad"
        assert result["threshold"] == 0.5
        assert result["silence_duration_ms"] == 500

    def test_build_turn_detection_none(self):
        mod = _load_provider()
        result = mod.OpenAIRealtimeProvider._build_turn_detection(None, {})
        assert result is None

    def test_session_config_explicitly_disables_default_vad(self):
        """Omitting turn_detection leaves OpenAI's default server_vad active."""
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")

        config = provider._build_session_config(
            system_prompt=None,
            voice=None,
            tools=None,
            temperature=None,
            input_sample_rate=24000,
            output_sample_rate=24000,
            server_vad=False,
            pc={},
        )

        assert config["audio"]["input"]["turn_detection"] is None

    def test_build_turn_detection_semantic_vad_with_all_options(self):
        mod = _load_provider()
        result = mod.OpenAIRealtimeProvider._build_turn_detection(
            "semantic_vad",
            {
                "eagerness": "low",
                "interrupt_response": True,
                "create_response": False,
            },
        )
        assert result["type"] == "semantic_vad"
        assert result["interrupt_response"] is True
        assert result["create_response"] is False

    def test_build_turn_detection_server_vad_with_all_options(self):
        mod = _load_provider()
        result = mod.OpenAIRealtimeProvider._build_turn_detection(
            "server_vad",
            {
                "threshold": 0.3,
                "silence_duration_ms": 1000,
                "prefix_padding_ms": 200,
                "interrupt_response": False,
                "create_response": True,
            },
        )
        assert result["prefix_padding_ms"] == 200
        assert result["interrupt_response"] is False
        assert result["create_response"] is True

    # ── _build_session_config tools projection ──────────────────

    def test_session_config_strips_unknown_tool_keys(self):
        """Tool dicts carry extra keys (e.g. ``tags`` for cross-lingual Tool
        Search) that the Realtime API rejects as unknown parameters — they
        must not reach ``session.tools``."""
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        tools = [
            {
                "name": "lookup",
                "description": "Look something up",
                "parameters": {"type": "object", "properties": {}},
                "tags": ["search", "recherche"],
            }
        ]
        config = provider._build_session_config(
            system_prompt=None,
            voice=None,
            tools=tools,
            temperature=None,
            input_sample_rate=8000,
            output_sample_rate=8000,
            server_vad=True,
            pc={},
        )
        assert config["tools"] == [
            {
                "type": "function",
                "name": "lookup",
                "description": "Look something up",
                "parameters": {"type": "object", "properties": {}},
            }
        ]

    # ── _build_session_config reasoning effort ───────────────────

    def test_session_config_includes_reasoning_effort(self):
        """``reasoning`` is a session-level sibling of instructions/audio/tools."""
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        config = provider._build_session_config(
            system_prompt=None,
            voice=None,
            tools=None,
            temperature=None,
            input_sample_rate=24000,
            output_sample_rate=24000,
            server_vad=True,
            pc={"reasoning_effort": "low"},
        )
        assert config["reasoning"] == {"effort": "low"}
        assert "reasoning" not in config["audio"]["input"]

    def test_session_config_omits_reasoning_by_default(self):
        """Non-reasoning models must not receive the field at all."""
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        config = provider._build_session_config(
            system_prompt=None,
            voice=None,
            tools=None,
            temperature=None,
            input_sample_rate=24000,
            output_sample_rate=24000,
            server_vad=True,
            pc={},
        )
        assert "reasoning" not in config

    @pytest.mark.parametrize("effort", ["", "extreme", 3])
    def test_session_config_rejects_invalid_reasoning_effort(self, effort):
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        with pytest.raises(ValueError, match="reasoning_effort"):
            provider._build_session_config(
                system_prompt=None,
                voice=None,
                tools=None,
                temperature=None,
                input_sample_rate=24000,
                output_sample_rate=24000,
                server_vad=True,
                pc={"reasoning_effort": effort},
            )

    def test_format_session_tools_defaults_type_and_passes_native(self):
        """Function tools default to ``type: function``; non-function native
        tools (xAI ``web_search``) pass through unchanged."""
        mod = _load_provider()
        result = mod.OpenAIRealtimeProvider(api_key="sk-test")._format_session_tools(
            [
                {"name": "fn", "tags": ["x"]},
                {"type": "web_search", "max_results": 5},
            ]
        )
        assert result == [
            {"type": "function", "name": "fn", "parameters": {"type": "object", "properties": {}}},
            {"type": "web_search", "max_results": 5},
        ]

    # ── connect() ───────────────────────────────────────────────

    async def test_connect_success(self):
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        session = _make_session()

        mock_ws = _make_mock_ws()

        # Make websockets.connect return a coroutine that resolves to mock_ws
        async def fake_connect(*args, **kwargs):
            return mock_ws

        with patch.dict(sys.modules, {"websockets": MagicMock(connect=fake_connect)}):
            await provider.connect(
                session,
                system_prompt="You are helpful.",
                voice="alloy",
                tools=[{"name": "get_weather", "description": "Get weather"}],
                input_sample_rate=24000,
                output_sample_rate=24000,
            )

        assert session.state == VoiceSessionState.ACTIVE
        assert session.provider_session_id == session.id
        assert session.id in provider._connections
        assert session.id in provider._receive_tasks

        # Clean up the task
        provider._receive_tasks[session.id].cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await provider._receive_tasks[session.id]

    async def test_connect_sends_session_update(self):
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        session = _make_session()

        mock_ws = _make_mock_ws()

        async def fake_connect(*args, **kwargs):
            return mock_ws

        with patch.dict(sys.modules, {"websockets": MagicMock(connect=fake_connect)}):
            await provider.connect(
                session,
                system_prompt="Test prompt",
                input_sample_rate=24000,
                output_sample_rate=24000,
            )

        # The first send should be session.update
        sent = json.loads(mock_ws.send.call_args_list[0][0][0])
        assert sent["type"] == "session.update"
        assert sent["session"]["instructions"] == "Test prompt"
        # Audio format must be the GA-accepted PCM @ 24 kHz
        assert sent["session"]["audio"]["input"]["format"] == {
            "type": "audio/pcm",
            "rate": 24000,
        }
        assert sent["session"]["audio"]["output"]["format"] == {
            "type": "audio/pcm",
            "rate": 24000,
        }
        assert provider._output_bytes_per_ms[session.id] == 48.0

        # Clean up
        provider._receive_tasks[session.id].cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await provider._receive_tasks[session.id]

    async def test_connect_temperature_warning(self):
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        session = _make_session()
        mock_ws = _make_mock_ws()

        async def fake_connect(*args, **kwargs):
            return mock_ws

        with patch.dict(sys.modules, {"websockets": MagicMock(connect=fake_connect)}):
            # Should log a warning about temperature being ignored
            await provider.connect(
                session,
                temperature=0.7,
                input_sample_rate=24000,
                output_sample_rate=24000,
            )

        # Clean up
        provider._receive_tasks[session.id].cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await provider._receive_tasks[session.id]

    async def test_connect_g711_pcmu_at_8khz(self):
        """8 kHz input/output must emit audio/pcmu (telephony path)."""
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        session = _make_session()
        mock_ws = _make_mock_ws()

        async def fake_connect(*args, **kwargs):
            return mock_ws

        with patch.dict(sys.modules, {"websockets": MagicMock(connect=fake_connect)}):
            await provider.connect(
                session,
                input_sample_rate=8000,
                output_sample_rate=8000,
            )

        sent = json.loads(mock_ws.send.call_args_list[0][0][0])
        assert sent["session"]["audio"]["input"]["format"] == {"type": "audio/pcmu"}
        assert sent["session"]["audio"]["output"]["format"] == {"type": "audio/pcmu"}
        assert provider._output_bytes_per_ms[session.id] == 8.0

        provider._receive_tasks[session.id].cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await provider._receive_tasks[session.id]

    async def test_connect_g711_pcma_via_codec_config(self):
        """codec='pcma' selects A-law for 8 kHz."""
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        session = _make_session()
        mock_ws = _make_mock_ws()

        async def fake_connect(*args, **kwargs):
            return mock_ws

        with patch.dict(sys.modules, {"websockets": MagicMock(connect=fake_connect)}):
            await provider.connect(
                session,
                input_sample_rate=8000,
                output_sample_rate=8000,
                provider_config={"codec": "pcma"},
            )

        sent = json.loads(mock_ws.send.call_args_list[0][0][0])
        assert sent["session"]["audio"]["input"]["format"] == {"type": "audio/pcma"}
        assert sent["session"]["audio"]["output"]["format"] == {"type": "audio/pcma"}

        provider._receive_tasks[session.id].cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await provider._receive_tasks[session.id]

    async def test_connect_rejects_unsupported_rate(self):
        """16 kHz isn't a valid OpenAI Realtime rate — must raise."""
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        session = _make_session()
        mock_ws = _make_mock_ws()

        async def fake_connect(*args, **kwargs):
            return mock_ws

        with (
            patch.dict(sys.modules, {"websockets": MagicMock(connect=fake_connect)}),
            pytest.raises(ValueError, match="24000 Hz.*8000 Hz"),
        ):
            await provider.connect(
                session,
                input_sample_rate=16000,
                output_sample_rate=24000,
            )

    async def test_connect_send_failure_releases_open_socket(self):
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        session = _make_session()
        ws = _make_mock_ws()
        ws.send.side_effect = OSError("socket died")

        async def fake_connect(*args, **kwargs):
            return ws

        with (
            patch.dict(sys.modules, {"websockets": MagicMock(connect=fake_connect)}),
            pytest.raises(OSError, match="socket died"),
        ):
            await provider.connect(
                session,
                input_sample_rate=24000,
                output_sample_rate=24000,
            )

        assert provider._connections == {}
        assert provider._sessions == {}
        assert session.state == VoiceSessionState.ENDED
        ws.close.assert_awaited_once()

    # ── send_audio() ────────────────────────────────────────────

    async def test_send_audio(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        audio_data = b"\x00\x01\x02\x03"
        await provider.send_audio(session, audio_data)

        ws.send.assert_awaited_once()
        sent = json.loads(ws.send.call_args[0][0])
        assert sent["type"] == "input_audio_buffer.append"
        assert sent["audio"] == base64.b64encode(audio_data).decode("ascii")

    async def test_send_audio_no_connection(self):
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        session = _make_session()
        # Should return without error when no ws connection
        await provider.send_audio(session, b"\x00")

    # ── inject_text() ──────────────────────────────────────────

    async def test_inject_text_user(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        result = await provider.inject_text(session, "Hello, world!")
        assert result.status == "sent"

        assert ws.send.await_count == 2  # conversation.item.create + response.create
        first_msg = json.loads(ws.send.call_args_list[0][0][0])
        assert first_msg["type"] == "conversation.item.create"
        assert first_msg["item"]["role"] == "user"
        assert first_msg["item"]["content"][0]["text"] == "Hello, world!"

        second_msg = json.loads(ws.send.call_args_list[1][0][0])
        assert second_msg["type"] == "response.create"

    async def test_inject_text_system_role(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        await provider.inject_text(session, "System instruction", role="system")

        first_msg = json.loads(ws.send.call_args_list[0][0][0])
        assert first_msg["item"]["role"] == "system"

    async def test_inject_text_unknown_role_defaults_to_user(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        await provider.inject_text(session, "Test", role="tool")

        first_msg = json.loads(ws.send.call_args_list[0][0][0])
        assert first_msg["item"]["role"] == "user"

    async def test_an_assistant_line_is_asked_for_not_heard_from_the_user(self):
        """As a user message the model would answer its own line (RFC §12.4)."""
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        await provider.inject_text(session, "Welcome!", role="assistant")

        item = json.loads(ws.send.call_args_list[0][0][0])["item"]
        assert item["role"] == "system"
        text = item["content"][0]["text"]
        assert text.startswith("Say this to the user now") and "“Welcome!”" in text
        assert json.loads(ws.send.call_args_list[1][0][0])["type"] == "response.create"

    async def test_inject_text_silent(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        await provider.inject_text(session, "Silent context", silent=True)

        # Only conversation.item.create, NO response.create
        assert ws.send.await_count == 1
        sent = json.loads(ws.send.call_args[0][0])
        assert sent["type"] == "conversation.item.create"

    async def test_inject_text_skips_response_when_responding(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        # Mark session as already responding
        provider._responding.add(session.id)

        await provider.inject_text(session, "Additional context")

        # Should send conversation.item.create but NOT response.create
        assert ws.send.await_count == 1
        sent = json.loads(ws.send.call_args[0][0])
        assert sent["type"] == "conversation.item.create"

    async def test_inject_text_no_connection(self):
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        session = _make_session()
        result = await provider.inject_text(session, "No connection")
        assert result.status == "not_sent" and result.retryable

    # ── inject_image() ─────────────────────────────────────────

    async def test_inject_image_sends_data_uri_in_user_item(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        await provider.inject_image(session, b"\x89PNG-bytes", "image/png")

        assert ws.send.await_count == 2  # conversation.item.create + response.create
        item = json.loads(ws.send.call_args_list[0][0][0])["item"]
        # An image item has no other role available on the wire.
        assert item["role"] == "user"
        part = item["content"][0]
        assert part["type"] == "input_image"
        assert part["image_url"] == (
            "data:image/png;base64," + base64.b64encode(b"\x89PNG-bytes").decode("ascii")
        )
        # Unset image_detail must stay off the wire rather than guess a level.
        assert "detail" not in part

    async def test_inject_image_prompt_shares_the_item(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        await provider.inject_image(session, b"jpeg", "image/jpeg", prompt="What is this?")

        content = json.loads(ws.send.call_args_list[0][0][0])["item"]["content"]
        assert [p["type"] for p in content] == ["input_text", "input_image"]
        assert content[0]["text"] == "What is this?"

    async def test_inject_image_detail_from_provider_config(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)
        provider._provider_configs[session.id] = {"image_detail": "low"}

        await provider.inject_image(session, b"png", "image/png")

        part = json.loads(ws.send.call_args_list[0][0][0])["item"]["content"][0]
        assert part["detail"] == "low"

    async def test_inject_image_silent(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        await provider.inject_image(session, b"png", "image/png", silent=True)

        assert ws.send.await_count == 1
        assert json.loads(ws.send.call_args[0][0])["type"] == "conversation.item.create"

    async def test_inject_image_skips_response_when_responding(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)
        provider._responding.add(session.id)

        await provider.inject_image(session, b"png", "image/png")

        assert ws.send.await_count == 1

    async def test_inject_image_rejects_unsupported_mime(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        with pytest.raises(ValueError, match="PNG and JPEG"):
            await provider.inject_image(session, b"webp", "image/webp")

        ws.send.assert_not_awaited()

    async def test_inject_image_rejects_empty_data_and_invalid_detail(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        with pytest.raises(ValueError, match="must not be empty"):
            await provider.inject_image(session, b"", "image/png")

        provider._provider_configs[session.id] = {"image_detail": "ultra"}
        with pytest.raises(ValueError, match="image_detail"):
            await provider.inject_image(session, b"png", "image/png")

        ws.send.assert_not_awaited()

    async def test_inject_image_no_connection(self):
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        session = _make_session()
        # Same contract as inject_text: a dead session is a no-op.
        await provider.inject_image(session, b"png", "image/png")

    # ── submit_tool_result() ────────────────────────────────────

    async def test_submit_tool_result(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)
        await provider._handle_server_event(
            session,
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "call_id": "call-123",
                    "name": "get_weather",
                    "arguments": "{}",
                    "status": "completed",
                },
            },
        )
        await provider._handle_server_event(
            session, {"type": "response.done", "response": {"status": "completed", "usage": {}}}
        )
        ws.send.reset_mock()

        await provider.submit_tool_result(session, "call-123", '{"temperature": 72}')

        assert ws.send.await_count == 2
        first_msg = json.loads(ws.send.call_args_list[0][0][0])
        assert first_msg["type"] == "conversation.item.create"
        assert first_msg["item"]["type"] == "function_call_output"
        assert first_msg["item"]["call_id"] == "call-123"
        assert first_msg["item"]["output"] == '{"temperature": 72}'

        second_msg = json.loads(ws.send.call_args_list[1][0][0])
        assert second_msg["type"] == "response.create"

    async def _issue_call(self, provider, session, call_id: str, *, end: bool = True) -> None:
        await provider._handle_server_event(
            session,
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": "look",
                    "arguments": "{}",
                    "status": "completed",
                },
            },
        )
        if end:
            await _end_response(provider, session)

    async def test_a_result_s_images_follow_its_output_before_the_response(self):
        """A function output takes a string only: the text goes there, its
        images in a user message after it, and only then the response, so the
        model answers with the images in front of it (RFC §12.4)."""
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)
        assert provider.supports_tool_result_images
        await self._issue_call(provider, session, "call-1")
        ws.send.reset_mock()

        png = base64.b64encode(b"\x89PNG...").decode("ascii")
        await provider.submit_tool_parts(
            session,
            "call-1",
            [
                AITextPart(text="the screen"),
                AIImagePart(url=f"data:image/png;base64,{png}", mime_type="image/png"),
            ],
        )

        sent = [json.loads(c[0][0]) for c in ws.send.call_args_list]
        assert [m["type"] for m in sent] == [
            "conversation.item.create",
            "conversation.item.create",
            "response.create",
        ]
        assert sent[0]["item"] == {
            "type": "function_call_output",
            "call_id": "call-1",
            "output": "the screen\n[image]",
        }
        message = sent[1]["item"]
        assert (message["type"], message["role"]) == ("message", "user")
        assert message["content"][1:] == [
            {"type": "input_image", "image_url": f"data:image/png;base64,{png}"}
        ]

    @pytest.mark.parametrize(
        ("before", "meanwhile", "wire"),
        [
            pytest.param(
                _end_response,
                _answer_call_b,
                ["function_call_output", "function_call_output", "message", "response.create"],
                id="another-result-lands",
            ),
            pytest.param(
                _answer_call_b,
                _end_response,
                ["function_call_output", "message", "response.create"],
                id="the-response-ends",
            ),
        ],
    )
    async def test_the_response_waits_for_images_whose_output_send_yields(
        self, before, meanwhile, wire: list[str]
    ):
        """The output's send yields (a socket under backpressure): another
        call's result, or the response's end, read meanwhile must not ask the
        model to answer before the images are in (RFC §12.4)."""
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)
        await self._issue_call(provider, session, "call-a", end=False)
        await self._issue_call(provider, session, "call-b", end=False)
        await before(provider, session)
        sent: list[str] = []

        async def send(payload: str) -> None:
            event = json.loads(payload)
            item = event.get("item", {})
            sent.append(item.get("type", event["type"]))
            if item.get("call_id") == "call-a":
                await meanwhile(provider, session)

        ws.send.side_effect = send
        png = base64.b64encode(b"\x89PNG...").decode("ascii")
        await provider.submit_tool_parts(
            session,
            "call-a",
            [AITextPart(text="the screen"), AIImagePart(url=f"data:image/png;base64,{png}")],
        )

        assert sent == wire

    async def test_an_image_the_api_cannot_read_stays_its_mark(self, caplog):
        """PNG and JPEG data URIs only: anything else is left as the mark the
        output already holds, rather than a message the API refuses."""
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)
        await self._issue_call(provider, session, "call-1")
        ws.send.reset_mock()

        with caplog.at_level("WARNING"):
            await provider.submit_tool_parts(
                session,
                "call-1",
                [
                    AITextPart(text="the screen"),
                    AIImagePart(url="https://example.com/a.webp", mime_type="image/webp"),
                ],
            )

        sent = [json.loads(c[0][0]) for c in ws.send.call_args_list]
        assert [m["type"] for m in sent] == ["conversation.item.create", "response.create"]
        assert sent[0]["item"]["output"] == "the screen\n[image]"
        assert "[image] mark" in caplog.text

    async def test_parts_for_a_call_never_issued_send_nothing(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        await provider.submit_tool_parts(
            session, "nobody", [AIImagePart(url="data:image/png;base64,AAAA")]
        )

        ws.send.assert_not_awaited()

    @pytest.mark.parametrize(
        ("model", "reads"),
        [("gpt-realtime-2.1", True), ("gpt-realtime-2.1-mini", True), ("gpt-realtime-1.5", False)],
    )
    def test_only_a_model_that_reads_images_takes_a_result_s(self, model: str, reads: bool):
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test", model=model)
        assert provider.supports_tool_result_images is reads

    async def test_a_result_for_a_call_never_issued_is_dropped(self):
        """Nothing goes out for an id the provider never issued or already
        abandoned, as on every realtime provider (RFC §12.4)."""
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        await provider.submit_tool_result(session, "never-issued", '{"temperature": 72}')
        await provider.submit_tool_error(session, "never-issued", '{"error": "no"}')

        ws.send.assert_not_awaited()

    async def test_submit_tool_result_no_connection(self):
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        session = _make_session()
        await provider.submit_tool_result(session, "call-1", "result")

    # ── interrupt() ─────────────────────────────────────────────

    async def test_interrupt(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        await provider.interrupt(session)

        ws.send.assert_awaited_once()
        sent = json.loads(ws.send.call_args[0][0])
        assert sent["type"] == "response.cancel"

    async def test_interrupt_no_connection(self):
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        session = _make_session()
        await provider.interrupt(session)

    async def test_truncate_audio_uses_latest_item_and_caps_played_duration(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)
        provider._output_bytes_per_ms[session.id] = 48.0  # 24 kHz PCM16 mono
        raw_audio = b"\x01\x00" * 24_000  # 1 second

        await provider._handle_server_event(
            session,
            {
                "type": "response.output_audio.delta",
                "item_id": "item-audio-1",
                "content_index": 2,
                "delta": base64.b64encode(raw_audio).decode("ascii"),
            },
        )
        await provider.truncate_audio(session, 1_250)

        sent = json.loads(ws.send.call_args[0][0])
        assert sent == {
            "type": "conversation.item.truncate",
            "item_id": "item-audio-1",
            "content_index": 2,
            "audio_end_ms": 1_000,
        }

    async def test_truncate_audio_without_output_item_is_noop(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)
        provider._output_bytes_per_ms[session.id] = 48.0

        await provider.truncate_audio(session, 500)

        ws.send.assert_not_awaited()

    async def test_failed_truncation_can_be_retried(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)
        provider._output_bytes_per_ms[session.id] = 48.0
        await provider._handle_server_event(
            session,
            {
                "type": "response.output_audio.delta",
                "item_id": "item-audio-1",
                "content_index": 0,
                "delta": base64.b64encode(b"\x00" * 4_800).decode("ascii"),
            },
        )
        ws.send.side_effect = OSError("socket died")

        with pytest.raises(OSError, match="socket died"):
            await provider.truncate_audio(session, 50)

        assert provider._output_audio[session.id].truncated_at_ms is None

    # ── send_event() ────────────────────────────────────────────

    async def test_send_event(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        custom_event = {"type": "custom.event", "data": "test"}
        await provider.send_event(session, custom_event)

        ws.send.assert_awaited_once()
        sent = json.loads(ws.send.call_args[0][0])
        assert sent["type"] == "custom.event"

    async def test_send_event_no_connection(self):
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        session = _make_session()
        await provider.send_event(session, {"type": "test"})

    # ── disconnect() ────────────────────────────────────────────

    async def test_disconnect_cleans_up(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        # Add a receive task
        async def dummy():
            await asyncio.sleep(100)

        provider._receive_tasks[session.id] = asyncio.create_task(dummy())
        provider._responding.add(session.id)

        await provider.disconnect(session)

        assert session.id not in provider._connections
        assert session.id not in provider._sessions
        assert session.id not in provider._receive_tasks
        assert session.id not in provider._responding
        assert session.state == VoiceSessionState.ENDED

    # ── close() ─────────────────────────────────────────────────

    async def test_close_disconnects_all_sessions(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        await provider.close()
        assert len(provider._sessions) == 0
        assert session.state == VoiceSessionState.ENDED

    # ── _handle_server_event() ──────────────────────────────────

    async def test_handle_speech_started(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)

        started = []
        provider.on_speech_start(lambda s: started.append(s.id))

        await provider._handle_server_event(session, {"type": "input_audio_buffer.speech_started"})
        assert started == [session.id]

    async def test_handle_speech_stopped(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)

        stopped = []
        provider.on_speech_end(lambda s: stopped.append(s.id))

        await provider._handle_server_event(session, {"type": "input_audio_buffer.speech_stopped"})
        assert stopped == [session.id]

    async def test_handle_audio_delta(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)

        received_audio = []
        provider.on_audio(lambda s, audio: received_audio.append(audio))

        raw_audio = b"\x00\x01\x02"
        encoded = base64.b64encode(raw_audio).decode("ascii")

        await provider._handle_server_event(
            session, {"type": "response.output_audio.delta", "delta": encoded}
        )
        assert len(received_audio) == 1
        assert received_audio[0] == raw_audio

    async def test_handle_audio_delta_empty(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)

        received_audio = []
        provider.on_audio(lambda s, audio: received_audio.append(audio))

        await provider._handle_server_event(
            session, {"type": "response.output_audio.delta", "delta": ""}
        )
        assert received_audio == []

    async def test_handle_assistant_transcription_delta(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)

        transcriptions = []
        provider.on_transcription(
            lambda s, text, role, final: transcriptions.append((text, role, final))
        )

        await provider._handle_server_event(
            session,
            {"type": "response.output_audio_transcript.delta", "delta": "Hello"},
        )
        assert transcriptions == [("Hello", "assistant", False)]

    @pytest.mark.usefixtures("content_logging_off")
    async def test_handle_user_transcription_completed(self, caplog: pytest.LogCaptureFixture):
        """The transcript reaches the callback; with content logging off, the
        DEBUG dump of the server event holds its length, not its words
        (RMK-2589)."""
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)

        transcriptions = []
        provider.on_transcription(
            lambda s, text, role, final: transcriptions.append((text, role, final))
        )

        with caplog.at_level(logging.DEBUG, logger="roomkit"):
            await provider._handle_server_event(
                session,
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "transcript": "What is the weather in Zanzibar?",
                },
            )
        assert transcriptions == [("What is the weather in Zanzibar?", "user", True)]
        assert "Zanzibar" not in caplog.text
        assert any(
            "conversation.item.input_audio_transcription.completed <redacted:" in r.getMessage()
            for r in caplog.records
        ), caplog.text

    async def test_handle_assistant_transcription_done(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)

        transcriptions = []
        provider.on_transcription(
            lambda s, text, role, final: transcriptions.append((text, role, final))
        )

        await provider._handle_server_event(
            session,
            {
                "type": "response.output_audio_transcript.done",
                "transcript": "The weather is sunny.",
            },
        )
        assert transcriptions == [("The weather is sunny.", "assistant", True)]

    async def test_handle_function_call_done(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)

        tool_calls = []
        provider.on_tool_call(lambda s, cid, name, args: tool_calls.append((cid, name, args)))

        await provider._handle_server_event(
            session,
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "call_id": "call-1",
                    "name": "get_weather",
                    "arguments": '{"city": "NYC"}',
                    "status": "completed",
                },
            },
        )
        assert tool_calls == [("call-1", "get_weather", {"city": "NYC"})]

    async def test_handle_function_call_invalid_json(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)

        tool_calls = []
        provider.on_tool_call(lambda s, cid, name, args: tool_calls.append((cid, name, args)))

        await provider._handle_server_event(
            session,
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "call_id": "call-2",
                    "name": "broken_tool",
                    "arguments": "not-json",
                    "status": "completed",
                },
            },
        )
        # The model's text, which the channel refuses (RFC §12.4).
        assert len(tool_calls) == 1
        assert tool_calls[0][2] == "not-json"

    async def test_handle_response_created(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)

        starts = []
        provider.on_response_start(lambda s: starts.append(s.id))

        await provider._handle_server_event(session, {"type": "response.created"})

        assert session.id in provider._responding
        assert starts == [session.id]

    async def test_handle_response_done_success(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)

        ends = []
        provider.on_response_end(lambda s: ends.append(s.id))
        provider._responding.add(session.id)

        await provider._handle_server_event(
            session,
            {
                "type": "response.done",
                "response": {"status": "completed", "usage": {}},
            },
        )

        assert session.id not in provider._responding
        assert ends == [session.id]

    async def test_handle_response_done_with_usage(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)

        provider._responding.add(session.id)

        await provider._handle_server_event(
            session,
            {
                "type": "response.done",
                "response": {
                    "status": "completed",
                    "usage": {
                        "input_tokens": 100,
                        "output_tokens": 50,
                        "input_token_details": {"cached_tokens": 20},
                        "output_token_details": {"text_tokens": 30},
                    },
                },
            },
        )
        assert session.id not in provider._responding

    async def test_handle_response_done_failed(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)

        errors = []
        provider.on_error(lambda s, code, msg: errors.append((code, msg)))
        provider._responding.add(session.id)

        await provider._handle_server_event(
            session,
            {
                "type": "response.done",
                "response": {
                    "status": "failed",
                    "status_details": {
                        "error": {
                            "type": "server_error",
                            "code": "500",
                            "message": "Internal error",
                        }
                    },
                },
            },
        )
        assert len(errors) == 1
        assert errors[0] == ("500", "Internal error")

    async def test_handle_session_created(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)
        # Should not raise
        await provider._handle_server_event(
            session,
            {
                "type": "session.created",
                "session": {"audio": {"input": {"turn_detection": {"type": "semantic_vad"}}}},
            },
        )

    async def test_handle_session_updated(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)
        await provider._handle_server_event(
            session,
            {
                "type": "session.updated",
                "session": {"audio": {"input": {"turn_detection": {"type": "server_vad"}}}},
            },
        )

    async def test_handle_audio_buffer_committed(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)
        await provider._handle_server_event(session, {"type": "input_audio_buffer.committed"})

    async def test_handle_error_event(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)

        errors = []
        provider.on_error(lambda s, code, msg: errors.append((code, msg)))

        await provider._handle_server_event(
            session,
            {
                "type": "error",
                "error": {"code": "rate_limit", "message": "Too many requests"},
            },
        )
        assert errors == [("rate_limit", "Too many requests")]

    async def test_handle_unknown_event(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)
        # Unknown events should not raise
        await provider._handle_server_event(session, {"type": "some.unknown.event"})

    # ── _receive_loop() ─────────────────────────────────────────

    async def test_receive_loop_processes_messages(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        speech_starts = []
        provider.on_speech_start(lambda s: speech_starts.append(s.id))

        # Simulate ws yielding messages via async iteration
        messages = [
            json.dumps({"type": "input_audio_buffer.speech_started"}),
            json.dumps({"type": "input_audio_buffer.speech_stopped"}),
        ]

        async def fake_iter():
            for m in messages:
                yield m

        ws.__aiter__ = lambda self: fake_iter()

        await provider._receive_loop(session)
        assert len(speech_starts) == 1

    async def test_receive_loop_handles_invalid_json(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        async def fake_iter():
            yield "not-valid-json"
            yield json.dumps({"type": "input_audio_buffer.speech_started"})

        ws.__aiter__ = lambda self: fake_iter()

        # Should not raise; invalid JSON is logged and skipped
        await provider._receive_loop(session)

    async def test_receive_loop_handles_connection_closed(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)

        errors = []
        provider.on_error(lambda s, code, msg: errors.append((code, msg)))

        async def fake_iter():
            raise ConnectionError("WebSocket closed")
            yield  # make it a generator  # pragma: no cover

        ws.__aiter__ = lambda self: fake_iter()

        await provider._receive_loop(session)
        assert session.state == VoiceSessionState.ENDED
        assert len(errors) == 1
        assert session.id not in provider._connections
        assert session.id not in provider._sessions
        ws.close.assert_awaited_once()

    async def test_receive_loop_clean_peer_close_is_also_an_error(self):
        mod = _load_provider()
        provider, ws, session = _make_connected_provider(mod)
        errors = []
        provider.on_error(lambda s, code, msg: errors.append((code, msg)))

        async def fake_iter():
            if False:
                yield "unreachable"

        ws.__aiter__ = lambda self: fake_iter()

        await provider._receive_loop(session)

        assert session.state == VoiceSessionState.ENDED
        assert errors == [
            ("connection_closed", f"WebSocket closed unexpectedly for session {session.id}")
        ]
        assert session.id not in provider._connections
        ws.close.assert_awaited_once()

    async def test_receive_loop_no_ws(self):
        mod = _load_provider()
        provider = mod.OpenAIRealtimeProvider(api_key="sk-test")
        session = _make_session()
        # No ws registered — should return immediately
        await provider._receive_loop(session)

    # ── Callback error handling ─────────────────────────────────

    async def test_callback_exception_is_caught(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)

        def bad_cb(s):
            raise ValueError("Callback error")

        provider.on_speech_start(bad_cb)

        # Should not raise
        await provider._handle_server_event(session, {"type": "input_audio_buffer.speech_started"})

    async def test_audio_callback_exception_is_caught(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)

        def bad_cb(s, audio):
            raise ValueError("Audio callback error")

        provider.on_audio(bad_cb)

        raw = base64.b64encode(b"\x00").decode()
        await provider._handle_server_event(
            session, {"type": "response.output_audio.delta", "delta": raw}
        )

    async def test_transcription_callback_exception_is_caught(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)

        def bad_cb(s, text, role, final):
            raise ValueError("Transcription callback error")

        provider.on_transcription(bad_cb)

        await provider._handle_server_event(
            session,
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "transcript": "test",
            },
        )

    async def test_tool_call_callback_exception_is_caught(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)

        def bad_cb(s, cid, name, args):
            raise ValueError("Tool callback error")

        provider.on_tool_call(bad_cb)

        await provider._handle_server_event(
            session,
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "fn",
                    "arguments": "{}",
                    "status": "completed",
                },
            },
        )

    async def test_error_callback_exception_is_caught(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)

        def bad_cb(s, code, msg):
            raise ValueError("Error callback error")

        provider.on_error(bad_cb)

        await provider._handle_server_event(
            session,
            {"type": "error", "error": {"code": "test", "message": "test"}},
        )

    # ── Async callback support ──────────────────────────────────

    async def test_async_callbacks_are_awaited(self):
        mod = _load_provider()
        provider, _, session = _make_connected_provider(mod)

        called = []

        async def async_cb(s):
            called.append("async")

        provider.on_speech_start(async_cb)

        await provider._handle_server_event(session, {"type": "input_audio_buffer.speech_started"})
        assert called == ["async"]
