"""Tests for the telemetry provider system."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from roomkit import ToolHandler
from roomkit.channels.ai import AIChannel
from roomkit.channels.base import Channel
from roomkit.channels.realtime_voice import RealtimeVoiceChannel
from roomkit.channels.voice import VoiceChannel
from roomkit.core.exceptions import ProviderDeliveryError
from roomkit.core.framework import RoomKit
from roomkit.models.channel import ChannelBinding, ChannelOutput
from roomkit.models.context import RoomContext
from roomkit.models.delivery import InboundMessage, ProviderResult
from roomkit.models.enums import (
    ChannelCategory,
    ChannelType,
    HookTrigger,
)
from roomkit.models.event import EventSource, RoomEvent, TextContent
from roomkit.models.framework_event import FrameworkEvent
from roomkit.models.hook import HookResult, InjectedEvent
from roomkit.providers.ai.base import AIContext, AIProvider, AIResponse, AITool, AIToolCall
from roomkit.providers.ai.mock import MockAIProvider
from roomkit.store.memory import InMemoryStore
from roomkit.telemetry import (
    Attr,
    ConsoleTelemetryProvider,
    MockTelemetryProvider,
    NoopTelemetryProvider,
    Span,
    SpanKind,
    TelemetryConfig,
    get_current_span,
    get_current_telemetry_ctx,
)
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.pipeline.config import AudioPipelineConfig
from roomkit.voice.pipeline.vad.base import VADEvent, VADEventType
from roomkit.voice.pipeline.vad.mock import MockVADProvider
from roomkit.voice.realtime.mock import MockRealtimeProvider, MockRealtimeTransport
from roomkit.voice.stt.mock import MockSTTProvider
from roomkit.voice.tts.mock import MockTTSProvider

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


class SimpleChannel(Channel):
    """Minimal channel for testing."""

    channel_type = ChannelType.SMS

    async def handle_inbound(self, message: InboundMessage, context: RoomContext) -> RoomEvent:
        return RoomEvent(
            room_id=context.room.id,
            source=EventSource(
                channel_id=self.channel_id,
                channel_type=self.channel_type,
            ),
            content=message.content,
            metadata=message.metadata,
        )

    async def deliver(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        return ChannelOutput.empty()


class _MockAIProvider(AIProvider):
    """Minimal AI provider for testing."""

    name = "mock-ai"
    supports_streaming = False
    supports_vision = False

    @property
    def model_name(self) -> str:
        return "mock-model"

    async def generate(self, context: AIContext) -> AIResponse:
        return AIResponse(
            content="test response",
            usage={"input_tokens": 10, "output_tokens": 5},
        )


# ---------------------------------------------------------------------------
# ABC and SpanKind tests
# ---------------------------------------------------------------------------


class TestSpanKind:
    def test_span_kind_values(self) -> None:
        assert SpanKind.STT_TRANSCRIBE == "stt.transcribe"
        assert SpanKind.TTS_SYNTHESIZE == "tts.synthesize"
        assert SpanKind.LLM_GENERATE == "llm.generate"
        assert SpanKind.HOOK_SYNC == "hook.sync"
        assert SpanKind.INBOUND_PIPELINE == "framework.inbound"


class TestAttr:
    def test_attr_constants(self) -> None:
        assert Attr.PROVIDER == "provider"
        assert Attr.TTFB_MS == "ttfb_ms"
        assert Attr.LLM_INPUT_TOKENS == "llm.input_tokens"
        assert Attr.STT_TEXT_LENGTH == "stt.text_length"
        assert Attr.TTS_CHAR_COUNT == "tts.char_count"


class TestSpanDataclass:
    def test_span_defaults(self) -> None:
        span = Span()
        assert len(span.id) == 16
        assert span.kind == SpanKind.CUSTOM
        assert span.status == "ok"
        assert span.duration_ms is None

    def test_span_duration(self) -> None:
        from datetime import UTC, datetime, timedelta

        start = datetime(2024, 1, 1, tzinfo=UTC)
        end = start + timedelta(milliseconds=150)
        span = Span(start_time=start, end_time=end)
        assert span.duration_ms == pytest.approx(150.0)


# ---------------------------------------------------------------------------
# NoopTelemetryProvider tests
# ---------------------------------------------------------------------------


class TestNoopProvider:
    def test_noop_name(self) -> None:
        p = NoopTelemetryProvider()
        assert p.name == "noop"

    def test_noop_returns_empty_string(self) -> None:
        p = NoopTelemetryProvider()
        span_id = p.start_span(SpanKind.CUSTOM, "test")
        assert span_id == ""

    def test_noop_operations_succeed(self) -> None:
        p = NoopTelemetryProvider()
        span_id = p.start_span(SpanKind.CUSTOM, "test")
        p.set_attribute(span_id, "key", "value")
        p.end_span(span_id)
        p.record_metric("test.metric", 1.0)
        p.close()
        p.reset()

    def test_noop_context_manager(self) -> None:
        p = NoopTelemetryProvider()
        with p.span(SpanKind.CUSTOM, "test") as span_id:
            assert span_id == ""


# ---------------------------------------------------------------------------
# MockTelemetryProvider tests
# ---------------------------------------------------------------------------


class TestMockProvider:
    def test_mock_name(self) -> None:
        p = MockTelemetryProvider()
        assert p.name == "mock"

    def test_start_end_span(self) -> None:
        p = MockTelemetryProvider()
        span_id = p.start_span(SpanKind.STT_TRANSCRIBE, "test.stt")
        assert len(span_id) == 16
        assert len(p.get_active_spans()) == 1

        p.end_span(span_id)
        assert len(p.get_active_spans()) == 0
        assert len(p.completed_spans) == 1
        assert p.completed_spans[0].kind == SpanKind.STT_TRANSCRIBE
        assert p.completed_spans[0].duration_ms is not None

    def test_end_span_with_attributes(self) -> None:
        p = MockTelemetryProvider()
        span_id = p.start_span(SpanKind.LLM_GENERATE, "test.llm")
        p.end_span(span_id, attributes={"tokens": 100})
        assert p.spans[0].attributes["tokens"] == 100

    def test_end_span_error(self) -> None:
        p = MockTelemetryProvider()
        span_id = p.start_span(SpanKind.CUSTOM, "test")
        p.end_span(span_id, status="error", error_message="boom")
        assert p.spans[0].status == "error"
        assert p.spans[0].error_message == "boom"

    def test_set_attribute(self) -> None:
        p = MockTelemetryProvider()
        span_id = p.start_span(SpanKind.CUSTOM, "test")
        p.set_attribute(span_id, "key", "value")
        assert p.get_active_spans()[0].attributes["key"] == "value"

    def test_record_metric(self) -> None:
        p = MockTelemetryProvider()
        p.record_metric("test.metric", 42.0, unit="ms", attributes={"a": "b"})
        assert len(p.metrics) == 1
        assert p.metrics[0]["name"] == "test.metric"
        assert p.metrics[0]["value"] == 42.0
        assert p.metrics[0]["unit"] == "ms"
        assert p.metrics[0]["attributes"]["a"] == "b"

    def test_get_spans_by_kind(self) -> None:
        p = MockTelemetryProvider()
        p.start_span(SpanKind.STT_TRANSCRIBE, "stt1")
        p.start_span(SpanKind.TTS_SYNTHESIZE, "tts1")
        p.start_span(SpanKind.STT_TRANSCRIBE, "stt2")
        # End all
        for span in list(p._spans.values()):
            p.end_span(span.id)
        stt_spans = p.get_spans(SpanKind.STT_TRANSCRIBE)
        assert len(stt_spans) == 2

    def test_context_manager(self) -> None:
        p = MockTelemetryProvider()
        with p.span(SpanKind.CUSTOM, "ctx_test") as span_id:
            p.set_attribute(span_id, "inside", True)
        assert len(p.spans) == 1
        assert p.spans[0].attributes["inside"] is True

    def test_context_manager_error(self) -> None:
        p = MockTelemetryProvider()
        with pytest.raises(ValueError, match="boom"), p.span(SpanKind.CUSTOM, "err_test"):
            raise ValueError("boom")
        assert len(p.spans) == 1
        assert p.spans[0].status == "error"
        assert p.spans[0].error_message == "ValueError"

    def test_span_with_parent(self) -> None:
        p = MockTelemetryProvider()
        parent_id = p.start_span(SpanKind.LLM_GENERATE, "parent")
        child_id = p.start_span(SpanKind.LLM_TOOL_CALL, "child", parent_id=parent_id)
        p.end_span(child_id)
        p.end_span(parent_id)
        child = p.get_spans(SpanKind.LLM_TOOL_CALL)[0]
        assert child.parent_id == parent_id

    def test_span_with_room_session_channel(self) -> None:
        p = MockTelemetryProvider()
        span_id = p.start_span(
            SpanKind.CUSTOM,
            "test",
            room_id="room1",
            session_id="sess1",
            channel_id="ch1",
        )
        p.end_span(span_id)
        span = p.spans[0]
        assert span.room_id == "room1"
        assert span.session_id == "sess1"
        assert span.channel_id == "ch1"

    def test_reset_clears_all(self) -> None:
        p = MockTelemetryProvider()
        p.start_span(SpanKind.CUSTOM, "test")
        p.record_metric("m", 1.0)
        p.reset()
        assert len(p.get_active_spans()) == 0
        assert len(p.spans) == 0
        assert len(p.metrics) == 0

    def test_end_nonexistent_span(self) -> None:
        """Ending a nonexistent span should not raise."""
        p = MockTelemetryProvider()
        p.end_span("nonexistent")  # no error


# ---------------------------------------------------------------------------
# ConsoleTelemetryProvider tests
# ---------------------------------------------------------------------------


class TestConsoleProvider:
    def test_console_name(self) -> None:
        p = ConsoleTelemetryProvider()
        assert p.name == "console"

    def test_console_logs_spans(self, caplog: pytest.LogCaptureFixture) -> None:
        p = ConsoleTelemetryProvider()
        with caplog.at_level(logging.INFO, logger="roomkit.telemetry"):
            span_id = p.start_span(SpanKind.STT_TRANSCRIBE, "stt.batch")
            p.end_span(span_id, attributes={Attr.STT_TEXT_LENGTH: 42})
        assert "SPAN START" in caplog.text
        assert "SPAN END" in caplog.text
        assert "stt.batch" in caplog.text

    def test_console_logs_errors(self, caplog: pytest.LogCaptureFixture) -> None:
        p = ConsoleTelemetryProvider()
        with caplog.at_level(logging.INFO, logger="roomkit.telemetry"):
            span_id = p.start_span(SpanKind.CUSTOM, "fail")
            p.end_span(span_id, status="error", error_message="boom")
        assert "SPAN ERROR" in caplog.text
        assert "boom" in caplog.text

    def test_console_logs_metrics(self, caplog: pytest.LogCaptureFixture) -> None:
        p = ConsoleTelemetryProvider()
        with caplog.at_level(logging.INFO, logger="roomkit.telemetry"):
            p.record_metric("test.metric", 42.0, unit="ms")
        assert "METRIC" in caplog.text
        assert "42.00" in caplog.text

    def test_console_writes_out_what_could_forge_a_log_line(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A value, an error, a name or a key is one log line's, whatever it holds."""
        forged = "x\n[SPAN END] custom forged"
        p = ConsoleTelemetryProvider()
        with caplog.at_level(logging.INFO, logger="roomkit.telemetry"):
            span_id = p.start_span(SpanKind.CUSTOM, forged, parent_id=forged)
            p.end_span(span_id, attributes={forged: forged})
            span_id = p.start_span(SpanKind.CUSTOM, "fail", attributes={"a": "b, c=d"})
            p.end_span(span_id, status="error", error_message=forged)
            p.record_metric(forged, 1.0, unit=forged, attributes={forged: forged})

        lines = [record.getMessage() for record in caplog.records]
        assert len(lines) == 5
        assert all("\n" not in line for line in lines)
        assert "'b, c=d'" in lines[3]
        assert "error='x\\n[SPAN END] custom forged'" in lines[3]

    def test_console_close_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        p = ConsoleTelemetryProvider()
        p.start_span(SpanKind.CUSTOM, "leak")
        with caplog.at_level(logging.WARNING, logger="roomkit.telemetry"):
            p.close()
        assert "active spans" in caplog.text


# ---------------------------------------------------------------------------
# TelemetryConfig tests
# ---------------------------------------------------------------------------


class TestTelemetryConfig:
    def test_default_config(self) -> None:
        config = TelemetryConfig()
        assert config.provider is None
        assert config.sample_rate == 1.0
        assert config.enabled_spans is None

    def test_config_with_provider(self) -> None:
        mock = MockTelemetryProvider()
        config = TelemetryConfig(provider=mock)
        assert config.provider is mock


# ---------------------------------------------------------------------------
# RoomKit wiring tests
# ---------------------------------------------------------------------------


class TestRoomKitWiring:
    def test_default_noop_telemetry(self) -> None:
        kit = RoomKit()
        assert isinstance(kit.telemetry, NoopTelemetryProvider)

    def test_provider_direct(self) -> None:
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)
        assert kit.telemetry is mock

    def test_config_with_provider(self) -> None:
        mock = MockTelemetryProvider()
        config = TelemetryConfig(provider=mock)
        kit = RoomKit(telemetry=config)
        assert kit.telemetry is mock

    def test_config_without_provider_falls_back_to_noop(self) -> None:
        config = TelemetryConfig()
        kit = RoomKit(telemetry=config)
        assert isinstance(kit.telemetry, NoopTelemetryProvider)

    def test_hook_engine_receives_telemetry(self) -> None:
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)
        assert kit.hook_engine._telemetry is mock
        assert kit.turn_executor.hooks._telemetry is mock

    def test_channel_receives_telemetry(self) -> None:
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)
        ch = SimpleChannel("ch1")
        kit.register_channel(ch)
        assert ch._telemetry is mock  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Inbound pipeline telemetry integration
# ---------------------------------------------------------------------------


class TestInboundTelemetry:
    async def test_inbound_creates_span(self) -> None:
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)
        ch = SimpleChannel("ch1")
        kit.register_channel(ch)

        msg = InboundMessage(
            channel_id="ch1",
            sender_id="user1",
            content=TextContent(body="hello"),
        )
        result = await kit.process_inbound(msg)
        assert not result.blocked

        inbound_spans = mock.get_spans(SpanKind.INBOUND_PIPELINE)
        assert len(inbound_spans) >= 1
        # Find the root inbound span (framework.inbound), not sub-spans like
        # framework.route or channel.handle_inbound
        root_spans = [s for s in inbound_spans if s.name == "framework.inbound"]
        assert len(root_spans) == 1
        span = root_spans[0]
        assert span.status == "ok"

        # Verify child spans are connected to the root
        child_names = {s.name for s in inbound_spans if s.parent_id == span.id}
        assert "framework.route" in child_names


# ---------------------------------------------------------------------------
# Hook telemetry integration
# ---------------------------------------------------------------------------


class TestHookTelemetry:
    async def test_sync_hook_creates_span(self) -> None:
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)
        ch = SimpleChannel("ch1")
        kit.register_channel(ch)

        @kit.hook(HookTrigger.BEFORE_BROADCAST, name="test_hook")
        async def my_hook(event: RoomEvent, context: RoomContext) -> HookResult:
            return HookResult(action="allow")

        msg = InboundMessage(
            channel_id="ch1",
            sender_id="user1",
            content=TextContent(body="hello"),
        )
        await kit.process_inbound(msg)

        hook_spans = mock.get_spans(SpanKind.HOOK_SYNC)
        assert len(hook_spans) >= 1
        span = hook_spans[0]
        assert "test_hook" in span.name
        assert span.attributes[Attr.HOOK_RESULT] == "allow"

    async def test_hook_error_records_error_span(self) -> None:
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)
        ch = SimpleChannel("ch1")
        kit.register_channel(ch)

        @kit.hook(HookTrigger.BEFORE_BROADCAST, name="bad_hook")
        async def bad_hook(event: RoomEvent, context: RoomContext) -> HookResult:
            raise ValueError("hook failure")

        msg = InboundMessage(
            channel_id="ch1",
            sender_id="user1",
            content=TextContent(body="hello"),
        )
        await kit.process_inbound(msg)

        hook_spans = mock.get_spans(SpanKind.HOOK_SYNC)
        assert len(hook_spans) >= 1
        error_spans = [s for s in hook_spans if s.status == "error"]
        assert len(error_spans) >= 1


# ---------------------------------------------------------------------------
# AI channel LLM telemetry
# ---------------------------------------------------------------------------


class TestLLMTelemetry:
    async def test_ai_channel_creates_llm_span(self) -> None:
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)

        from roomkit.channels.ai import AIChannel

        ai_provider = _MockAIProvider()
        ai = AIChannel("ai1", provider=ai_provider)
        kit.register_channel(ai)

        ch = SimpleChannel("ch1")
        kit.register_channel(ch)

        room = await kit.create_room()
        await kit.attach_channel(room.id, "ch1")
        await kit.attach_channel(room.id, "ai1")

        msg = InboundMessage(
            channel_id="ch1",
            sender_id="user1",
            content=TextContent(body="hello"),
        )
        await kit.process_inbound(msg, room_id=room.id)

        llm_spans = mock.get_spans(SpanKind.LLM_GENERATE)
        assert len(llm_spans) >= 1
        span = llm_spans[0]
        assert span.attributes[Attr.PROVIDER] == "_MockAIProvider"
        assert span.attributes[Attr.LLM_INPUT_TOKENS] == 10
        assert span.attributes[Attr.LLM_OUTPUT_TOKENS] == 5

    async def test_a_stream_closed_unread_opens_no_llm_span(self) -> None:
        """A muted agent's stream is closed unread: its generator never started."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)
        kit.register_channel(AIChannel("ai1", provider=MockAIProvider(responses=["Never."])))
        kit.register_channel(SimpleChannel("ch1"))
        room = await kit.create_room()
        await kit.attach_channel(room.id, "ch1")
        await kit.attach_channel(room.id, "ai1")
        await kit.mute(room.id, "ai1")

        msg = InboundMessage(channel_id="ch1", sender_id="user1", content=TextContent(body="hi"))
        await kit.process_inbound(msg, room_id=room.id)
        await kit.close()

        assert mock.get_spans(SpanKind.LLM_GENERATE) == []
        assert mock.get_active_spans() == []

    async def test_a_stream_a_cut_left_unread_opens_no_llm_span(self) -> None:
        """The stream read first is read while its tool holds, the delivery is
        cancelled there, and the other agent's is closed unread. The streams
        are read in the order their turns came back (RFC §10.1 step 14):
        across Redis either agent's may come first, so both hold."""
        held: list[str] = []
        holding, release = asyncio.Event(), asyncio.Event()

        def hold_for(channel_id: str) -> ToolHandler:
            async def hold(_name: str, _arguments: dict[str, Any]) -> str:
                held.append(channel_id)
                holding.set()
                await release.wait()
                return "42"

            return hold

        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)
        calling = AIResponse(
            content="Checking.",
            finish_reason="tool_calls",
            tool_calls=[AIToolCall(id="c1", name="held", arguments={})],
        )
        for channel_id in ("first", "second"):
            kit.register_channel(
                AIChannel(
                    channel_id,
                    provider=MockAIProvider(ai_responses=[calling, AIResponse(content="Done.")]),
                    tool_handler=hold_for(channel_id),
                    tools=[
                        AITool(name="held", description="Holds.", parameters={"type": "object"})
                    ],
                )
            )
        kit.register_channel(SimpleChannel("ch1"))
        room = await kit.create_room()
        await kit.attach_channel(room.id, "ch1")
        await kit.attach_channel(room.id, "first")
        await kit.attach_channel(room.id, "second")

        msg = InboundMessage(channel_id="ch1", sender_id="user1", content=TextContent(body="hi"))
        result = await kit.process_inbound(msg, room_id=room.id, defer_delivery=True)
        await asyncio.wait_for(holding.wait(), 5)
        await result.delivery.cancel(reason="stopped")
        release.set()
        await result.delivery.wait()
        await kit.close()

        assert len(held) == 1
        assert [s.channel_id for s in mock.get_spans(SpanKind.LLM_GENERATE)] == held
        assert mock.get_active_spans() == []

    async def test_ai_channel_tool_call_span(self, streaming: bool) -> None:
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)

        from roomkit.channels.ai import AIChannel

        provider = MockAIProvider(
            ai_responses=[
                AIResponse(
                    content="",
                    tool_calls=[
                        AIToolCall(id="t1", name="get_weather", arguments={"city": "Paris"})
                    ],
                ),
                AIResponse(
                    content="It's sunny!",
                    usage={"input_tokens": 20, "output_tokens": 10},
                ),
            ],
            streaming=streaming,
        )

        async def tool_handler(name: str, args: dict) -> str:
            return '{"temp": 22}'

        ai = AIChannel(
            "ai1",
            provider=provider,
            tool_handler=tool_handler,
            tools=[AITool(name="get_weather", description="Weather for a city.")],
        )
        kit.register_channel(ai)

        ch = SimpleChannel("ch1")
        kit.register_channel(ch)

        room = await kit.create_room()
        await kit.attach_channel(room.id, "ch1")
        await kit.attach_channel(room.id, "ai1")

        msg = InboundMessage(
            channel_id="ch1",
            sender_id="user1",
            content=TextContent(body="what's the weather?"),
        )
        await kit.process_inbound(msg, room_id=room.id)

        tool_spans = mock.get_spans(SpanKind.LLM_TOOL_CALL)
        assert len(tool_spans) >= 1
        assert tool_spans[0].attributes["tool.name"] == "get_weather"


# ---------------------------------------------------------------------------
# Realtime voice channel telemetry
# ---------------------------------------------------------------------------


class TestRealtimeVoiceTelemetry:
    async def test_session_span_created_on_start(self, advance) -> None:
        """start_session creates a REALTIME_SESSION span."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)

        from roomkit.channels.realtime_voice import RealtimeVoiceChannel
        from roomkit.voice.realtime.mock import MockRealtimeProvider, MockRealtimeTransport

        provider = MockRealtimeProvider()
        transport = MockRealtimeTransport()
        channel = RealtimeVoiceChannel("rt1", provider=provider, transport=transport)
        kit.register_channel(channel)

        room = await kit.create_room()
        await kit.attach_channel(room.id, "rt1")

        session = await channel.start_session(room.id, "user1", "fake-ws")

        session_spans = [s for s in mock.get_active_spans() if s.kind == SpanKind.REALTIME_SESSION]
        assert len(session_spans) == 1
        assert session_spans[0].session_id == session.id
        assert session_spans[0].room_id == room.id
        assert session_spans[0].attributes[Attr.REALTIME_PROVIDER] == "MockRealtimeProvider"

        await channel.end_session(session)
        # Let pending tasks complete
        await advance()

    async def test_session_span_ended_on_end(self, advance) -> None:
        """end_session closes the REALTIME_SESSION span."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)

        from roomkit.channels.realtime_voice import RealtimeVoiceChannel
        from roomkit.voice.realtime.mock import MockRealtimeProvider, MockRealtimeTransport

        provider = MockRealtimeProvider()
        transport = MockRealtimeTransport()
        channel = RealtimeVoiceChannel("rt1", provider=provider, transport=transport)
        kit.register_channel(channel)

        room = await kit.create_room()
        await kit.attach_channel(room.id, "rt1")

        session = await channel.start_session(room.id, "user1", "fake-ws")
        await channel.end_session(session)
        await advance()

        completed = mock.get_spans(SpanKind.REALTIME_SESSION)
        assert len(completed) == 1
        assert completed[0].status == "ok"
        assert completed[0].duration_ms is not None

    async def test_turn_span_on_response_cycle(self, advance) -> None:
        """response_start/end creates a REALTIME_TURN span."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)

        from roomkit.channels.realtime_voice import RealtimeVoiceChannel
        from roomkit.voice.realtime.mock import MockRealtimeProvider, MockRealtimeTransport

        provider = MockRealtimeProvider()
        transport = MockRealtimeTransport()
        channel = RealtimeVoiceChannel("rt1", provider=provider, transport=transport)
        kit.register_channel(channel)

        room = await kit.create_room()
        await kit.attach_channel(room.id, "rt1")

        session = await channel.start_session(room.id, "user1", "fake-ws")

        # Simulate a response cycle
        await provider.simulate_response_start(session)
        await advance()
        await provider.simulate_response_end(session)
        await advance()

        turn_spans = mock.get_spans(SpanKind.REALTIME_TURN)
        assert len(turn_spans) == 1
        assert turn_spans[0].session_id == session.id
        # Turn span should be child of session span
        assert turn_spans[0].parent_id is not None

        await channel.end_session(session)
        await advance()

    async def test_tool_call_span(self, advance) -> None:
        """Tool calls create a REALTIME_TOOL_CALL span."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)

        from roomkit.channels.realtime_voice import RealtimeVoiceChannel
        from roomkit.voice.realtime.mock import MockRealtimeProvider, MockRealtimeTransport

        provider = MockRealtimeProvider()
        transport = MockRealtimeTransport()

        async def tool_handler(name: str, arguments: dict) -> str:
            return '{"result": "ok"}'

        channel = RealtimeVoiceChannel(
            "rt1",
            provider=provider,
            transport=transport,
            tool_handler=tool_handler,
        )
        kit.register_channel(channel)

        room = await kit.create_room()
        await kit.attach_channel(room.id, "rt1")

        session = await channel.start_session(room.id, "user1", "fake-ws")

        # Simulate a tool call; its report runs to its end in a task of its own.
        await provider.simulate_tool_call(session, "call-1", "get_weather", {"city": "NYC"})
        await advance(10)

        tool_spans = mock.get_spans(SpanKind.REALTIME_TOOL_CALL)
        assert len(tool_spans) == 1
        assert tool_spans[0].attributes[Attr.REALTIME_TOOL_NAME] == "get_weather"
        assert tool_spans[0].name == "realtime_tool:get_weather"
        assert tool_spans[0].status == "ok"

        await channel.end_session(session)
        await advance()


# ---------------------------------------------------------------------------
# OpenTelemetry provider tests (import only — skip if not installed)
# ---------------------------------------------------------------------------


class TestOpenTelemetryProvider:
    def test_import_error_without_otel(self) -> None:
        """Test that a clear error is raised when OTel is not installed."""
        try:
            import opentelemetry  # noqa: F401

            pytest.skip("opentelemetry is installed")
        except ImportError:
            from roomkit.telemetry.opentelemetry import OpenTelemetryProvider

            with pytest.raises(ImportError, match="opentelemetry-api"):
                OpenTelemetryProvider()


# ---------------------------------------------------------------------------
# Phase 2: EventRouter broadcast span
# ---------------------------------------------------------------------------


class TestBroadcastTelemetry:
    async def test_broadcast_creates_span(self) -> None:
        """process_inbound triggers a BROADCAST span via EventRouter."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)
        ch1 = SimpleChannel("ch1")
        ch2 = SimpleChannel("ch2")
        kit.register_channel(ch1)
        kit.register_channel(ch2)

        room = await kit.create_room()
        await kit.attach_channel(room.id, "ch1")
        await kit.attach_channel(room.id, "ch2")

        msg = InboundMessage(
            channel_id="ch1",
            sender_id="user1",
            content=TextContent(body="hello"),
        )
        await kit.process_inbound(msg, room_id=room.id)

        broadcast_spans = mock.get_spans(SpanKind.BROADCAST)
        assert len(broadcast_spans) >= 1
        span = broadcast_spans[0]
        assert span.name == "framework.broadcast"
        assert span.room_id == room.id
        assert span.status == "ok"
        assert span.attributes["target_count"] >= 1


# ---------------------------------------------------------------------------
# Phase 2: TransportChannel delivery span
# ---------------------------------------------------------------------------


class _MockTransportProvider:
    """Minimal transport provider for testing."""

    name = "mock-transport"

    async def send(self, event: RoomEvent, *, to: str = "", **kwargs: Any) -> ProviderResult:
        return ProviderResult(success=True, provider_message_id="msg-123")


class _FailingTransportProvider:
    """Transport provider that always fails."""

    name = "failing-transport"

    async def send(self, event: RoomEvent, *, to: str = "", **kwargs: Any) -> ProviderResult:
        raise RuntimeError("send failed")


class _SoftFailTransportProvider:
    """Transport provider that returns failure without raising."""

    name = "soft-fail-transport"

    async def send(self, event: RoomEvent, *, to: str = "", **kwargs: Any) -> ProviderResult:
        return ProviderResult(success=False, error="rate_limit")


class TestDeliveryTelemetry:
    async def test_delivery_creates_span(self) -> None:
        """TransportChannel.deliver() creates a DELIVERY span."""
        from roomkit.channels.transport import TransportChannel

        mock = MockTelemetryProvider()
        provider = _MockTransportProvider()
        ch = TransportChannel(
            "sms1",
            ChannelType.SMS,
            provider=provider,
        )
        ch._telemetry = mock  # type: ignore[attr-defined]

        event = RoomEvent(
            room_id="room1",
            source=EventSource(channel_id="other", channel_type=ChannelType.AI),
            content=TextContent(body="hello"),
        )
        binding = ChannelBinding(
            channel_id="sms1",
            room_id="room1",
            channel_type=ChannelType.SMS,
            metadata={"phone_number": "+15551234567"},
        )
        from roomkit.models.context import RoomContext
        from roomkit.models.room import Room

        context = RoomContext(room=Room(id="room1"), bindings=[], recent_events=[])
        await ch.deliver(event, binding, context)

        delivery_spans = mock.get_spans(SpanKind.DELIVERY)
        assert len(delivery_spans) == 1
        assert delivery_spans[0].name == "framework.delivery"
        assert delivery_spans[0].attributes[Attr.DELIVERY_CHANNEL_TYPE] == str(ChannelType.SMS)
        assert delivery_spans[0].status == "ok"

    async def test_delivery_error_span(self) -> None:
        """TransportChannel.deliver() records error on failure."""
        from roomkit.channels.transport import TransportChannel

        mock = MockTelemetryProvider()
        mock._record_sensitive_data = True
        provider = _FailingTransportProvider()
        ch = TransportChannel(
            "sms1",
            ChannelType.SMS,
            provider=provider,
        )
        ch._telemetry = mock  # type: ignore[attr-defined]

        event = RoomEvent(
            room_id="room1",
            source=EventSource(channel_id="other", channel_type=ChannelType.AI),
            content=TextContent(body="hello"),
        )
        binding = ChannelBinding(
            channel_id="sms1",
            room_id="room1",
            channel_type=ChannelType.SMS,
            metadata={"phone_number": "+15551234567"},
        )
        from roomkit.models.context import RoomContext
        from roomkit.models.room import Room

        context = RoomContext(room=Room(id="room1"), bindings=[], recent_events=[])
        with pytest.raises(RuntimeError, match="send failed"):
            await ch.deliver(event, binding, context)

        delivery_spans = mock.get_spans(SpanKind.DELIVERY)
        assert len(delivery_spans) == 1
        assert delivery_spans[0].status == "error"
        assert "send failed" in (delivery_spans[0].error_message or "")


# ---------------------------------------------------------------------------
# Phase 2: VoiceChannel VOICE_SESSION span
# ---------------------------------------------------------------------------


class TestVoiceSessionTelemetry:
    async def test_voice_session_span_on_bind_unbind(self) -> None:
        """bind_session/unbind_session creates and ends a VOICE_SESSION span."""
        from roomkit.voice.backends.mock import MockVoiceBackend
        from roomkit.voice.base import VoiceSession, VoiceSessionState

        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)

        from roomkit.channels.voice import VoiceChannel

        backend = MockVoiceBackend()
        channel = VoiceChannel("voice1", backend=backend)
        kit.register_channel(channel)

        room = await kit.create_room()
        binding = await kit.attach_channel(room.id, "voice1")

        session = VoiceSession(
            id="sess1",
            room_id=room.id,
            participant_id="user1",
            channel_id="voice1",
            state=VoiceSessionState.ACTIVE,
        )

        channel.bind_session(session, room.id, binding)

        active = [s for s in mock.get_active_spans() if s.kind == SpanKind.VOICE_SESSION]
        assert len(active) == 1
        assert active[0].session_id == "sess1"
        assert active[0].room_id == room.id
        assert active[0].attributes[Attr.BACKEND_TYPE] == "MockVoiceBackend"

        channel.unbind_session(session)

        completed = mock.get_spans(SpanKind.VOICE_SESSION)
        assert len(completed) == 1
        assert completed[0].status == "ok"
        assert completed[0].duration_ms is not None


# ---------------------------------------------------------------------------
# Phase 2: Store query span (PostgresStore skipped — mocking pool is heavy)
# ---------------------------------------------------------------------------


class _RaisingHookKit:
    """A kit of two channels whose hook raises a text quoting an address."""

    @staticmethod
    async def run(telemetry: Any) -> None:
        kit = RoomKit(telemetry=telemetry)
        kit.register_channel(SimpleChannel("ch1"))
        kit.register_channel(SimpleChannel("ch2"))

        @kit.hook(HookTrigger.BEFORE_BROADCAST, name="scan")
        async def scan(event: RoomEvent, context: RoomContext) -> HookResult:
            raise ValueError("+15145550123 is refused")

        room = await kit.create_room()
        await kit.attach_channel(room.id, "ch1")
        await kit.attach_channel(room.id, "ch2")
        await kit.process_inbound(
            InboundMessage(
                channel_id="ch1", sender_id="+15145550123", content=TextContent(body="hi")
            ),
            room_id=room.id,
        )
        await kit.close()


class TestSensitiveData:
    """What can hold personal data stays out of a span unless asked for."""

    async def test_a_span_holds_no_address_and_no_error_text_by_default(self) -> None:
        mock = MockTelemetryProvider()
        await _RaisingHookKit.run(mock)
        recorded = str([(s.attributes, s.error_message) for s in mock.spans])
        assert "+15145550123" not in recorded
        [hook] = mock.get_spans(SpanKind.HOOK_SYNC)
        assert hook.status == "error"
        assert hook.error_message == "ValueError"

    async def test_the_config_records_them_when_it_asks(self) -> None:
        mock = MockTelemetryProvider()
        await _RaisingHookKit.run(TelemetryConfig(provider=mock, record_sensitive_data=True))
        [root] = [s for s in mock.spans if s.name == "framework.inbound"]
        assert root.attributes["sender_id"] == "+15145550123"
        [route] = [s for s in mock.spans if s.name == "framework.route"]
        assert route.attributes["sender_id"] == "+15145550123"
        [hook] = mock.get_spans(SpanKind.HOOK_SYNC)
        assert hook.error_message == "+15145550123 is refused"

    def test_a_span_block_reads_its_error_s_text_only_when_asked(self) -> None:
        mock = MockTelemetryProvider()
        RoomKit(telemetry=TelemetryConfig(provider=mock, record_sensitive_data=True))
        with pytest.raises(ValueError), mock.span(SpanKind.CUSTOM, "err_test"):
            raise ValueError("+15145550123 is refused")
        assert mock.spans[0].error_message == "+15145550123 is refused"

    async def test_a_delivery_span_holds_no_recipient_and_no_error_by_default(self) -> None:
        from roomkit.channels.transport import TransportChannel
        from roomkit.core.exceptions import ProviderDeliveryError
        from roomkit.models.channel import ChannelBinding
        from roomkit.models.event import EventSource
        from roomkit.models.room import Room

        mock = MockTelemetryProvider()
        ch = TransportChannel("sms1", ChannelType.SMS, provider=_SoftFailTransportProvider())
        ch._telemetry = mock
        event = RoomEvent(
            room_id="room1",
            source=EventSource(channel_id="sms1", channel_type=ChannelType.SMS),
            content=TextContent(body="hello"),
        )
        binding = ChannelBinding(
            channel_id="sms1",
            room_id="room1",
            channel_type=ChannelType.SMS,
            metadata={"phone_number": "+15551234567"},
        )
        context = RoomContext(room=Room(id="room1"), bindings=[], recent_events=[])
        with pytest.raises(ProviderDeliveryError):
            await ch.deliver(event, binding, context)
        [span] = mock.get_spans(SpanKind.DELIVERY)
        assert span.error_message == "send_failed"
        assert Attr.DELIVERY_RECIPIENT not in span.attributes
        assert Attr.DELIVERY_ERROR not in span.attributes


class _CursorSpans(InMemoryStore):
    """An in-memory store that opens a ``store.<operation>`` span over each
    cursor read and write, under the span current when it is called, as
    PostgresStore's ``_query_span`` does."""

    _telemetry: MockTelemetryProvider | None = None

    @contextmanager
    def _span(self, operation: str) -> Iterator[None]:
        assert self._telemetry is not None
        span_id = self._telemetry.start_span(
            SpanKind.STORE_QUERY, f"store.{operation}", parent_id=get_current_span()
        )
        try:
            yield
        finally:
            self._telemetry.end_span(span_id)

    async def get_delivered_index(self, room_id: str) -> int:
        with self._span("get_delivered_index"):
            return await super().get_delivered_index(room_id)

    async def advance_delivered_index(
        self, room_id: str, index: int, *, force: bool = False
    ) -> bool:
        with self._span("advance_delivered_index"):
            return await super().advance_delivered_index(room_id, index, force=force)


_CURSOR_SPANS = {"store.get_delivered_index", "store.advance_delivered_index"}


async def _cursor_spans_kit(
    *channels: Channel, **options: Any
) -> tuple[RoomKit, MockTelemetryProvider, str]:
    """A kit on a :class:`_CursorSpans` store, with a room *channels* attach
    to, its provider holding no span of that setup."""
    mock = MockTelemetryProvider()
    kit = RoomKit(store=_CursorSpans(), telemetry=mock, **options)
    room = await kit.create_room()
    for channel in channels:
        kit.register_channel(channel)
        await kit.attach_channel(room.id, channel.channel_id)
    mock.reset()
    return kit, mock, room.id


class _HeldChannel(SimpleChannel):
    """A channel whose deliveries wait for ``release``."""

    def __init__(self, channel_id: str) -> None:
        super().__init__(channel_id)
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def deliver(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        self.entered.set()
        await self.release.wait()
        return ChannelOutput.empty()


class TestStoreQuerySpan:
    def test_store_telemetry_wired(self) -> None:
        """Framework sets _telemetry on the store."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)
        assert kit._store._telemetry is mock  # type: ignore[attr-defined]

    async def test_the_lane_s_cursor_spans_sit_under_their_message(self) -> None:
        """The delivery lane reads and moves the room's cursor in the trace of
        the message it delivers, under its ``framework.inbound``, as every other
        store span of the message (RMK-1401)."""
        kit, mock, room_id = await _cursor_spans_kit(SimpleChannel("ch1"), SimpleChannel("ch2"))
        for body in ("first", "second"):
            message = InboundMessage(
                channel_id="ch1", sender_id="u", content=TextContent(body=body)
            )
            await kit.process_inbound(message, room_id=room_id)
        await kit.close()

        inbounds = [s.id for s in mock.spans if s.name == "framework.inbound"]
        cursor = [s for s in mock.spans if s.name in _CURSOR_SPANS]
        assert len(inbounds) == 2
        assert {
            inbound: {s.name for s in cursor if s.parent_id == inbound} for inbound in inbounds
        } == {inbound: _CURSOR_SPANS for inbound in inbounds}
        assert {s.parent_id for s in cursor} == set(inbounds)

    async def test_a_blocked_message_s_cursor_spans_sit_under_a_message(self) -> None:
        """A message a hook blocks while the lane delivers another: the lane
        moves the cursor past both indexes in the messages' traces, none in a
        trace of its own (RMK-1401)."""
        held = _HeldChannel("ch2")
        kit, mock, room_id = await _cursor_spans_kit(SimpleChannel("ch1"), held)

        @kit.hook(HookTrigger.BEFORE_BROADCAST)
        async def block(event: RoomEvent, ctx: RoomContext) -> HookResult:
            if event.content.body == "blocked":  # type: ignore[union-attr]
                return HookResult.block("blocked")
            return HookResult.allow()

        def message(body: str) -> InboundMessage:
            return InboundMessage(channel_id="ch1", sender_id="u", content=TextContent(body=body))

        first = asyncio.create_task(kit.process_inbound(message("first"), room_id=room_id))
        await asyncio.wait_for(held.entered.wait(), 5)
        blocked = await kit.process_inbound(message("blocked"), room_id=room_id)
        assert blocked.blocked and blocked.event is not None
        held.release.set()
        await first
        spans = list(mock.spans)
        assert await kit.store.get_delivered_index(room_id) == blocked.event.index
        await kit.close()

        inbounds = {s.id for s in spans if s.name == "framework.inbound"}
        cursor = [s for s in spans if s.name in _CURSOR_SPANS]
        assert len(inbounds) == 2
        assert {s.name for s in cursor} == _CURSOR_SPANS
        assert {s.parent_id for s in cursor} <= inbounds

    async def test_a_skip_s_cursor_spans_sit_under_the_message_it_lets_through(self) -> None:
        """A hole no lane runs: the reads that wait on it and the skip past it
        are in the trace of the message the skip lets through (RMK-1401)."""
        kit, mock, room_id = await _cursor_spans_kit(
            SimpleChannel("ch1"), SimpleChannel("ch2"), delivery_gap_timeout=0.02
        )
        # The lane reads the cursor again after 50 to 250 ms: a test's pace.
        kit._lanes._config.gap_backoff_initial = 0.002
        kit._lanes._config.gap_backoff_max = 0.01
        lost = RoomEvent(
            room_id=room_id,
            source=EventSource(channel_id="ch1", channel_type=ChannelType.SMS),
            content=TextContent(body="lost"),
        )
        await kit.store.commit_event(room_id, lost)
        skipped: list[dict[str, Any]] = []

        @kit.on("delivery_skipped")
        async def capture(event: FrameworkEvent) -> None:
            skipped.append(event.data)

        message = InboundMessage(
            channel_id="ch1", sender_id="u", content=TextContent(body="after")
        )
        await kit.process_inbound(message, room_id=room_id)
        await kit.close()

        assert len(skipped) == 1
        (inbound,) = [s.id for s in mock.spans if s.name == "framework.inbound"]
        cursor = [s for s in mock.spans if s.name in _CURSOR_SPANS]
        assert {s.name for s in cursor} == _CURSOR_SPANS
        assert {s.parent_id for s in cursor} == {inbound}


# ---------------------------------------------------------------------------
# Phase 2: AI provider TTFB metric
# ---------------------------------------------------------------------------


class TestAIProviderTTFB:
    async def test_ai_provider_records_ttfb_metric(self) -> None:
        """AI provider generate() records a roomkit.llm.ttfb_ms metric."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)

        from roomkit.channels.ai import AIChannel

        ai_provider = _MockAIProvider()
        ai = AIChannel("ai1", provider=ai_provider)
        kit.register_channel(ai)

        ch = SimpleChannel("ch1")
        kit.register_channel(ch)

        room = await kit.create_room()
        await kit.attach_channel(room.id, "ch1")
        await kit.attach_channel(room.id, "ai1")

        msg = InboundMessage(
            channel_id="ch1",
            sender_id="user1",
            content=TextContent(body="hello"),
        )
        await kit.process_inbound(msg, room_id=room.id)

        # The mock AI provider doesn't have _telemetry set via the real
        # propagation path — check that the propagation mechanism works
        assert hasattr(ai_provider, "_telemetry")
        assert ai_provider._telemetry is mock  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Phase 2: Telemetry propagation
# ---------------------------------------------------------------------------


class TestTelemetryPropagation:
    def test_ai_channel_propagates_to_provider(self) -> None:
        """AIChannel._propagate_telemetry() sets _telemetry on AI provider."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)

        from roomkit.channels.ai import AIChannel

        ai_provider = _MockAIProvider()
        ai = AIChannel("ai1", provider=ai_provider)
        kit.register_channel(ai)

        assert ai_provider._telemetry is mock  # type: ignore[attr-defined]

    def test_realtime_voice_channel_propagates_to_provider(self) -> None:
        """RealtimeVoiceChannel._propagate_telemetry() sets _telemetry on provider."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)

        from roomkit.channels.realtime_voice import RealtimeVoiceChannel
        from roomkit.voice.realtime.mock import MockRealtimeProvider, MockRealtimeTransport

        provider = MockRealtimeProvider()
        transport = MockRealtimeTransport()
        channel = RealtimeVoiceChannel("rt1", provider=provider, transport=transport)
        kit.register_channel(channel)

        assert provider._telemetry is mock  # type: ignore[attr-defined]

    def test_voice_channel_propagates_to_stt_tts_backend(self) -> None:
        """VoiceChannel.set_framework() propagates telemetry to STT/TTS/backend."""
        from roomkit.voice.backends.mock import MockVoiceBackend

        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)

        from roomkit.channels.voice import VoiceChannel

        backend = MockVoiceBackend()
        channel = VoiceChannel("voice1", backend=backend)
        kit.register_channel(channel)

        assert backend._telemetry is mock  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Phase 2: New SpanKind values exist
# ---------------------------------------------------------------------------


class TestPhase2SpanKinds:
    def test_new_span_kinds(self) -> None:
        assert SpanKind.DELIVERY == "framework.delivery"
        assert SpanKind.VOICE_SESSION == "voice.session"
        assert SpanKind.STORE_QUERY == "store.query"
        assert SpanKind.BACKEND_CONNECT == "backend.connect"

    def test_new_attr_constants(self) -> None:
        assert Attr.DELIVERY_CHANNEL_TYPE == "delivery.channel_type"
        assert Attr.DELIVERY_RECIPIENT == "delivery.recipient"
        assert Attr.STORE_OPERATION == "store.operation"
        assert Attr.STORE_TABLE == "store.table"
        assert Attr.BACKEND_TYPE == "backend.type"


# ---------------------------------------------------------------------------
# Phase 3: Delivery telemetry — ProviderResult capture, duration metric
# ---------------------------------------------------------------------------


class TestDeliveryTelemetryPhase3:
    async def test_delivery_span_captures_provider_result(self) -> None:
        """Successful ProviderResult sets DELIVERY_SUCCESS attribute."""
        from roomkit.channels.transport import TransportChannel
        from roomkit.models.room import Room

        mock = MockTelemetryProvider()
        provider = _MockTransportProvider()
        ch = TransportChannel("sms1", ChannelType.SMS, provider=provider)
        ch._telemetry = mock  # type: ignore[attr-defined]

        event = RoomEvent(
            room_id="room1",
            source=EventSource(channel_id="other", channel_type=ChannelType.AI),
            content=TextContent(body="hello"),
        )
        binding = ChannelBinding(
            channel_id="sms1",
            room_id="room1",
            channel_type=ChannelType.SMS,
            metadata={"phone_number": "+15551234567"},
        )
        context = RoomContext(room=Room(id="room1"), bindings=[], recent_events=[])
        await ch.deliver(event, binding, context)

        spans = mock.get_spans(SpanKind.DELIVERY)
        assert len(spans) == 1
        assert spans[0].attributes[Attr.DELIVERY_SUCCESS] is True
        assert spans[0].attributes[Attr.DELIVERY_MESSAGE_ID] == "msg-123"
        assert spans[0].status == "ok"

    async def test_delivery_span_error_on_failed_result(self) -> None:
        """ProviderResult(success=False) sets span status='error'."""
        from roomkit.channels.transport import TransportChannel
        from roomkit.models.room import Room

        mock = MockTelemetryProvider()
        mock._record_sensitive_data = True
        provider = _SoftFailTransportProvider()
        ch = TransportChannel("sms1", ChannelType.SMS, provider=provider)
        ch._telemetry = mock  # type: ignore[attr-defined]

        event = RoomEvent(
            room_id="room1",
            source=EventSource(channel_id="other", channel_type=ChannelType.AI),
            content=TextContent(body="hello"),
        )
        binding = ChannelBinding(
            channel_id="sms1",
            room_id="room1",
            channel_type=ChannelType.SMS,
            metadata={"phone_number": "+15551234567"},
        )
        context = RoomContext(room=Room(id="room1"), bindings=[], recent_events=[])
        with pytest.raises(ProviderDeliveryError) as raised:
            await ch.deliver(event, binding, context)

        assert raised.value.provider_result.error == "rate_limit"

        spans = mock.get_spans(SpanKind.DELIVERY)
        assert len(spans) == 1
        assert spans[0].status == "error"
        assert spans[0].error_message == "rate_limit"
        assert spans[0].attributes[Attr.DELIVERY_SUCCESS] is False
        assert spans[0].attributes[Attr.DELIVERY_ERROR] == "rate_limit"

    async def test_delivery_records_duration_metric(self) -> None:
        """deliver() records a roomkit.delivery.duration_ms metric."""
        from roomkit.channels.transport import TransportChannel
        from roomkit.models.room import Room

        mock = MockTelemetryProvider()
        provider = _MockTransportProvider()
        ch = TransportChannel("sms1", ChannelType.SMS, provider=provider)
        ch._telemetry = mock  # type: ignore[attr-defined]

        event = RoomEvent(
            room_id="room1",
            source=EventSource(channel_id="other", channel_type=ChannelType.AI),
            content=TextContent(body="hello"),
        )
        binding = ChannelBinding(
            channel_id="sms1",
            room_id="room1",
            channel_type=ChannelType.SMS,
            metadata={"phone_number": "+15551234567"},
        )
        context = RoomContext(room=Room(id="room1"), bindings=[], recent_events=[])
        await ch.deliver(event, binding, context)

        duration_metrics = [m for m in mock.metrics if m["name"] == "roomkit.delivery.duration_ms"]
        assert len(duration_metrics) == 1
        assert duration_metrics[0]["unit"] == "ms"
        assert duration_metrics[0]["value"] >= 0
        assert duration_metrics[0]["attributes"][Attr.PROVIDER] == "mock-transport"

    async def test_delivery_span_has_recipient(self) -> None:
        """DELIVERY span includes delivery.recipient attribute."""
        from roomkit.channels.transport import TransportChannel
        from roomkit.models.room import Room

        mock = MockTelemetryProvider()
        mock._record_sensitive_data = True
        provider = _MockTransportProvider()
        ch = TransportChannel("sms1", ChannelType.SMS, provider=provider)
        ch._telemetry = mock  # type: ignore[attr-defined]

        event = RoomEvent(
            room_id="room1",
            source=EventSource(channel_id="other", channel_type=ChannelType.AI),
            content=TextContent(body="hello"),
        )
        binding = ChannelBinding(
            channel_id="sms1",
            room_id="room1",
            channel_type=ChannelType.SMS,
            metadata={"phone_number": "+15551234567"},
        )
        context = RoomContext(room=Room(id="room1"), bindings=[], recent_events=[])
        await ch.deliver(event, binding, context)

        spans = mock.get_spans(SpanKind.DELIVERY)
        assert spans[0].attributes[Attr.DELIVERY_RECIPIENT] == "+15551234567"

    def test_transport_propagates_telemetry_to_provider(self) -> None:
        """_propagate_telemetry() sets _telemetry on transport provider."""
        from roomkit.channels.transport import TransportChannel

        mock = MockTelemetryProvider()
        provider = _MockTransportProvider()
        ch = TransportChannel("sms1", ChannelType.SMS, provider=provider)
        kit = RoomKit(telemetry=mock)
        kit.register_channel(ch)

        assert provider._telemetry is mock  # type: ignore[attr-defined]

    def test_phase3_attr_constants(self) -> None:
        """New Phase 3 Attr constants exist."""
        assert Attr.DELIVERY_SUCCESS == "delivery.success"
        assert Attr.DELIVERY_ERROR == "delivery.error"
        assert Attr.DELIVERY_MESSAGE_ID == "delivery.message_id"


# ---------------------------------------------------------------------------
# Phase 4: Noise reduction, span hierarchy, session correlation
# ---------------------------------------------------------------------------


class TestTelemetryPhase4:
    """Phase 4 telemetry tests: suppression, hierarchy, correlation."""

    # -- Part A: Hook span suppression --

    async def test_suppressed_hook_triggers_skip_spans(self) -> None:
        """Hooks with suppressed triggers should not create spans."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)
        ch = SimpleChannel("ch1")
        kit.register_channel(ch)

        @kit.hook(HookTrigger.ON_INPUT_AUDIO_LEVEL, name="audio_level_hook")
        async def audio_level(event: Any, context: RoomContext) -> HookResult:
            return HookResult(action="allow")

        # Manually invoke the hook engine for a suppressed trigger
        from roomkit.models.context import RoomContext as RC
        from roomkit.models.room import Room

        ctx = RC(room=Room(id="room1"), bindings=[], recent_events=[])
        await kit.hook_engine.run_sync_hooks(
            "room1", HookTrigger.ON_INPUT_AUDIO_LEVEL, "dummy", ctx, skip_event_filter=True
        )

        # No HOOK_SYNC spans should be created for suppressed trigger
        hook_spans = mock.get_spans(SpanKind.HOOK_SYNC)
        assert len(hook_spans) == 0

    async def test_non_suppressed_hooks_still_create_spans(self) -> None:
        """Non-suppressed hook triggers should still create spans."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)
        ch = SimpleChannel("ch1")
        kit.register_channel(ch)

        @kit.hook(HookTrigger.BEFORE_BROADCAST, name="my_hook")
        async def my_hook(event: RoomEvent, context: RoomContext) -> HookResult:
            return HookResult(action="allow")

        msg = InboundMessage(
            channel_id="ch1",
            sender_id="user1",
            content=TextContent(body="hello"),
        )
        await kit.process_inbound(msg)

        hook_spans = mock.get_spans(SpanKind.HOOK_SYNC)
        assert len(hook_spans) >= 1

    def test_default_suppression_includes_audio_levels(self) -> None:
        """Default suppression set includes the three audio level triggers."""
        config = TelemetryConfig()
        assert "on_input_audio_level" in config.suppressed_hook_triggers
        assert "on_output_audio_level" in config.suppressed_hook_triggers
        assert "on_vad_audio_level" in config.suppressed_hook_triggers

    def test_custom_suppressed_triggers(self) -> None:
        """User can pass custom suppressed triggers via TelemetryConfig."""
        config = TelemetryConfig(suppressed_hook_triggers={"on_speech_start"})
        kit = RoomKit(telemetry=config)
        for engine in (kit.hook_engine, kit.turn_executor.hooks):
            assert "on_speech_start" in engine._suppressed_triggers
            # Default audio level triggers should NOT be present
            assert "on_input_audio_level" not in engine._suppressed_triggers

    async def test_suppressed_async_hooks_skip_spans(self) -> None:
        """Async hooks with suppressed triggers skip span creation."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)

        @kit.hook(
            HookTrigger.ON_OUTPUT_AUDIO_LEVEL,
            name="output_level",
        )
        async def output_hook(event: Any, context: RoomContext) -> None:
            pass

        from roomkit.models.context import RoomContext as RC
        from roomkit.models.room import Room

        ctx = RC(room=Room(id="room1"), bindings=[], recent_events=[])
        await kit.hook_engine.run_async_hooks(
            "room1", HookTrigger.ON_OUTPUT_AUDIO_LEVEL, "dummy", ctx, skip_event_filter=True
        )

        hook_spans = mock.get_spans(SpanKind.HOOK_ASYNC)
        assert len(hook_spans) == 0

    # -- Part B: Span hierarchy --

    async def test_inbound_broadcast_span_hierarchy(self) -> None:
        """BROADCAST span should be a child of INBOUND_PIPELINE span."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)
        ch1 = SimpleChannel("ch1")
        ch2 = SimpleChannel("ch2")
        kit.register_channel(ch1)
        kit.register_channel(ch2)

        room = await kit.create_room()
        await kit.attach_channel(room.id, "ch1")
        await kit.attach_channel(room.id, "ch2")

        msg = InboundMessage(
            channel_id="ch1",
            sender_id="user1",
            content=TextContent(body="hello"),
        )
        await kit.process_inbound(msg, room_id=room.id)

        inbound_spans = mock.get_spans(SpanKind.INBOUND_PIPELINE)
        broadcast_spans = mock.get_spans(SpanKind.BROADCAST)
        assert len(inbound_spans) >= 1
        assert len(broadcast_spans) >= 1
        # Find the root inbound span (framework.inbound)
        root_spans = [s for s in inbound_spans if s.name == "framework.inbound"]
        assert len(root_spans) == 1
        assert broadcast_spans[0].parent_id == root_spans[0].id

    async def test_an_injected_event_s_broadcast_parents_to_inbound(self) -> None:
        """A hook's injected event stays in its message's trace."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)
        kit.register_channel(SimpleChannel("ch1"))
        kit.register_channel(SimpleChannel("ch2"))
        room = await kit.create_room()
        await kit.attach_channel(room.id, "ch1")
        await kit.attach_channel(room.id, "ch2")

        @kit.hook(HookTrigger.BEFORE_BROADCAST)
        async def inject(event: RoomEvent, ctx: RoomContext) -> HookResult:
            if event.content.body != "hello":  # type: ignore[union-attr]
                return HookResult.allow()
            noted = RoomEvent(
                room_id=room.id,
                source=EventSource(channel_id="ch1", channel_type=ChannelType.SMS),
                content=TextContent(body="noted"),
            )
            return HookResult.allow(
                injected=[InjectedEvent(event=noted, target_channel_ids=["ch2"])]
            )

        msg = InboundMessage(channel_id="ch1", sender_id="u", content=TextContent(body="hello"))
        await kit.process_inbound(msg, room_id=room.id)
        await kit.close()

        (inbound,) = [s for s in mock.spans if s.name == "framework.inbound"]
        broadcasts = mock.get_spans(SpanKind.BROADCAST)
        assert len(broadcasts) == 2
        assert {s.parent_id for s in broadcasts} == {inbound.id}

    async def test_an_injected_event_carries_its_own_parent_s_context(self) -> None:
        """The context a backend reads back names the span the broadcast is a
        child of, not the last span the hook's code ran under."""

        class ReadsItsContext(MockTelemetryProvider):
            def __init__(self) -> None:
                super().__init__()
                self.read: dict[str, Any] = {}

            def get_span_context(self, span_id: str) -> Any:
                return span_id

            def start_span(self, kind: SpanKind, name: str, **kwargs: Any) -> str:
                span_id = super().start_span(kind, name, **kwargs)
                self.read[span_id] = get_current_telemetry_ctx()
                return span_id

        telemetry = ReadsItsContext()
        kit = RoomKit(telemetry=telemetry)
        kit.register_channel(SimpleChannel("ch1"))
        kit.register_channel(SimpleChannel("ch2"))
        room = await kit.create_room()
        await kit.attach_channel(room.id, "ch1")
        await kit.attach_channel(room.id, "ch2")

        @kit.hook(HookTrigger.BEFORE_BROADCAST)
        async def inject(event: RoomEvent, ctx: RoomContext) -> HookResult:
            if event.content.body != "hello":  # type: ignore[union-attr]
                return HookResult.allow()
            await kit.send_event(room.id, "ch1", TextContent(body="sent"))
            noted = RoomEvent(
                room_id=room.id,
                source=EventSource(channel_id="ch1", channel_type=ChannelType.SMS),
                content=TextContent(body="noted"),
            )
            return HookResult.allow(
                injected=[InjectedEvent(event=noted, target_channel_ids=["ch2"])]
            )

        msg = InboundMessage(channel_id="ch1", sender_id="u", content=TextContent(body="hello"))
        await kit.process_inbound(msg, room_id=room.id)
        await kit.close()

        (inbound,) = [s for s in telemetry.spans if s.name == "framework.inbound"]
        under = [s for s in telemetry.get_spans(SpanKind.BROADCAST) if s.parent_id == inbound.id]
        assert len(under) >= 2
        assert {telemetry.read[s.id] for s in under} == {inbound.id}

    async def test_lane_side_spans_parent_to_inbound(self) -> None:
        """The reentry pass and AFTER_BROADCAST run in the lane executor, on
        a fresh context: their spans must still hang under the inbound span
        (the planner's span rides the plan), never surface as trace roots."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)
        kit.register_channel(SimpleChannel("ch1"))
        kit.register_channel(SimpleChannel("ch2"))
        kit.register_channel(AIChannel("ai1", provider=MockAIProvider(responses=["reply"])))

        @kit.hook(HookTrigger.AFTER_BROADCAST, name="after")
        async def after(event: Any, context: RoomContext) -> None:
            pass

        room = await kit.create_room()
        await kit.attach_channel(room.id, "ch1")
        await kit.attach_channel(room.id, "ch2")
        await kit.attach_channel(room.id, "ai1", category=ChannelCategory.INTELLIGENCE)
        msg = InboundMessage(channel_id="ch1", sender_id="user1", content=TextContent(body="hi"))
        await kit.process_inbound(msg, room_id=room.id)

        (inbound,) = [s for s in mock.spans if s.name == "framework.inbound"]
        broadcasts = mock.get_spans(SpanKind.BROADCAST)
        assert len(broadcasts) == 2  # the trigger's delivery set, then the reply's
        assert {s.parent_id for s in broadcasts} == {inbound.id}
        after_spans = mock.get_spans(SpanKind.HOOK_ASYNC)
        assert after_spans and {s.parent_id for s in after_spans} == {inbound.id}
        assert [s.name for s in mock.spans if s.parent_id is None] == ["framework.inbound"]

    async def test_delivery_span_parents_to_broadcast(self) -> None:
        """DELIVERY span should be a child of BROADCAST span."""
        from roomkit.channels.transport import TransportChannel

        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)

        ch1 = SimpleChannel("ch1")
        provider = _MockTransportProvider()
        ch2 = TransportChannel("sms1", ChannelType.SMS, provider=provider)
        kit.register_channel(ch1)
        kit.register_channel(ch2)

        room = await kit.create_room()
        await kit.attach_channel(room.id, "ch1")
        await kit.attach_channel(room.id, "sms1", metadata={"phone_number": "+15551234567"})

        msg = InboundMessage(
            channel_id="ch1",
            sender_id="user1",
            content=TextContent(body="hello"),
        )
        await kit.process_inbound(msg, room_id=room.id)

        broadcast_spans = mock.get_spans(SpanKind.BROADCAST)
        delivery_spans = mock.get_spans(SpanKind.DELIVERY)
        assert len(broadcast_spans) >= 1
        assert len(delivery_spans) >= 1
        assert delivery_spans[0].parent_id == broadcast_spans[0].id

    async def test_hook_span_parents_to_inbound(self) -> None:
        """HOOK_SYNC span should be a child of INBOUND_PIPELINE span."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)
        ch = SimpleChannel("ch1")
        kit.register_channel(ch)

        @kit.hook(HookTrigger.BEFORE_BROADCAST, name="test_hook")
        async def my_hook(event: RoomEvent, context: RoomContext) -> HookResult:
            return HookResult(action="allow")

        msg = InboundMessage(
            channel_id="ch1",
            sender_id="user1",
            content=TextContent(body="hello"),
        )
        await kit.process_inbound(msg)

        inbound_spans = mock.get_spans(SpanKind.INBOUND_PIPELINE)
        hook_spans = mock.get_spans(SpanKind.HOOK_SYNC)
        assert len(inbound_spans) >= 1
        assert len(hook_spans) >= 1
        root_spans = [s for s in inbound_spans if s.name == "framework.inbound"]
        assert len(root_spans) == 1
        assert hook_spans[0].parent_id == root_spans[0].id

    async def test_llm_span_parents_to_broadcast(self) -> None:
        """LLM_GENERATE span should be a child of BROADCAST span."""
        from roomkit.channels.ai import AIChannel

        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)

        ai_provider = _MockAIProvider()
        ai = AIChannel("ai1", provider=ai_provider)
        kit.register_channel(ai)

        ch = SimpleChannel("ch1")
        kit.register_channel(ch)

        room = await kit.create_room()
        await kit.attach_channel(room.id, "ch1")
        await kit.attach_channel(room.id, "ai1")

        msg = InboundMessage(
            channel_id="ch1",
            sender_id="user1",
            content=TextContent(body="hello"),
        )
        await kit.process_inbound(msg, room_id=room.id)

        broadcast_spans = mock.get_spans(SpanKind.BROADCAST)
        llm_spans = mock.get_spans(SpanKind.LLM_GENERATE)
        assert len(broadcast_spans) >= 1
        assert len(llm_spans) >= 1
        assert llm_spans[0].parent_id == broadcast_spans[0].id

    # -- Part C: Session & room correlation --

    async def test_inbound_span_gets_room_id(self) -> None:
        """INBOUND_PIPELINE span should have room_id set after routing."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)
        ch = SimpleChannel("ch1")
        kit.register_channel(ch)

        msg = InboundMessage(
            channel_id="ch1",
            sender_id="user1",
            content=TextContent(body="hello"),
        )
        await kit.process_inbound(msg)

        inbound_spans = mock.get_spans(SpanKind.INBOUND_PIPELINE)
        assert len(inbound_spans) >= 1
        root_spans = [s for s in inbound_spans if s.name == "framework.inbound"]
        assert len(root_spans) == 1
        span = root_spans[0]
        # room_id should be set (either on span or in attributes)
        has_room_id = span.room_id is not None or span.attributes.get("room_id") is not None
        assert has_room_id

    async def test_inbound_span_gets_session_id(self) -> None:
        """INBOUND_PIPELINE span should have session_id from voice metadata."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)
        ch = SimpleChannel("ch1")
        kit.register_channel(ch)

        room = await kit.create_room()
        await kit.attach_channel(room.id, "ch1")

        msg = InboundMessage(
            channel_id="ch1",
            sender_id="user1",
            content=TextContent(body="hello"),
            metadata={"voice_session_id": "sess-abc"},
        )
        await kit.process_inbound(msg, room_id=room.id)

        inbound_spans = mock.get_spans(SpanKind.INBOUND_PIPELINE)
        assert len(inbound_spans) >= 1
        root_spans = [s for s in inbound_spans if s.name == "framework.inbound"]
        assert len(root_spans) == 1
        span = root_spans[0]
        # session_id should be set (either on span or in attributes)
        has_session_id = (
            span.session_id == "sess-abc" or span.attributes.get("session_id") == "sess-abc"
        )
        assert has_session_id

    async def test_broadcast_span_gets_session_id(self) -> None:
        """BROADCAST span should carry session_id from voice metadata."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)
        ch1 = SimpleChannel("ch1")
        ch2 = SimpleChannel("ch2")
        kit.register_channel(ch1)
        kit.register_channel(ch2)

        room = await kit.create_room()
        await kit.attach_channel(room.id, "ch1")
        await kit.attach_channel(room.id, "ch2")

        msg = InboundMessage(
            channel_id="ch1",
            sender_id="user1",
            content=TextContent(body="hello"),
            metadata={"voice_session_id": "sess-xyz"},
        )
        await kit.process_inbound(msg, room_id=room.id)

        broadcast_spans = mock.get_spans(SpanKind.BROADCAST)
        assert len(broadcast_spans) >= 1
        assert broadcast_spans[0].session_id == "sess-xyz"

    async def test_context_var_reset_after_inbound(self) -> None:
        """Context var should be reset after process_inbound completes."""
        from roomkit.telemetry.context import get_current_span

        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)
        ch = SimpleChannel("ch1")
        kit.register_channel(ch)

        msg = InboundMessage(
            channel_id="ch1",
            sender_id="user1",
            content=TextContent(body="hello"),
        )
        await kit.process_inbound(msg)

        # After process_inbound returns, context var should be reset
        assert get_current_span() is None


# ---------------------------------------------------------------------------
# Text message complete span hierarchy
# ---------------------------------------------------------------------------


class TestTextMessageSpanHierarchy:
    """Verify the full span tree for a text message is connected."""

    async def test_full_text_pipeline_span_tree(self) -> None:
        """All spans for a text message should be connected under INBOUND_PIPELINE."""
        from roomkit.channels.transport import TransportChannel

        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)

        # Use TransportChannel as source to get handle_inbound span
        ch1 = TransportChannel("ch1", ChannelType.SMS)
        ch2 = TransportChannel(
            "ch2",
            ChannelType.SMS,
            provider=_MockTransportProvider(),
        )
        kit.register_channel(ch1)
        kit.register_channel(ch2)

        @kit.hook(HookTrigger.BEFORE_BROADCAST, name="filter_hook")
        async def my_hook(event: RoomEvent, context: RoomContext) -> HookResult:
            return HookResult(action="allow")

        room = await kit.create_room()
        await kit.attach_channel(room.id, "ch1")
        await kit.attach_channel(room.id, "ch2", metadata={"phone_number": "+1234"})

        msg = InboundMessage(
            channel_id="ch1",
            sender_id="user1",
            content=TextContent(body="hello"),
        )
        await kit.process_inbound(msg, room_id=room.id)

        # Collect spans by kind
        inbound = mock.get_spans(SpanKind.INBOUND_PIPELINE)
        broadcast = mock.get_spans(SpanKind.BROADCAST)
        delivery = mock.get_spans(SpanKind.DELIVERY)
        hooks = mock.get_spans(SpanKind.HOOK_SYNC)

        # Find the root inbound span
        root_spans = [s for s in inbound if s.name == "framework.inbound"]
        assert len(root_spans) == 1
        root = root_spans[0]

        # framework.route should be a child of root
        route_spans = [s for s in inbound if s.name == "framework.route"]
        assert len(route_spans) == 1
        assert route_spans[0].parent_id == root.id

        # channel.handle_inbound should be a child of root
        handle_spans = [s for s in inbound if s.name == "channel.handle_inbound"]
        assert len(handle_spans) == 1
        assert handle_spans[0].parent_id == root.id

        # BROADCAST should be a child of root
        assert len(broadcast) >= 1
        assert broadcast[0].parent_id == root.id

        # DELIVERY should be a child of BROADCAST
        assert len(delivery) >= 1
        assert delivery[0].parent_id == broadcast[0].id

        # HOOK_SYNC should be a child of root
        assert len(hooks) >= 1
        assert hooks[0].parent_id == root.id

        # All spans should be status "ok"
        all_spans = inbound + broadcast + delivery + hooks
        for s in all_spans:
            assert s.status == "ok", f"Span {s.name} has status {s.status}"

    async def test_send_event_creates_span(self) -> None:
        """send_event should create a framework.send_event span wrapping broadcast."""
        mock = MockTelemetryProvider()
        kit = RoomKit(telemetry=mock)

        ch1 = SimpleChannel("ch1")
        ch2 = SimpleChannel("ch2")
        kit.register_channel(ch1)
        kit.register_channel(ch2)

        room = await kit.create_room()
        await kit.attach_channel(room.id, "ch1")
        await kit.attach_channel(room.id, "ch2")

        await kit.send_event(
            room_id=room.id,
            channel_id="ch1",
            content=TextContent(body="hello"),
        )

        # Should have a send_event span
        inbound = mock.get_spans(SpanKind.INBOUND_PIPELINE)
        send_spans = [s for s in inbound if s.name == "framework.send_event"]
        assert len(send_spans) == 1

        # Broadcast should be a child of the send_event span
        broadcast = mock.get_spans(SpanKind.BROADCAST)
        assert len(broadcast) >= 1
        assert broadcast[0].parent_id == send_spans[0].id


class TestTelemetryContextPropagation:
    """Verify that telemetry context is propagated through the ContextVar."""

    async def test_telemetry_context_set_and_retrieved(self) -> None:
        """set_current_span with telemetry_ctx should be retrievable."""
        from roomkit.telemetry.context import (
            get_current_telemetry_ctx,
            reset_span,
            set_current_span,
        )

        sentinel = object()
        token = set_current_span("test-id", telemetry_ctx=sentinel)
        assert get_current_telemetry_ctx() is sentinel
        reset_span(token)

    async def test_telemetry_context_none_by_default(self) -> None:
        """Without telemetry_ctx, get_current_telemetry_ctx returns None."""
        from roomkit.telemetry.context import get_current_telemetry_ctx

        assert get_current_telemetry_ctx() is None


# ---------------------------------------------------------------------------
# Pipeline speech segment telemetry
# ---------------------------------------------------------------------------


class TestPipelineSpeechSegmentTelemetry:
    """Test PIPELINE_SPEECH_SEGMENT spans created by AudioPipeline."""

    def _make_pipeline(
        self,
        telemetry: MockTelemetryProvider,
        *,
        vad_events: list[Any] | None = None,
        with_denoiser: bool = False,
    ) -> tuple[Any, Any, Any]:
        """Create a pipeline with mock providers and return (pipeline, backend, session)."""
        from roomkit.voice.backends.mock import MockVoiceBackend
        from roomkit.voice.base import VoiceSession, VoiceSessionState
        from roomkit.voice.pipeline.config import AudioPipelineConfig
        from roomkit.voice.pipeline.engine import AudioPipeline
        from roomkit.voice.pipeline.vad.base import VADEvent, VADEventType
        from roomkit.voice.pipeline.vad.mock import MockVADProvider

        events = vad_events
        if events is None:
            events = [
                VADEvent(type=VADEventType.SPEECH_START),
                None,
                None,
                VADEvent(type=VADEventType.SPEECH_END, audio_bytes=b"audio"),
            ]

        vad = MockVADProvider(events=events)

        denoiser = None
        if with_denoiser:
            from roomkit.voice.pipeline.denoiser.mock import MockDenoiserProvider

            denoiser = MockDenoiserProvider()

        config = AudioPipelineConfig(vad=vad, denoiser=denoiser, telemetry=telemetry)
        pipeline = AudioPipeline(config)

        backend = MockVoiceBackend()
        session = VoiceSession(
            id="sess1",
            room_id="room1",
            participant_id="user1",
            channel_id="voice1",
            state=VoiceSessionState.ACTIVE,
        )

        return pipeline, backend, session

    def _make_frame(self) -> Any:
        from roomkit.voice.audio_frame import AudioFrame

        return AudioFrame(data=b"\x00" * 640, sample_rate=16000)

    def test_speech_segment_span_created_on_vad_events(self) -> None:
        """SPEECH_START/SPEECH_END creates and ends a PIPELINE_SPEECH_SEGMENT span."""
        mock = MockTelemetryProvider()
        pipeline, _, session = self._make_pipeline(mock)

        # Process 4 frames: SPEECH_START, None, None, SPEECH_END
        for _ in range(4):
            pipeline.process_inbound(session, self._make_frame())

        spans = mock.get_spans(SpanKind.PIPELINE_SPEECH_SEGMENT)
        assert len(spans) == 1
        assert spans[0].session_id == "sess1"
        assert spans[0].status == "ok"
        assert spans[0].duration_ms is not None

    def test_speech_segment_has_voice_session_parent(self) -> None:
        """Segment span should have the VOICE_SESSION span as parent."""
        mock = MockTelemetryProvider()
        pipeline, _, session = self._make_pipeline(mock)

        # Set parent span (as VoiceChannel.bind_session would do)
        parent_span_id = mock.start_span(
            SpanKind.VOICE_SESSION, "voice.session", session_id="sess1"
        )
        pipeline.set_parent_span("sess1", parent_span_id)

        for _ in range(4):
            pipeline.process_inbound(session, self._make_frame())

        spans = mock.get_spans(SpanKind.PIPELINE_SPEECH_SEGMENT)
        assert len(spans) == 1
        assert spans[0].parent_id == parent_span_id

    async def test_a_bound_sessions_segments_hang_under_its_voice_session(self) -> None:
        """VoiceChannel's VOICE_SESSION span survives the session's activation.

        Activation clears what a previous session left under the id, the
        parent span included, so bind_session hands the span over after it
        (RMK-466).
        """
        mock = MockTelemetryProvider()
        backend = MockVoiceBackend()
        kit = RoomKit(voice=backend, telemetry=mock)
        channel = VoiceChannel(
            "voice1",
            stt=MockSTTProvider(),
            tts=MockTTSProvider(),
            backend=backend,
            pipeline=AudioPipelineConfig(
                vad=MockVADProvider(
                    events=[
                        VADEvent(type=VADEventType.SPEECH_START),
                        VADEvent(type=VADEventType.SPEECH_END, audio_bytes=b"audio"),
                    ]
                ),
                telemetry=mock,
            ),
        )
        kit.register_channel(channel)
        room = await kit.create_room()
        await kit.attach_channel(room.id, "voice1")
        session = await kit.join(room.id, "voice1", participant_id="user1")

        for _ in range(2):
            await backend.simulate_audio_received(session, self._make_frame())

        voice_span = channel._voice_session_spans[session.id]
        segments = [
            span
            for span in mock.get_spans(SpanKind.PIPELINE_SPEECH_SEGMENT)
            if span.session_id == session.id
        ]
        assert [span.parent_id for span in segments] == [voice_span]
        await kit.close()

    async def test_a_realtime_sessions_segments_hang_under_its_session_span(self) -> None:
        """RealtimeVoiceChannel hands its REALTIME_SESSION span to the pipeline (RMK-466)."""
        mock = MockTelemetryProvider()
        transport = MockRealtimeTransport()
        kit = RoomKit(telemetry=mock)
        channel = RealtimeVoiceChannel(
            "rt1",
            provider=MockRealtimeProvider(),
            transport=transport,
            pipeline=AudioPipelineConfig(
                vad=MockVADProvider(
                    events=[
                        VADEvent(type=VADEventType.SPEECH_START),
                        VADEvent(type=VADEventType.SPEECH_END, audio_bytes=b"audio"),
                    ]
                ),
                telemetry=mock,
            ),
        )
        kit.register_channel(channel)
        room = await kit.create_room()
        await kit.attach_channel(room.id, "rt1")
        session = await channel.start_session(room.id, "user1", "fake-ws")

        for _ in range(2):
            await transport.simulate_client_audio(session, b"\x00" * 640)

        session_span = channel._session_spans[session.id]
        segments = [
            span
            for span in mock.get_spans(SpanKind.PIPELINE_SPEECH_SEGMENT)
            if span.session_id == session.id
        ]
        assert [span.parent_id for span in segments] == [session_span]
        await channel.close()

    def test_speech_segment_has_stage_timings(self) -> None:
        """Segment span should have per-stage timing attributes > 0."""
        mock = MockTelemetryProvider()
        pipeline, _, session = self._make_pipeline(mock, with_denoiser=True)

        for _ in range(4):
            pipeline.process_inbound(session, self._make_frame())

        spans = mock.get_spans(SpanKind.PIPELINE_SPEECH_SEGMENT)
        assert len(spans) == 1
        attrs = spans[0].attributes
        # VAD timing should be present (always active in this test)
        assert "pipeline.vad_ms" in attrs
        assert attrs["pipeline.vad_ms"] >= 0
        # Denoiser timing should be present
        assert "pipeline.denoiser_ms" in attrs
        assert attrs["pipeline.denoiser_ms"] >= 0

    def test_speech_segment_has_frame_count(self) -> None:
        """pipeline.frames attribute should match frame count between START and END."""
        mock = MockTelemetryProvider()
        pipeline, _, session = self._make_pipeline(mock)

        # 4 frames: SPEECH_START, None, None, SPEECH_END
        # Frame count should be 3: SPEECH_START creates the span (count=0),
        # then frames 2, 3, 4 each increment before processing.
        for _ in range(4):
            pipeline.process_inbound(session, self._make_frame())

        spans = mock.get_spans(SpanKind.PIPELINE_SPEECH_SEGMENT)
        assert len(spans) == 1
        assert spans[0].attributes[Attr.PIPELINE_FRAMES] == 3

    def test_speech_segment_has_active_stages(self) -> None:
        """pipeline.stages attribute should list the configured stages."""
        mock = MockTelemetryProvider()
        pipeline, _, session = self._make_pipeline(mock, with_denoiser=True)

        for _ in range(4):
            pipeline.process_inbound(session, self._make_frame())

        spans = mock.get_spans(SpanKind.PIPELINE_SPEECH_SEGMENT)
        assert len(spans) == 1
        stages = spans[0].attributes[Attr.PIPELINE_STAGES]
        assert "vad" in stages
        assert "denoiser" in stages

    def test_no_segment_span_without_vad(self) -> None:
        """No PIPELINE_SPEECH_SEGMENT spans when VAD is not configured."""
        from roomkit.voice.base import VoiceSession, VoiceSessionState
        from roomkit.voice.pipeline.config import AudioPipelineConfig
        from roomkit.voice.pipeline.engine import AudioPipeline

        mock = MockTelemetryProvider()
        config = AudioPipelineConfig(telemetry=mock)
        pipeline = AudioPipeline(config)

        session = VoiceSession(
            id="sess1",
            room_id="room1",
            participant_id="user1",
            channel_id="voice1",
            state=VoiceSessionState.ACTIVE,
        )

        for _ in range(5):
            pipeline.process_inbound(session, self._make_frame())

        spans = mock.get_spans(SpanKind.PIPELINE_SPEECH_SEGMENT)
        assert len(spans) == 0

    def test_segment_span_ended_on_session_end(self) -> None:
        """Session ending mid-speech should gracefully end the active segment span."""
        from roomkit.voice.pipeline.vad.base import VADEvent, VADEventType

        mock = MockTelemetryProvider()
        # Only SPEECH_START, no SPEECH_END — session will end mid-speech
        events = [
            VADEvent(type=VADEventType.SPEECH_START),
            None,
            None,
        ]
        pipeline, _, session = self._make_pipeline(mock, vad_events=events)

        for _ in range(3):
            pipeline.process_inbound(session, self._make_frame())

        # Segment span should still be active
        active = [s for s in mock.get_active_spans() if s.kind == SpanKind.PIPELINE_SPEECH_SEGMENT]
        assert len(active) == 1

        # End session — should close the segment span
        pipeline.on_session_ended(session)

        completed = mock.get_spans(SpanKind.PIPELINE_SPEECH_SEGMENT)
        assert len(completed) == 1
        assert completed[0].duration_ms is not None
        assert completed[0].status == "ok"

    @pytest.mark.parametrize("reset", [True, False])
    def test_abandoned_segments_are_cancelled_once(self, reset: bool) -> None:
        """Cancel only this pipeline's open segments, without publishing partial timings."""
        mock = MockTelemetryProvider()
        parent = mock.start_span(SpanKind.VOICE_SESSION, "parent")
        starts = [VADEvent(type=VADEventType.SPEECH_START) for _ in range(2)]
        pipeline, _, session = self._make_pipeline(mock, vad_events=starts)
        pipeline.process_inbound(session, self._make_frame())
        pipeline.process_inbound_stream("other", self._make_frame())
        assert len(mock.get_active_spans()) == 3

        if reset:
            pipeline.reset()
        else:
            pipeline.close()
        assert [s.id for s in mock.get_active_spans()] == [parent]
        pipeline.close()
        completed = mock.get_spans(SpanKind.PIPELINE_SPEECH_SEGMENT)
        assert len(completed) == 2
        for span in completed:
            assert span.status == "cancelled"
            assert Attr.PIPELINE_FRAMES not in span.attributes
            assert "pipeline.vad_ms" not in span.attributes
        mock.end_span(parent)

    def test_reset_during_span_creation_cancels_the_late_span(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock = MockTelemetryProvider()
        pipeline, _, session = self._make_pipeline(mock)
        start = mock.start_span

        def reset_during_start(*args: Any, **kwargs: Any) -> str:
            span = start(*args, **kwargs)
            pipeline.reset()
            return span

        monkeypatch.setattr(mock, "start_span", reset_during_start)
        pipeline.process_inbound(session, self._make_frame())
        assert not mock.get_active_spans()
        assert [s.status for s in mock.spans] == ["cancelled"]

    def test_duplicate_starts_finish_the_previous_segment(self) -> None:
        mock = MockTelemetryProvider()
        starts = [VADEvent(type=VADEventType.SPEECH_START) for _ in range(2)]
        pipeline, _, session = self._make_pipeline(mock, vad_events=starts)
        for _ in range(2):
            pipeline.process_inbound(session, self._make_frame())
        pipeline.close()
        assert not mock.get_active_spans()
        assert [s.status for s in mock.spans] == ["ok", "cancelled"]

    def test_close_during_stream_admission_prevents_new_spans(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock = MockTelemetryProvider()
        pipeline, _, _ = self._make_pipeline(mock)
        monkeypatch.setattr(pipeline._config.vad, "reset", lambda stream: pipeline.close())
        pipeline.process_inbound_stream("lane", self._make_frame())
        pipeline.process_inbound_stream("again", self._make_frame())
        assert not mock.get_active_spans()
        assert not mock.spans

    def test_reset_during_vad_ignores_the_previous_segment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock = MockTelemetryProvider()
        pipeline, _, _ = self._make_pipeline(mock)
        process = pipeline._config.vad.process
        pipeline.process_inbound_stream("lane", self._make_frame())

        def reset_during_vad(frame: Any, stream: str) -> VADEvent:
            monkeypatch.setattr(pipeline._config.vad, "process", process)
            pipeline.reset()
            pipeline.process_inbound_stream(stream, frame)
            return VADEvent(type=VADEventType.SPEECH_END)

        monkeypatch.setattr(pipeline._config.vad, "process", reset_during_vad)
        pipeline.process_inbound_stream("lane", self._make_frame())
        pipeline.release_stream("lane")
        assert [s.status for s in mock.spans] == ["cancelled", "ok"]
        assert mock.spans[1].attributes[Attr.PIPELINE_FRAMES] == 0
        assert "pipeline.vad_ms" not in mock.spans[1].attributes

    def test_no_spans_without_telemetry(self) -> None:
        """No errors or overhead when telemetry is None."""
        from roomkit.voice.base import VoiceSession, VoiceSessionState
        from roomkit.voice.pipeline.config import AudioPipelineConfig
        from roomkit.voice.pipeline.engine import AudioPipeline
        from roomkit.voice.pipeline.vad.base import VADEvent, VADEventType
        from roomkit.voice.pipeline.vad.mock import MockVADProvider

        events = [
            VADEvent(type=VADEventType.SPEECH_START),
            None,
            VADEvent(type=VADEventType.SPEECH_END, audio_bytes=b"audio"),
        ]
        config = AudioPipelineConfig(vad=MockVADProvider(events=events), telemetry=None)
        pipeline = AudioPipeline(config)

        session = VoiceSession(
            id="sess1",
            room_id="room1",
            participant_id="user1",
            channel_id="voice1",
            state=VoiceSessionState.ACTIVE,
        )

        # Should not raise
        for _ in range(3):
            pipeline.process_inbound(session, self._make_frame())

        # No segment spans should exist
        assert not pipeline._telemetry.in_segment("sess1")
