"""Tests for resilience: circuit breaker, rate limiter, retry, transcoding, and timers."""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import pytest

from roomkit.channels.base import Channel
from roomkit.core.circuit_breaker import CircuitBreaker
from roomkit.core.event_router import EventRouter
from roomkit.core.exceptions import KitClosedError, ProviderDeliveryError
from roomkit.core.framework import RoomKit
from roomkit.core.rate_limiter import TokenBucketRateLimiter
from roomkit.core.retry import retry_with_backoff
from roomkit.core.transcoder import DefaultContentTranscoder
from roomkit.models.channel import (
    ChannelBinding,
    ChannelCapabilities,
    ChannelOutput,
    RateLimit,
    RetryPolicy,
)
from roomkit.models.context import RoomContext
from roomkit.models.delivery import InboundMessage, ProviderResult
from roomkit.models.enums import (
    ChannelCategory,
    ChannelMediaType,
    ChannelType,
    EventStatus,
    EventType,
    RoomStatus,
)
from roomkit.models.event import (
    AudioContent,
    ChannelData,
    CompositeContent,
    EventSource,
    RoomEvent,
    TextContent,
    VideoContent,
)
from roomkit.models.room import Room, RoomTimers
from roomkit.models.task import Observation, Task
from roomkit.providers.ai.base import AIResponse
from roomkit.store.memory import InMemoryStore
from tests.conftest import make_binding, make_event

# -- Helpers --


class StubChannel(Channel):
    channel_type = ChannelType.WEBSOCKET
    category = ChannelCategory.TRANSPORT

    def __init__(self, channel_id: str) -> None:
        super().__init__(channel_id)
        self.delivered: list[RoomEvent] = []

    async def handle_inbound(self, message: InboundMessage, context: RoomContext) -> RoomEvent:
        raise NotImplementedError

    async def deliver(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        self.delivered.append(event)
        return ChannelOutput.empty()


class FailingChannel(Channel):
    """Channel that raises on deliver."""

    channel_type = ChannelType.WEBSOCKET
    category = ChannelCategory.TRANSPORT

    def __init__(self, channel_id: str, fail_count: int = 999) -> None:
        super().__init__(channel_id)
        self._fail_count = fail_count
        self._attempt = 0

    async def handle_inbound(self, message: InboundMessage, context: RoomContext) -> RoomEvent:
        raise NotImplementedError

    async def deliver(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        self._attempt += 1
        if self._attempt <= self._fail_count:
            raise RuntimeError(f"fail #{self._attempt}")
        return ChannelOutput.empty()


def _make_context(bindings: list[ChannelBinding]) -> RoomContext:
    return RoomContext(room=Room(id="test-room"), bindings=bindings)


# ============================================================================
# D1: Content Transcoding
# ============================================================================


class TestAudioTranscoding:
    async def test_audio_passthrough_when_supported(self) -> None:
        transcoder = DefaultContentTranscoder()
        content = AudioContent(url="https://a.mp3", transcript="hello")
        source = make_binding("ch1", media_types=[ChannelMediaType.AUDIO])
        target = make_binding("ch2", media_types=[ChannelMediaType.AUDIO])
        result = await transcoder.transcode(content, source, target)
        assert isinstance(result, AudioContent)

    async def test_audio_with_transcript_transcodes_to_text(self) -> None:
        transcoder = DefaultContentTranscoder()
        content = AudioContent(url="https://a.mp3", transcript="hello world")
        source = make_binding("ch1", media_types=[ChannelMediaType.AUDIO])
        target = make_binding("ch2", media_types=[ChannelMediaType.TEXT])
        result = await transcoder.transcode(content, source, target)
        assert isinstance(result, TextContent)
        assert result.body == "hello world"

    async def test_audio_without_transcript_uses_url(self) -> None:
        transcoder = DefaultContentTranscoder()
        content = AudioContent(url="https://a.mp3")
        source = make_binding("ch1", media_types=[ChannelMediaType.AUDIO])
        target = make_binding("ch2", media_types=[ChannelMediaType.TEXT])
        result = await transcoder.transcode(content, source, target)
        assert isinstance(result, TextContent)
        assert "https://a.mp3" in result.body


class TestVideoTranscoding:
    async def test_video_passthrough_when_supported(self) -> None:
        transcoder = DefaultContentTranscoder()
        content = VideoContent(url="https://v.mp4")
        source = make_binding("ch1", media_types=[ChannelMediaType.VIDEO])
        target = make_binding("ch2", media_types=[ChannelMediaType.VIDEO])
        result = await transcoder.transcode(content, source, target)
        assert isinstance(result, VideoContent)

    async def test_video_transcodes_to_text(self) -> None:
        transcoder = DefaultContentTranscoder()
        content = VideoContent(url="https://v.mp4")
        source = make_binding("ch1", media_types=[ChannelMediaType.VIDEO])
        target = make_binding("ch2", media_types=[ChannelMediaType.TEXT])
        result = await transcoder.transcode(content, source, target)
        assert isinstance(result, TextContent)
        assert "https://v.mp4" in result.body


class TestCompositeTranscoding:
    async def test_composite_flattens_to_text(self) -> None:
        transcoder = DefaultContentTranscoder()
        content = CompositeContent(parts=[TextContent(body="part1"), TextContent(body="part2")])
        source = make_binding("ch1", media_types=[ChannelMediaType.TEXT])
        target = make_binding("ch2", media_types=[ChannelMediaType.TEXT])
        result = await transcoder.transcode(content, source, target)
        assert isinstance(result, TextContent)
        assert "part1" in result.body
        assert "part2" in result.body

    async def test_composite_with_audio_parts(self) -> None:
        transcoder = DefaultContentTranscoder()
        content = CompositeContent(
            parts=[
                TextContent(body="text part"),
                AudioContent(url="https://a.mp3", transcript="audio text"),
            ]
        )
        source = make_binding("ch1", media_types=[ChannelMediaType.TEXT, ChannelMediaType.AUDIO])
        target = make_binding("ch2", media_types=[ChannelMediaType.TEXT])
        result = await transcoder.transcode(content, source, target)
        # All parts become text, so result should be flattened TextContent
        assert isinstance(result, TextContent)
        assert "text part" in result.body
        assert "audio text" in result.body

    async def test_composite_empty_parts_returns_none(self) -> None:
        """Composite with no transcodable parts returns None.

        Uses model_construct to bypass the non-empty validation so we can
        test the transcoder's handling of an empty-parts edge case.
        """
        transcoder = DefaultContentTranscoder()
        content = CompositeContent.model_construct(type="composite", parts=[])
        source = make_binding("ch1")
        target = make_binding("ch2")
        result = await transcoder.transcode(content, source, target)
        assert result is None


class TestTranscodingFailureInRouter:
    async def test_transcode_failure_skips_delivery(self) -> None:
        """When transcoding returns None, delivery is skipped and error recorded."""
        ch1 = StubChannel("ch1")
        ch2 = StubChannel("ch2")
        router = EventRouter(channels={"ch1": ch1, "ch2": ch2})

        b1 = ChannelBinding(
            channel_id="ch1",
            room_id="test-room",
            channel_type=ChannelType.EMAIL,
            capabilities=ChannelCapabilities(
                media_types=[ChannelMediaType.TEXT, ChannelMediaType.VIDEO]
            ),
        )
        b2 = ChannelBinding(
            channel_id="ch2",
            room_id="test-room",
            channel_type=ChannelType.SMS,
            capabilities=ChannelCapabilities(media_types=[ChannelMediaType.TEXT]),
        )

        # CompositeContent with empty parts → None from transcoder
        # Use model_construct to bypass validation for this edge-case test
        empty_composite = CompositeContent.model_construct(type="composite", parts=[])
        event = RoomEvent.model_construct(
            id="test-id",
            room_id="test-room",
            type=EventType.MESSAGE,
            source=EventSource(channel_id="ch1", channel_type=ChannelType.EMAIL),
            content=empty_composite,
            status=EventStatus.PENDING,
            visibility="all",
            index=0,
            chain_depth=0,
            metadata={},
            channel_data=ChannelData(),
            delivery_results={},
        )
        result = await router.broadcast(event, b1, _make_context([b1, b2]))
        assert "ch2" in result.errors
        assert result.errors["ch2"] == "transcoding_failed"
        assert len(ch2.delivered) == 0


# ============================================================================
# D2: Provider ABC Enhancements
# ============================================================================


class TestProviderABCEnhancements:
    def test_ai_response_with_tasks(self) -> None:
        task = Task(id="t1", room_id="r1", title="Test task")
        obs = Observation(id="o1", room_id="r1", channel_id="ch1", content="obs")
        resp = AIResponse(content="hello", tasks=[task], observations=[obs])
        assert resp.tasks == [task]
        assert resp.observations == [obs]


# ============================================================================
# D3: Retry
# ============================================================================


class TestRetryWithBackoff:
    async def test_succeeds_on_first_attempt(self) -> None:
        fn = AsyncMock(return_value="ok")
        policy = RetryPolicy(max_retries=3, base_delay_seconds=0.001)
        result = await retry_with_backoff(fn, policy)
        assert result == "ok"
        assert fn.call_count == 1

    async def test_succeeds_on_second_attempt(self) -> None:
        fn = AsyncMock(side_effect=[RuntimeError("fail"), "ok"])
        policy = RetryPolicy(max_retries=3, base_delay_seconds=0.001)
        result = await retry_with_backoff(fn, policy)
        assert result == "ok"
        assert fn.call_count == 2

    async def test_exhausted_raises_last_exception(self) -> None:
        fn = AsyncMock(side_effect=RuntimeError("always fails"))
        policy = RetryPolicy(max_retries=2, base_delay_seconds=0.001)
        with pytest.raises(RuntimeError, match="always fails"):
            await retry_with_backoff(fn, policy)
        assert fn.call_count == 3  # 1 initial + 2 retries

    async def test_zero_retries_raises_immediately(self) -> None:
        fn = AsyncMock(side_effect=RuntimeError("fail"))
        policy = RetryPolicy(max_retries=0)
        with pytest.raises(RuntimeError, match="fail"):
            await retry_with_backoff(fn, policy)
        assert fn.call_count == 1


# ============================================================================
# D3: Circuit Breaker
# ============================================================================


class TestCircuitBreaker:
    def test_starts_closed(self) -> None:
        cb = CircuitBreaker()
        assert cb.is_closed
        assert not cb.is_open
        assert cb.allow_request()

    def test_opens_after_threshold(self) -> None:
        cb = CircuitBreaker(failure_threshold=3)
        cb.record_failure()
        cb.record_failure()
        assert cb.is_closed  # not yet
        cb.record_failure()
        assert cb.is_open
        assert not cb.allow_request()

    def test_success_resets_failure_count(self) -> None:
        cb = CircuitBreaker(failure_threshold=3)
        cb.record_failure()
        cb.record_failure()
        cb.record_success()
        cb.record_failure()  # only 1 now
        assert cb.is_closed

    def test_reset_closes_breaker(self) -> None:
        cb = CircuitBreaker(failure_threshold=1)
        cb.record_failure()
        assert cb.is_open
        cb.reset()
        assert cb.is_closed

    def test_half_open_after_recovery_timeout(self) -> None:
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.01)
        cb.record_failure()
        assert cb.is_open
        time.sleep(0.02)
        assert cb.is_half_open
        assert cb.allow_request()  # probe allowed

    def test_half_open_success_closes(self) -> None:
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.01)
        cb.record_failure()
        time.sleep(0.02)
        assert cb.is_half_open
        cb.record_success()
        assert cb.is_closed


# ============================================================================
# D3: Rate Limiter
# ============================================================================


class TestTokenBucketRateLimiter:
    def test_allows_within_limit(self) -> None:
        rl = TokenBucketRateLimiter()
        limit = RateLimit(max_per_second=10.0)
        assert rl.acquire("ch1", limit) is True

    def test_blocks_over_limit(self) -> None:
        rl = TokenBucketRateLimiter()
        limit = RateLimit(max_per_second=1.0)
        assert rl.acquire("ch1", limit) is True
        assert rl.acquire("ch1", limit) is False

    def test_infinite_rate_always_allows(self) -> None:
        rl = TokenBucketRateLimiter()
        limit = RateLimit()  # no limits set → infinite rate
        for _ in range(100):
            assert rl.acquire("ch1", limit) is True

    def test_per_minute_rate(self) -> None:
        rl = TokenBucketRateLimiter()
        limit = RateLimit(max_per_minute=60.0)  # = 1/s
        assert rl.acquire("ch1", limit) is True
        assert rl.acquire("ch1", limit) is False

    def test_per_hour_rate(self) -> None:
        rl = TokenBucketRateLimiter()
        limit = RateLimit(max_per_hour=3600.0)  # = 1/s
        assert rl.acquire("ch1", limit) is True
        assert rl.acquire("ch1", limit) is False

    async def test_wait_blocks_until_token(self) -> None:
        rl = TokenBucketRateLimiter()
        limit = RateLimit(max_per_second=100.0)
        # Drain the token
        rl.acquire("ch1", limit)
        # wait should eventually complete (token refills quickly at 100/s)
        await rl.wait("ch1", limit)

    async def test_wait_infinite_returns_immediately(self) -> None:
        rl = TokenBucketRateLimiter()
        limit = RateLimit()
        await rl.wait("ch1", limit)  # should return immediately


# ============================================================================
# D3: Router Resilience Wiring
# ============================================================================


class TestRouterCircuitBreaker:
    async def test_circuit_breaker_open_skips_delivery(self) -> None:
        ch1 = StubChannel("ch1")
        ch2 = StubChannel("ch2")
        router = EventRouter(channels={"ch1": ch1, "ch2": ch2})

        # Trip the breaker manually
        breaker = router._get_breaker("ch2")
        for _ in range(5):
            breaker.record_failure()
        assert breaker.is_open

        b1 = make_binding("ch1")
        b2 = ChannelBinding(
            channel_id="ch2",
            room_id="test-room",
            channel_type=ChannelType.WEBSOCKET,
            category=ChannelCategory.TRANSPORT,
        )

        event = make_event(channel_id="ch1")
        result = await router.broadcast(event, b1, _make_context([b1, b2]))
        assert result.errors.get("ch2") == "circuit_breaker_open"
        assert len(ch2.delivered) == 0

    async def test_circuit_breaker_records_success(self) -> None:
        ch1 = StubChannel("ch1")
        ch2 = StubChannel("ch2")
        router = EventRouter(channels={"ch1": ch1, "ch2": ch2})

        b1 = make_binding("ch1")
        b2 = ChannelBinding(
            channel_id="ch2",
            room_id="test-room",
            channel_type=ChannelType.WEBSOCKET,
            category=ChannelCategory.TRANSPORT,
        )

        event = make_event(channel_id="ch1")
        await router.broadcast(event, b1, _make_context([b1, b2]))
        breaker = router._get_breaker("ch2")
        assert breaker.is_closed

    async def test_circuit_breaker_records_failure(self) -> None:
        ch1 = StubChannel("ch1")
        ch2 = FailingChannel("ch2")
        router = EventRouter(channels={"ch1": ch1, "ch2": ch2})

        b1 = make_binding("ch1")
        b2 = ChannelBinding(
            channel_id="ch2",
            room_id="test-room",
            channel_type=ChannelType.WEBSOCKET,
            category=ChannelCategory.TRANSPORT,
        )

        event = make_event(channel_id="ch1")
        await router.broadcast(event, b1, _make_context([b1, b2]))
        breaker = router._get_breaker("ch2")
        assert breaker._failure_count == 1

    @pytest.mark.parametrize(
        ("declared", "opens"),
        [(False, False), (True, True), (None, True)],
        ids=["final", "retryable", "undeclared"],
    )
    async def test_only_a_refusal_that_may_be_retried_counts(
        self, declared: bool | None, opens: bool
    ) -> None:
        """RFC §13.1: a refusal its provider declares final (``retryable``
        false, a wrong number) says nothing of the provider, and the breaker
        is shared by every room on the channel: five of them leave it
        closed. Five that may be retried, a 5xx, open it (RMK-2413)."""
        metadata = {"code": "400"} if declared is None else {"code": "400", "retryable": declared}

        class RefusingChannel(StubChannel):
            async def deliver(
                self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
            ) -> ChannelOutput:
                self.delivered.append(event)
                if len(self.delivered) <= 5:
                    raise ProviderDeliveryError(
                        ProviderResult(success=False, error="refused", metadata=metadata)
                    )
                return ChannelOutput.empty()

        ch2 = RefusingChannel("ch2")
        router = EventRouter(channels={"ch1": StubChannel("ch1"), "ch2": ch2})
        b1 = make_binding("ch1")
        b2 = make_binding("ch2")
        results = [
            await router.broadcast(make_event(channel_id="ch1"), b1, _make_context([b1, b2]))
            for _ in range(6)
        ]
        assert [result.errors.get("ch2") for result in results] == ["refused"] * 5 + [
            "circuit_breaker_open" if opens else None
        ]
        assert len(ch2.delivered) == (5 if opens else 6)


class TestRouterRetry:
    async def test_retry_on_delivery_failure(self) -> None:
        """Delivery retries when retry_policy is set and channel fails then succeeds."""
        ch1 = StubChannel("ch1")
        ch2 = FailingChannel("ch2", fail_count=1)  # fails once, then succeeds
        router = EventRouter(channels={"ch1": ch1, "ch2": ch2})

        b1 = make_binding("ch1")
        b2 = ChannelBinding(
            channel_id="ch2",
            room_id="test-room",
            channel_type=ChannelType.WEBSOCKET,
            category=ChannelCategory.TRANSPORT,
            retry_policy=RetryPolicy(max_retries=3, base_delay_seconds=0.001),
        )

        event = make_event(channel_id="ch1")
        result = await router.broadcast(event, b1, _make_context([b1, b2]))
        assert "ch2" in result.delivery_outputs
        assert "ch2" not in result.errors

    async def test_no_retry_when_policy_absent(self) -> None:
        """Without retry_policy, single failure is recorded as error."""
        ch1 = StubChannel("ch1")
        ch2 = FailingChannel("ch2")
        router = EventRouter(channels={"ch1": ch1, "ch2": ch2})

        b1 = make_binding("ch1")
        b2 = ChannelBinding(
            channel_id="ch2",
            room_id="test-room",
            channel_type=ChannelType.WEBSOCKET,
            category=ChannelCategory.TRANSPORT,
        )

        event = make_event(channel_id="ch1")
        result = await router.broadcast(event, b1, _make_context([b1, b2]))
        assert "ch2" in result.errors


class TestRouterRateLimit:
    async def test_rate_limited_delivery_still_succeeds(self) -> None:
        """Rate-limited channel waits for token then delivers."""
        ch1 = StubChannel("ch1")
        ch2 = StubChannel("ch2")
        router = EventRouter(channels={"ch1": ch1, "ch2": ch2})

        b1 = make_binding("ch1")
        b2 = ChannelBinding(
            channel_id="ch2",
            room_id="test-room",
            channel_type=ChannelType.WEBSOCKET,
            category=ChannelCategory.TRANSPORT,
            rate_limit=RateLimit(max_per_second=100.0),
        )

        event = make_event(channel_id="ch1")
        result = await router.broadcast(event, b1, _make_context([b1, b2]))
        assert "ch2" in result.delivery_outputs
        assert len(ch2.delivered) == 1


# ============================================================================
# D4: Room Timers
# ============================================================================


def _ago(seconds: int) -> datetime:
    return datetime.now(UTC) - timedelta(seconds=seconds)


async def _rewrite(
    kit: RoomKit, room: Room, *, timers: dict[str, Any] | None = None, **fields: Any
) -> None:
    """Write *room* with *fields* and its *timers* changed: a room a store
    returns is its snapshot, changed by a copy and a write (RFC §14.4)."""
    if timers is not None:
        fields["timers"] = room.timers.model_copy(update=timers)
    await kit.store.update_room(room.model_copy(update=fields))


class _FailsOnOne(InMemoryStore):
    """A store whose read of the room ``r1`` raises *failure* while failing."""

    def __init__(self, failure: Exception) -> None:
        super().__init__()
        self.failure = failure
        self.failing = False

    async def get_room(self, room_id: str) -> Room | None:
        if self.failing and room_id == "r1":
            raise self.failure
        return await super().get_room(room_id)


class _ListsANulRoom(InMemoryStore):
    """A store whose listing of rooms holds, first, a room whose id holds a
    NUL character: no store writes one (RMK-2564), but a store written
    before may list it."""

    async def find_rooms(self, *args: Any, **kwargs: Any) -> list[Room]:
        rooms = await super().find_rooms(*args, **kwargs)
        return [Room(id="\x00__delivery__:r1"), *rooms] if kwargs.get("offset") == 0 else rooms


class TestRoomTimers:
    async def _make_kit(self) -> tuple:
        kit = RoomKit()
        return kit

    async def test_active_room_stays_active_within_threshold(self) -> None:
        kit = await self._make_kit()
        room = await kit.create_room("r1")
        await _rewrite(
            kit,
            room,
            timers={"inactive_after_seconds": 3600, "last_activity_at": datetime.now(UTC)},
        )

        result = await kit.check_room_timers("r1")
        assert result.status == RoomStatus.ACTIVE

    async def test_inactive_room_transitions_to_paused(self) -> None:
        kit = await self._make_kit()
        room = await kit.create_room("r1")
        await _rewrite(
            kit, room, timers={"inactive_after_seconds": 60, "last_activity_at": _ago(120)}
        )

        result = await kit.check_room_timers("r1")
        assert result.status == RoomStatus.PAUSED

    async def test_paused_room_transitions_to_closed(self) -> None:
        kit = await self._make_kit()
        room = await kit.create_room("r1")
        await _rewrite(
            kit,
            room,
            status=RoomStatus.PAUSED,
            paused_at=_ago(120),
            timers={"closed_after_seconds": 60},
        )

        result = await kit.check_room_timers("r1")
        assert result.status == RoomStatus.CLOSED
        assert result.closed_at is not None

    async def test_an_active_room_never_closes_without_pausing(self) -> None:
        """RFC §5.1: the close timer counts from ``paused_at``, so an ACTIVE
        room with a close timer and no inactivity timer stays ACTIVE."""
        kit = await self._make_kit()
        room = await kit.create_room("r1")
        await _rewrite(
            kit, room, timers={"closed_after_seconds": 60, "last_activity_at": _ago(120)}
        )

        result = await kit.check_room_timers("r1")
        assert result.status == RoomStatus.ACTIVE

    async def test_closed_room_stays_closed(self) -> None:
        kit = await self._make_kit()
        room = await kit.create_room("r1")
        await _rewrite(
            kit,
            room,
            status=RoomStatus.CLOSED,
            timers={"inactive_after_seconds": 1, "last_activity_at": _ago(3600)},
        )

        result = await kit.check_room_timers("r1")
        assert result.status == RoomStatus.CLOSED

    async def test_no_timers_configured(self) -> None:
        kit = await self._make_kit()
        await kit.create_room("r1")
        result = await kit.check_room_timers("r1")
        assert result.status == RoomStatus.ACTIVE

    async def test_check_all_timers_returns_transitioned(self) -> None:
        kit = await self._make_kit()

        # r1: should pause
        r1 = await kit.create_room("r1")
        await _rewrite(
            kit, r1, timers={"inactive_after_seconds": 60, "last_activity_at": _ago(120)}
        )

        # r2: should stay active
        r2 = await kit.create_room("r2")
        await _rewrite(
            kit, r2, timers={"inactive_after_seconds": 3600, "last_activity_at": datetime.now(UTC)}
        )

        transitioned = await kit.check_all_timers()
        ids = [r.id for r in transitioned]
        assert "r1" in ids
        assert "r2" not in ids

    async def test_check_all_timers_goes_on_past_a_room_id_holding_nul(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A listed room whose id holds a NUL character takes no room lock
        (RFC §13.5): it is logged, and every other room is still checked."""
        kit = RoomKit(store=_ListsANulRoom())
        due = {"inactive_after_seconds": 60, "last_activity_at": _ago(120)}
        r1 = await kit.create_room("r1")
        await _rewrite(kit, r1, timers=due)

        with caplog.at_level(logging.WARNING, logger="roomkit.framework"):
            transitioned = await kit.check_all_timers()

        assert [room.id for room in transitioned] == ["r1"]
        assert "NUL" in caplog.text
        await kit.close()

    async def test_check_all_timers_goes_on_past_a_room_that_fails(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A store's failure on one room, as a room deleted since it was
        listed, stops no other room's check: it is logged."""
        store = _FailsOnOne(RuntimeError("the shard is down"))
        kit = RoomKit(store=store)
        due = {"inactive_after_seconds": 60, "last_activity_at": _ago(120)}
        for room_id in ("r1", "r2"):
            await _rewrite(kit, await kit.create_room(room_id), timers=due)

        store.failing = True
        with caplog.at_level(logging.WARNING, logger="roomkit.framework"):
            transitioned = await kit.check_all_timers()
        store.failing = False

        assert [room.id for room in transitioned] == ["r2"]
        assert "the shard is down" in caplog.text
        await kit.close()

    async def test_the_kit_s_close_stops_a_sweep(self) -> None:
        store = _FailsOnOne(KitClosedError())
        kit = RoomKit(store=store)
        due = {"inactive_after_seconds": 60, "last_activity_at": _ago(120)}
        await _rewrite(kit, await kit.create_room("r1"), timers=due)

        store.failing = True
        with pytest.raises(KitClosedError):
            await kit.check_all_timers()
        store.failing = False
        await kit.close()

    async def test_check_all_timers_reaches_every_room_past_a_page(self) -> None:
        """RMK-1009: a sweep transitions every room due, past the 100 a store
        read returns by default; it stopped at the first 100 per status."""
        kit = await self._make_kit()
        for i in range(150):
            room = await kit.create_room(f"r{i}")
            await _rewrite(
                kit, room, timers={"inactive_after_seconds": 60, "last_activity_at": _ago(120)}
            )

        transitioned = await kit.check_all_timers()

        assert len({room.id for room in transitioned}) == 150
        await kit.close()

    async def test_check_all_timers_paused_to_closed(self) -> None:
        kit = await self._make_kit()

        r1 = await kit.create_room("r1")
        await _rewrite(
            kit,
            r1,
            status=RoomStatus.PAUSED,
            paused_at=_ago(120),
            timers={"closed_after_seconds": 60},
        )

        transitioned = await kit.check_all_timers()
        assert len(transitioned) == 1
        assert transitioned[0].status == RoomStatus.CLOSED

    async def test_create_room_with_timers_stores_them(self) -> None:
        kit = await self._make_kit()
        room = await kit.create_room(
            "r1", timers=RoomTimers(inactive_after_seconds=300, closed_after_seconds=3600)
        )
        assert room.timers.inactive_after_seconds == 300
        assert room.timers.closed_after_seconds == 3600
        # Persisted, not just returned
        stored = await kit.get_room("r1")
        assert stored.timers.closed_after_seconds == 3600

    async def test_create_room_with_timers_respects_explicit_activity(self) -> None:
        kit = await self._make_kit()
        stamp = datetime.now(UTC) - timedelta(seconds=42)
        room = await kit.create_room(
            "r1",
            timers=RoomTimers(inactive_after_seconds=300, last_activity_at=stamp),
        )
        assert room.timers.last_activity_at == stamp

    async def test_create_room_without_timers_has_inert_defaults(self) -> None:
        kit = await self._make_kit()
        room = await kit.create_room("r1")
        assert room.timers.last_activity_at is None
        assert room.timers.inactive_after_seconds is None

    async def test_create_room_with_timers_is_wired_to_checks(self) -> None:
        """End-to-end: timers passed at creation actually drive transitions."""
        kit = await self._make_kit()
        await kit.create_room(
            "r1",
            timers=RoomTimers(
                inactive_after_seconds=60,
                last_activity_at=datetime.now(UTC) - timedelta(seconds=120),
            ),
        )
        result = await kit.check_room_timers("r1")
        assert result.status == RoomStatus.PAUSED

    async def test_set_room_timers_on_a_room_with_no_activity_records_none(self) -> None:
        """RFC §5.1: its inactivity counts from its creation, not from the call."""
        kit = await self._make_kit()
        await kit.create_room("r1")
        room = await kit.set_room_timers(
            "r1", RoomTimers(inactive_after_seconds=300, closed_after_seconds=3600)
        )
        assert room.timers.inactive_after_seconds == 300
        assert room.timers.last_activity_at is None

    async def test_set_room_timers_preserves_existing_activity(self) -> None:
        """Changing thresholds on a live room must not reset the idle clock."""
        kit = await self._make_kit()
        room = await kit.create_room("r1")
        stamp = datetime.now(UTC) - timedelta(seconds=90)
        await _rewrite(kit, room, timers={"last_activity_at": stamp})

        updated = await kit.set_room_timers("r1", RoomTimers(closed_after_seconds=7200))
        assert updated.timers.closed_after_seconds == 7200
        assert updated.timers.last_activity_at == stamp

    async def test_set_room_timers_respects_explicit_activity(self) -> None:
        kit = await self._make_kit()
        await kit.create_room("r1")
        stamp = datetime.now(UTC) - timedelta(seconds=10)
        updated = await kit.set_room_timers(
            "r1", RoomTimers(inactive_after_seconds=300, last_activity_at=stamp)
        )
        assert updated.timers.last_activity_at == stamp


# ============================================================================
# D4: ON_ROOM_PAUSED hook trigger
# ============================================================================


# ============================================================================
# D2: RetryPolicy model
# ============================================================================


class TestRetryPolicyModel:
    def test_retry_policy_on_binding(self) -> None:
        binding = ChannelBinding(
            channel_id="ch1",
            room_id="r1",
            channel_type=ChannelType.SMS,
            retry_policy=RetryPolicy(max_retries=2),
        )
        assert binding.retry_policy is not None
        assert binding.retry_policy.max_retries == 2
