"""Proactive realtime requests identify a session and report actual injection."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch

import pytest

from roomkit import Access, HookResult, HookTrigger, Immediate, Queued, RoomKit, WaitForIdle
from roomkit.channels.realtime_voice import RealtimeVoiceChannel
from roomkit.core._reentrance import within_turn
from roomkit.delivery.base import DeliveryItem
from roomkit.delivery.worker import execute_delivery
from roomkit.store.base import ConversationStore
from roomkit.voice.realtime.mock import MockRealtimeProvider, MockRealtimeTransport


@asynccontextmanager
async def voice_room(count: int = 2, *, store: ConversationStore | None = None):
    provider = MockRealtimeProvider()
    channel = RealtimeVoiceChannel("voice", provider=provider, transport=MockRealtimeTransport())
    async with RoomKit(store=store) as kit:
        kit.register_channel(channel)
        await kit.create_room(room_id="r")
        await kit.attach_channel("r", "voice")
        sessions = [
            await channel.start_session("r", f"person-{i}", object()) for i in range(count)
        ]
        yield kit, channel, provider, sessions


@pytest.mark.parametrize("strategy", [Immediate(), WaitForIdle(buffer=0), Queued(buffer=0)])
async def test_exact_session_does_not_inject_other_sessions(strategy) -> None:
    async with voice_room() as (kit, _, provider, sessions):
        result = await kit.deliver(
            "r",
            "external result",
            channel_id="voice",
            session_id=sessions[0].id,
            strategy=strategy,
            idempotency_key="external:1",
        )
        assert result.status == "sent"
        assert result.session_ids == [sessions[0].id]
        assert provider.injected_texts == [(sessions[0].id, "external result", "user")]
        assert result.reason is None
        assert not result.turn_complete


async def test_queued_injection_preserves_order_when_binding_reads_finish_out_of_order() -> None:
    async with voice_room(1) as (kit, channel, provider, sessions):
        strategy = Queued(buffer=0.05)
        session_id = sessions[0].id
        first_read = asyncio.Event()
        draining = asyncio.Event()
        list_bindings = kit.store.list_bindings

        async def read_bindings(room_id):
            if not first_read.is_set():
                first_read.set()
                await draining.wait()
            return await list_bindings(room_id)

        async def wait_idle(*args, **kwargs):
            draining.set()

        async def deliver(text):
            return await kit.deliver(
                "r", text, channel_id="voice", session_id=session_id, strategy=strategy
            )

        with (
            patch.object(kit.store, "list_bindings", side_effect=read_bindings),
            patch.object(channel, "wait_idle", side_effect=wait_idle),
        ):
            async with asyncio.timeout(3), asyncio.TaskGroup() as calls:
                first = calls.create_task(deliver("first"))
                await first_read.wait()
                second = calls.create_task(deliver("second"))
        assert first.result().status == second.result().status == "sent"
        assert provider.injected_texts == [(session_id, "first\n\nsecond", "user")]


async def test_explicit_channel_requires_unambiguous_session() -> None:
    async with voice_room() as (kit, _, provider, _):
        result = await kit.deliver("r", "external result", channel_id="voice")
        assert result.status == "unavailable"
        assert result.reason == "ambiguous_voice_session"
        assert provider.injected_texts == []


async def test_unaddressed_room_delivery_preserves_fanout() -> None:
    async with voice_room() as (kit, _, provider, sessions):
        result = await kit.deliver("r", "announcement")
        assert result.status == "sent"
        assert result.session_ids == [s.id for s in sessions]
        assert len(provider.injected_texts) == 2


@pytest.mark.parametrize("strategy", [WaitForIdle(buffer=0), Queued(buffer=0)])
async def test_session_replacement_while_waiting_is_not_success(strategy) -> None:
    async with voice_room(1) as (kit, channel, provider, sessions):

        async def replace_session(*args) -> None:
            await channel.end_session(sessions[0])
            await channel.start_session("r", "replacement", object())

        with patch("roomkit.core.delivery._wait_for_voice_idle", side_effect=replace_session):
            result = await kit.deliver("r", "result", channel_id="voice", strategy=strategy)
        assert result.status == "unavailable"
        assert result.reason == "voice_session_replaced"
        assert provider.injected_texts == []


async def test_missing_session_in_direct_and_worker_paths() -> None:
    async with voice_room(0) as (kit, _, provider, _):
        direct = await kit.deliver("r", "result", channel_id="voice", session_id="gone")
        worker = await execute_delivery(
            kit,
            DeliveryItem(room_id="r", content="result", channel_id="voice", session_id="gone"),
        )
        assert direct.status == worker.status == "unavailable"
        assert direct.reason == worker.reason == "voice_session_unavailable"
        assert provider.injected_texts == []


async def test_injection_error_remains_unknown_without_blind_retry() -> None:
    async with voice_room(1) as (kit, _, provider, sessions):
        item = DeliveryItem(
            room_id="r",
            content="result",
            channel_id="voice",
            session_id=sessions[0].id,
            idempotency_key="external:1",
        )
        with patch.object(
            provider, "inject_text", new=AsyncMock(side_effect=ConnectionError("offline"))
        ):
            failed = await execute_delivery(kit, item)
        assert failed.status == "unknown"
        assert failed.reason == "voice_submission_unknown"
        assert failed.error.message == "offline"
        assert not failed.error.retryable
        retry = await execute_delivery(kit, item)
        assert retry.status == "unknown"
        assert retry.duplicate
        assert provider.injected_texts == []


@pytest.mark.parametrize("address", [[], ["missing-agent"]])
async def test_intelligence_address_never_becomes_direct_voice_injection(address) -> None:
    async with voice_room(1) as (kit, _, provider, _):
        first = await kit.deliver("r", "event", addressed_to=address, idempotency_key="k")
        replay = await kit.deliver("r", "event", addressed_to=address, idempotency_key="k")
        assert first.status == ("unavailable" if address else "sent")
        assert replay.duplicate and first.event_id == replay.event_id
        assert provider.injected_texts == []
        # Stored in the framework's publication namespace (RFC §22.1).
        event = await kit.store.get_event_by_idempotency_key(
            "r", "roomkit:publication:k", channel_id="voice"
        )
        assert event.addressed_to == address


async def test_voice_refusal_permissions_and_muting() -> None:
    async with voice_room(1) as (kit, _, provider, _):
        await kit.set_access("r", "voice", Access.NONE)
        denied = await kit.deliver("r", "denied", channel_id="voice")
        assert denied.status == "blocked"
        assert provider.injected_texts == []
        await kit.set_access("r", "voice", Access.READ_WRITE)
        await kit.mute("r", "voice")
        with patch.object(provider, "inject_text", wraps=provider.inject_text) as inject:
            silent = await kit.deliver("r", "context", channel_id="voice")
        assert silent.status == "sent"
        assert inject.call_args.kwargs["silent"] is True

        @kit.hook(HookTrigger.BEFORE_DELIVER)
        async def refuse(event, context):
            return HookResult.block("policy")

        refused = await kit.deliver("r", "refused", channel_id="voice")
        assert refused.status == "blocked"
        assert len(provider.injected_texts) == 1


async def test_a_delivery_keeps_the_depth_it_was_made_at_wherever_it_runs() -> None:
    """RMK-983: a delivery's depth is taken as ``deliver()`` is called. Run
    later in someone else's context (the worker, or a shared queue's drain
    inside work 4 deep), it is not raised to that context's depth, which
    would leave the model silent at the default max_chain_depth of 5."""
    async with voice_room(1) as (kit, _, provider, _):
        item = DeliveryItem(room_id="r", content="result", channel_id="voice", chain_depth=0)
        spy = patch.object(provider, "inject_text", wraps=provider.inject_text)
        with spy as inject, within_turn(4):
            outcome = await execute_delivery(kit, item)
        assert (outcome.status, inject.call_args.kwargs["silent"]) == ("sent", False)


@pytest.mark.parametrize(("depth", "silent"), [(3, False), (4, True)])
async def test_a_delivery_past_the_depth_limit_asks_the_model_nothing(
    depth: int, silent: bool
) -> None:
    """RMK-983: the model's answer to content 4 deep would be past the default
    max_chain_depth of 5, so the content joins its context silently."""
    async with voice_room(1) as (kit, _, provider, _):
        with patch.object(provider, "inject_text", wraps=provider.inject_text) as inject:
            outcome = await kit.deliver("r", "result", channel_id="voice", chain_depth=depth)
        assert (outcome.status, inject.call_args.kwargs["silent"]) == ("sent", silent)


async def test_session_ending_during_binding_lookup_is_never_injected() -> None:
    async with voice_room(1) as (kit, channel, provider, sessions):
        from roomkit.core._delivery_targets import deliver_to_realtime_voice
        from roomkit.core.delivery import DeliveryContext

        lookup = kit.store.list_bindings

        async def end_during_lookup(room_id):
            await channel.end_session(sessions[0])
            return await lookup(room_id)

        ctx = DeliveryContext(kit=kit, room_id="r", content="result", channel_id="voice")
        ctx._voice_sessions = sessions
        with patch.object(kit.store, "list_bindings", side_effect=end_during_lookup):
            result = await deliver_to_realtime_voice(channel, ctx)
        assert result.status == "unavailable"
        assert result.reason == "voice_session_replaced"
        assert provider.injected_texts == []


@pytest.mark.parametrize(
    "strategy", [WaitForIdle(buffer=0, playback_timeout=1), Queued(buffer=0, playback_timeout=1)]
)
async def test_busy_other_session_does_not_delay_selected_session(strategy) -> None:
    async with voice_room() as (kit, channel, provider, sessions):
        channel._idle_events[sessions[1].id].clear()
        result = await asyncio.wait_for(
            kit.deliver(
                "r", "result", channel_id="voice", session_id=sessions[0].id, strategy=strategy
            ),
            0.2,
        )
        assert result.status == "sent"
        assert result.reason is None
        assert provider.injected_texts == [(sessions[0].id, "result", "user")]


@pytest.mark.parametrize("change", ["detach", "access"])
async def test_fanout_preserves_successes_when_next_target_becomes_unavailable(change) -> None:
    async with voice_room() as (kit, _, provider, sessions):
        inject = provider.inject_text

        async def inject_then_change(*args, **kwargs):
            outcome = await inject(*args, **kwargs)
            if change == "detach":
                await kit.detach_channel("r", "voice")
            else:
                await kit.set_access("r", "voice", Access.NONE)
            return outcome

        with patch.object(provider, "inject_text", side_effect=inject_then_change):
            result = await kit.deliver("r", "announcement")
        assert result.status == ("unavailable" if change == "detach" else "blocked")
        assert result.session_ids == [sessions[0].id]
        assert provider.injected_texts == [(sessions[0].id, "announcement", "user")]
