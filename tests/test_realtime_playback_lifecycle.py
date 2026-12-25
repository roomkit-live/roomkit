"""Transport drain and SIP playback are distinct from model generation end."""

from __future__ import annotations

import asyncio

import pytest

from roomkit import HookExecution, HookTrigger, RoomKit
from roomkit.channels.realtime_voice import RealtimeVoiceChannel
from roomkit.voice.realtime.mock import MockRealtimeProvider, MockRealtimeTransport


@pytest.mark.parametrize("next_response", [False, True])
async def test_idle_follows_audio_drain_for_the_latest_response(next_response: bool) -> None:
    provider, transport = MockRealtimeProvider(), MockRealtimeTransport()
    entered = [asyncio.Event(), asyncio.Event()]
    resume = [asyncio.Event(), asyncio.Event()]
    delivered: list[bytes] = []
    calls = 0

    async def send(session, audio):
        nonlocal calls
        index = calls
        calls += 1
        entered[index].set()
        await resume[index].wait()
        delivered.append(audio)

    transport.send_audio = send
    channel = RealtimeVoiceChannel("rt", provider=provider, transport=transport)
    active = await channel.start_session("r", "p", object())
    try:
        await provider.simulate_response_start(active)
        await provider.simulate_audio(active, b"\x01\x00" * 480)
        await asyncio.wait_for(entered[0].wait(), 1)
        await provider.simulate_response_end(active)
        with pytest.raises(TimeoutError):
            await channel.wait_idle("r", timeout=0.01)
        if next_response:
            await provider.simulate_response_start(active)
            await provider.simulate_audio(active, b"\x02\x00" * 480)
            await provider.simulate_response_end(active)
        resume[0].set()
        if next_response:
            await asyncio.wait_for(entered[1].wait(), 1)
            with pytest.raises(TimeoutError):
                await channel.wait_idle("r", timeout=0.01)
            resume[1].set()
        await channel.wait_idle("r", timeout=1)
        assert len(delivered) == (2 if next_response else 1)
    finally:
        for gate in resume:
            gate.set()
        await channel.close()


@pytest.mark.parametrize("late_end", [False, True])
@pytest.mark.parametrize("new_response", [False, True])
async def test_tool_response_waits_for_acknowledgement_before_idle(late_end, new_response) -> None:
    provider, transport = MockRealtimeProvider(), MockRealtimeTransport()
    entered, release, submitted = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def handler(name, args):
        entered.set()
        await release.wait()
        return {"status": "accepted"}

    original_submit = provider.submit_tool_result

    async def submit(*args):
        await original_submit(*args)
        submitted.set()

    provider.submit_tool_result = submit
    channel = RealtimeVoiceChannel(
        "rt", provider=provider, transport=transport, tool_handler=handler
    )
    session = await channel.start_session("r", "p", object())
    try:
        await provider.simulate_tool_call(session, "call-1", "delegate", {})
        await asyncio.wait_for(entered.wait(), 1)
        # Either order is possible: a tool may finish before its original response.
        if not late_end:
            await provider.simulate_response_end(session)
        with pytest.raises(TimeoutError):
            await channel.wait_idle("r", timeout=0.01)
        release.set()
        await asyncio.wait_for(submitted.wait(), 1)
        if late_end:
            # A final transcript can summarize narration emitted before the tool.
            await provider.simulate_transcription(session, "Let me check", "assistant", True)
            await provider.simulate_response_end(session)
        with pytest.raises(TimeoutError):
            await channel.wait_idle("r", timeout=0.01)
        # Some providers continue the same response; others start another one.
        if new_response:
            await provider.simulate_response_start(session)
        await provider.simulate_audio(session, b"\x00\x20" * 480)
        with pytest.raises(TimeoutError):
            await channel.wait_idle("r", timeout=0.01)
        await provider.simulate_response_end(session)
        if not new_response:
            # Audio in an old response cannot identify a new tool continuation.
            # WaitForIdle's existing timeout is the fallback for providers
            # that resume without reporting a fresh response boundary.
            with pytest.raises(TimeoutError):
                await channel.wait_idle("r", timeout=0.01)
            await provider.simulate_response_start(session)
            await provider.simulate_response_end(session)
        await channel.wait_idle("r", timeout=1)
    finally:
        release.set()
        await channel.close()
    assert not channel._tool_calls.busy(session.id)


@pytest.mark.parametrize("cancel", [False, True])
async def test_received_tool_is_busy_while_transcription_hook_blocks(cancel) -> None:
    provider, transport = MockRealtimeProvider(), MockRealtimeTransport()
    entered, release, handled = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def handler(name, args):
        handled.set()
        return "{}"

    kit = RoomKit()
    channel = RealtimeVoiceChannel(
        "rt", provider=provider, transport=transport, tool_handler=handler
    )
    kit.register_channel(channel)
    await kit.create_room(room_id="r")
    await kit.attach_channel("r", "rt")

    @kit.hook(HookTrigger.ON_TRANSCRIPTION, HookExecution.SYNC)
    async def blocked(event, context):
        entered.set()
        await release.wait()

    session = await channel.start_session("r", "p", object())
    try:
        await provider.simulate_transcription(session, "Delegate this", "user", True)
        await asyncio.wait_for(entered.wait(), 1)
        await provider.simulate_tool_call(session, "call-1", "delegate", {})
        with pytest.raises(TimeoutError):
            await channel.wait_idle("r", timeout=0.01)
        assert not handled.is_set()
        if cancel:
            task = next(t for t in channel._scheduled_tasks if "rt_tool_call:" in t.get_name())
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            assert not channel._tool_calls.busy(session.id)
        release.set()
        if not cancel:
            await asyncio.wait_for(handled.wait(), 1)
    finally:
        release.set()
        await kit.close()
    assert channel._tool_calls.settled(session.id)


async def test_audio_of_first_tool_ack_does_not_release_second_tool_result() -> None:
    provider = MockRealtimeProvider()
    releases = {name: asyncio.Event() for name in ["a", "b"]}
    submitted = {name: asyncio.Event() for name in ["a", "b"]}

    async def handler(name, args):
        await releases[name].wait()
        return "{}"

    original_submit = provider.submit_tool_result

    async def submit(session, call_id, result):
        await original_submit(session, call_id, result)
        submitted[call_id].set()

    provider.submit_tool_result = submit
    channel = RealtimeVoiceChannel(
        "rt", provider=provider, transport=MockRealtimeTransport(), tool_handler=handler
    )
    session = await channel.start_session("r", "p", object())
    try:
        for name in ["a", "b"]:
            await provider.simulate_tool_call(session, name, name, {})
        releases["a"].set()
        await asyncio.wait_for(submitted["a"].wait(), 1)
        await provider.simulate_response_start(session)
        releases["b"].set()
        await asyncio.wait_for(submitted["b"].wait(), 1)
        # This is still A's response, already started before B was submitted.
        await provider.simulate_audio(session, b"\x00\x20" * 480)
        await provider.simulate_response_end(session)
        with pytest.raises(TimeoutError):
            await channel.wait_idle("r", timeout=0.01)
        await provider.simulate_response_start(session)
        await provider.simulate_audio(session, b"\x00\x20" * 480)
        await provider.simulate_response_end(session)
        await channel.wait_idle("r", timeout=1)
    finally:
        for release in releases.values():
            release.set()
        await channel.close()
