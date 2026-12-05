"""Interruption strategies as wired into VoiceChannel (RFC §12.6).

``tests/test_interruption.py`` covers ``InterruptionHandler`` in isolation.
These cover the wiring, where the duration the handler evaluates comes from:
the first evaluation happens at speech onset with ``speech_duration_ms=0``, so
CONFIRMED (the documented default) only reaches its minimum if something takes
a second look. DISABLED queues the speech until the bot finishes rather than
discarding it.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

from roomkit import HookExecution, HookTrigger, RoomKit, VoiceChannel, _clock
from roomkit.channels.voice import TTSPlaybackState
from roomkit.models.channel import ChannelBinding
from roomkit.models.enums import ChannelType
from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.base import VoiceSession
from roomkit.voice.interruption import InterruptionConfig, InterruptionStrategy
from roomkit.voice.pipeline.vad.base import VADEvent, VADEventType
from tests.channel_tasks import settled
from tests.conformance._clock import VirtualClock


async def _voice_room(
    interruption: InterruptionConfig,
) -> tuple[RoomKit, VoiceChannel, VoiceSession]:
    backend = MockVoiceBackend()
    channel = VoiceChannel("voice-1", backend=backend, interruption=interruption)
    kit = RoomKit(voice=backend)
    kit.register_channel(channel)
    room = await kit.create_room()
    await kit.attach_channel(room.id, "voice-1")
    session = await kit.connect_voice(room.id, "user-1", "voice-1")
    channel.bind_session(
        session,
        room.id,
        ChannelBinding(room_id=room.id, channel_id="voice-1", channel_type=ChannelType.VOICE),
    )
    return kit, channel, session


async def _settled(channel: VoiceChannel) -> None:
    """Until the tasks the channel started have run."""
    await settled(channel)


_SPEECH = AudioFrame(data=(1000).to_bytes(2, "little", signed=True) * 320)  # 20 ms


def _heard(channel: VoiceChannel, session: VoiceSession, frames: int = 1) -> None:
    """*frames* 20 ms frames of the speech under way, as the pipeline hands
    them over after the VAD's onset (the onset's own frame first)."""
    for _ in range(frames):
        channel._on_pipeline_speech_frame(session, _SPEECH)


async def _second_look(clock: VirtualClock) -> None:
    """Until the channel's second look at the speech waits on the clock."""
    async with asyncio.timeout(5):
        while clock.pending() != 1:
            await asyncio.sleep(0.001)


def _playing(channel: VoiceChannel, session_id: str) -> None:
    channel._playing_sessions[session_id] = TTSPlaybackState(
        session_id=session_id,
        text="a long answer the user talks over",
        started_at=datetime.now(UTC) - timedelta(seconds=1),
    )


class TestConfirmedStrategyInterrupts:
    async def test_sustained_speech_confirms_the_barge_in(self) -> None:
        """RFC §12.6 — CONFIRMED interrupts once the speech has sustained for
        ``min_speech_ms``. The onset evaluation alone cannot say yes."""
        kit, channel, session = await _voice_room(
            InterruptionConfig(strategy=InterruptionStrategy.CONFIRMED, min_speech_ms=50)
        )
        barge_ins: list[object] = []

        @kit.hook(HookTrigger.ON_BARGE_IN, HookExecution.ASYNC)
        async def on_barge_in(event, context):
            barge_ins.append(event)

        _playing(channel, session.id)
        channel._on_pipeline_vad_event(session, VADEvent(type=VADEventType.SPEECH_START))
        _heard(channel, session, 3)  # 60 ms of speech

        # Onset: nothing yet, and the speech is held as possible echo.
        await asyncio.sleep(0.01)
        assert barge_ins == []
        assert session.id in channel._suppressed_sessions

        # The speech sustains past min_speech_ms: the confirmation fires.
        async with asyncio.timeout(5):
            while not barge_ins:
                await asyncio.sleep(0.01)
        await _settled(channel)  # the barge-in it started has run
        assert len(barge_ins) == 1
        # Confirmed speech is no longer treated as echo.
        assert session.id not in channel._suppressed_sessions
        assert session.id not in channel._playing_sessions

        await kit.close()

    async def test_speech_heard_for_the_minimum_confirms(self) -> None:
        """The second look comes once ``min_speech_ms`` has passed on the media
        clock, and the speech heard has lasted that long: it confirms."""
        clock = VirtualClock()
        with _clock.installed(clock):
            kit, channel, session = await _voice_room(
                InterruptionConfig(strategy=InterruptionStrategy.CONFIRMED, min_speech_ms=300)
            )
            barge_ins: list[object] = []

            @kit.hook(HookTrigger.ON_BARGE_IN, HookExecution.ASYNC)
            async def on_barge_in(event, context):
                barge_ins.append(event)

            _playing(channel, session.id)
            channel._on_pipeline_vad_event(session, VADEvent(type=VADEventType.SPEECH_START))
            _heard(channel, session)
            await _second_look(clock)
            for _ in range(14):  # said in real time: 300 ms of speech by 280 ms on
                await clock.advance(20)
                _heard(channel, session)
            await clock.advance(19)
            assert barge_ins == []
            assert clock.pending() == 1, "the second look came before min_speech_ms"

            await clock.advance(1)
            async with asyncio.timeout(5):
                while not barge_ins:
                    await asyncio.sleep(0.001)
            await kit.close()

    async def test_a_stall_is_no_speech(self) -> None:
        """The speech a segment sustained is the audio of its frames, never the
        time they took to come (RMK-2580): the loop stalls past
        ``min_speech_ms`` after the onset of an 80 ms "mm", and the rest of it,
        its end included, comes in a burst after the second look. Nothing is
        cut."""
        clock = VirtualClock()
        with _clock.installed(clock):
            kit, channel, session = await _voice_room(
                InterruptionConfig(strategy=InterruptionStrategy.CONFIRMED, min_speech_ms=300)
            )
            barge_ins: list[object] = []

            @kit.hook(HookTrigger.ON_BARGE_IN, HookExecution.ASYNC)
            async def on_barge_in(event, context):
                barge_ins.append(event)

            _playing(channel, session.id)
            channel._on_pipeline_vad_event(session, VADEvent(type=VADEventType.SPEECH_START))
            _heard(channel, session)
            await _second_look(clock)
            await clock.advance(300)  # the stall: the second look falls due first
            _heard(channel, session, 3)
            channel._on_pipeline_speech_end(session, _SPEECH.data * 4)
            await clock.advance(300)

            assert session.id in channel._playing_sessions
            await kit.close()
            assert barge_ins == []

    async def test_a_transport_s_speech_sustained_for_the_minimum_confirms(self) -> None:
        """A transport's detection carries no audio: its second look measures
        the media clock since it was reported, and confirms once
        ``min_speech_ms`` has passed on it."""
        # A start at which 300 ms measured off float seconds comes out short of
        # 300: 3000.301234567 - 3000.001234567 is 299.9999999997 ms (RMK-2411).
        clock = VirtualClock(start_ns=3_000_001_234_567)
        with _clock.installed(clock):
            kit, channel, session = await _voice_room(
                InterruptionConfig(strategy=InterruptionStrategy.CONFIRMED, min_speech_ms=300)
            )
            barge_ins: list[object] = []

            @kit.hook(HookTrigger.ON_BARGE_IN, HookExecution.ASYNC)
            async def on_barge_in(event, context):
                barge_ins.append(event)

            _playing(channel, session.id)
            channel._on_backend_barge_in(session)
            await _second_look(clock)
            await clock.advance(299)
            assert barge_ins == []
            assert clock.pending() == 1, "the second look came before min_speech_ms"

            await clock.advance(1)
            async with asyncio.timeout(5):
                while not barge_ins:
                    await asyncio.sleep(0.001)
            await kit.close()

    async def test_speech_shorter_than_minimum_does_not_interrupt(self) -> None:
        """A blip during playback stays a blip — and stays suppressed."""
        kit, channel, session = await _voice_room(
            InterruptionConfig(strategy=InterruptionStrategy.CONFIRMED, min_speech_ms=80)
        )
        barge_ins: list[object] = []

        @kit.hook(HookTrigger.ON_BARGE_IN, HookExecution.ASYNC)
        async def on_barge_in(event, context):
            barge_ins.append(event)

        _playing(channel, session.id)
        channel._on_pipeline_vad_event(session, VADEvent(type=VADEventType.SPEECH_START))
        await asyncio.sleep(0.02)
        # Speech ends well before the minimum.
        channel._on_pipeline_speech_end(session, b"\x00\x00" * 80)

        await asyncio.sleep(0.12)  # past the minimum: a confirmation left armed fires by now
        assert barge_ins == []
        assert session.id in channel._playing_sessions

        await kit.close()


class TestDisabledStrategyQueuesSpeech:
    async def test_speech_during_playback_is_queued_not_discarded(self) -> None:
        """RFC §12.6 DISABLED — "user speech is queued until the bot
        finishes", not thrown away."""
        kit, channel, session = await _voice_room(
            InterruptionConfig(strategy=InterruptionStrategy.DISABLED)
        )
        barge_ins: list[object] = []

        @kit.hook(HookTrigger.ON_BARGE_IN, HookExecution.ASYNC)
        async def on_barge_in(event, context):
            barge_ins.append(event)

        _playing(channel, session.id)
        channel._on_pipeline_vad_event(session, VADEvent(type=VADEventType.SPEECH_START))
        await asyncio.sleep(0.01)
        channel._on_pipeline_speech_end(session, b"\x11\x22" * 160)

        # Playback untouched, and the utterance is held rather than dropped.
        assert barge_ins == []
        assert session.id in channel._playing_sessions
        assert channel._queued_speech[session.id] == [(b"\x11\x22" * 160, None)]

        # Once the bot finishes, the held speech gets its turn.
        processed: list[bytes] = []

        async def capture(sess, audio, room_id, stream_state, **kwargs):  # noqa: ANN001
            processed.append(audio)

        channel._process_speech_end = capture  # type: ignore[assignment]
        await channel._flush_queued_speech(session.id)

        assert processed == [b"\x11\x22" * 160]
        assert session.id not in channel._queued_speech

        await kit.close()

    async def test_queue_is_bounded(self) -> None:
        """A stuck playback must not grow the backlog without limit."""
        from roomkit.channels.voice import _QUEUED_SPEECH_MAX_SEGMENTS

        kit, channel, session = await _voice_room(
            InterruptionConfig(strategy=InterruptionStrategy.DISABLED)
        )
        _playing(channel, session.id)

        for _ in range(_QUEUED_SPEECH_MAX_SEGMENTS + 3):
            channel._on_pipeline_vad_event(session, VADEvent(type=VADEventType.SPEECH_START))
            channel._on_pipeline_speech_end(session, b"\x01\x02" * 16)

        assert len(channel._queued_speech[session.id]) == _QUEUED_SPEECH_MAX_SEGMENTS

        await kit.close()
