"""SEMANTIC waits for the words a streaming STT is producing (RFC §12.3.13).

A streaming STT commonly needs longer than ``min_speech_ms`` for its first
partial. While it is transcribing the speech, SEMANTIC waits for those words
up to ``transcript_wait_ms`` before judging on duration alone, in VAD mode (a
segment held during playback) and in continuous mode (the energy barge-in
classifies the words of the burst under way).

The channel measures speech on the media clock (``roomkit._clock``), here a
``VirtualClock`` that moves 20 ms with each frame the test feeds: a pause of a
loaded worker is no speech. The STT says its partials when the test asks.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from roomkit import HookExecution, HookTrigger, RoomKit, VoiceChannel, _clock
from roomkit.channels.voice import TTSPlaybackState
from roomkit.models.channel import ChannelBinding
from roomkit.models.enums import ChannelType
from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.base import AudioChunk, TranscriptionResult, VoiceCapability, VoiceSession
from roomkit.voice.interruption import InterruptionConfig, InterruptionStrategy
from roomkit.voice.pipeline import AudioPipelineConfig
from roomkit.voice.pipeline.backchannel.base import (
    BackchannelContext,
    BackchannelDecision,
    BackchannelDetector,
)
from roomkit.voice.pipeline.vad.base import VADEvent, VADEventType
from roomkit.voice.pipeline.vad.mock import MockVADProvider
from roomkit.voice.stt.base import STTProvider
from tests.channel_tasks import settled
from tests.conformance._clock import VirtualClock

_ONSET = VADEvent(type=VADEventType.SPEECH_START, audio_bytes=b"\x01\x00" * 320)
_LOUD = AudioFrame(data=(1000).to_bytes(2, "little", signed=True) * 320)  # 20 ms
_QUIET = AudioFrame(data=b"\x00\x00" * 320)


class _KeywordDetector(BackchannelDetector):
    _WORDS = {"uh-huh", "mm-hmm", "ok", "yeah"}

    def __init__(self, judged: list[tuple[str | None, float]]) -> None:
        self.judged = judged  # each judgement's words and speech duration

    @property
    def name(self) -> str:
        return "keywords"

    def classify(self, context: BackchannelContext) -> BackchannelDecision:
        self.judged.append((context.transcript, context.speech_duration_ms))
        text = (context.transcript or "").strip().lower()
        return BackchannelDecision(is_backchannel=text in self._WORDS)


class _SlowPartialSTT(STTProvider):
    """Streaming STT whose first partial comes ``delay`` after the audio."""

    def __init__(self, partial: str | None, delay: float) -> None:
        self._partial = partial
        self._delay = delay

    @property
    def supports_streaming(self) -> bool:
        return True

    async def transcribe(self, audio: Any, *, language: str | None = None) -> TranscriptionResult:
        return TranscriptionResult(text=self._partial or "", is_final=True)

    async def transcribe_stream(
        self, audio_stream: AsyncIterator[AudioChunk], *, language: str | None = None
    ) -> AsyncIterator[TranscriptionResult]:
        async for _ in audio_stream:
            break
        await asyncio.sleep(self._delay)
        if self._partial is not None:
            yield TranscriptionResult(text=self._partial, is_final=False)
        async for _ in audio_stream:
            pass


class _OnlyWordsDetector(BackchannelDetector):
    """Takes wordless speech for an acknowledgement (RK-12.3.13-021): only
    words interrupt."""

    def __init__(self, judged: list[tuple[str | None, float]]) -> None:
        self.judged = judged

    @property
    def name(self) -> str:
        return "only-words"

    def classify(self, context: BackchannelContext) -> BackchannelDecision:
        self.judged.append((context.transcript, context.speech_duration_ms))
        text = (context.transcript or "").strip().lower()
        return BackchannelDecision(is_backchannel=not text or text in {"uh-huh", "ok"})


class _FinalAtEndSTT(STTProvider):
    """Streaming STT that gives its words only once the speech is over, as a
    streaming transducer releases a short word."""

    def __init__(self, final: str) -> None:
        self._final = final

    @property
    def supports_streaming(self) -> bool:
        return True

    async def transcribe(self, audio: Any, *, language: str | None = None) -> TranscriptionResult:
        return TranscriptionResult(text=self._final, is_final=True)

    async def transcribe_stream(
        self, audio_stream: AsyncIterator[AudioChunk], *, language: str | None = None
    ) -> AsyncIterator[TranscriptionResult]:
        async for _ in audio_stream:
            pass
        yield TranscriptionResult(text=self._final, is_final=True)


class _ScriptedSTT(STTProvider):
    """Streaming STT that says a partial when the test asks.

    :meth:`say` returns once the channel has handled the partial: the stream
    is asked for its next result only when the channel is done with the last.
    """

    def __init__(self) -> None:
        self._to_say: asyncio.Queue[str] = asyncio.Queue()
        self._handled: asyncio.Queue[None] = asyncio.Queue()

    @property
    def supports_streaming(self) -> bool:
        return True

    async def transcribe(self, audio: Any, *, language: str | None = None) -> TranscriptionResult:
        return TranscriptionResult(text="", is_final=True)

    async def transcribe_stream(
        self, audio_stream: AsyncIterator[AudioChunk], *, language: str | None = None
    ) -> AsyncIterator[TranscriptionResult]:
        async for _ in audio_stream:  # the stream opens on its first audio
            break
        while True:
            yield TranscriptionResult(text=await self._to_say.get(), is_final=False)
            self._handled.put_nowait(None)

    async def say(self, partial: str) -> None:
        self._to_say.put_nowait(partial)
        async with asyncio.timeout(2):
            await self._handled.get()


@pytest.fixture
def clock() -> Iterator[VirtualClock]:
    clock = VirtualClock()
    with _clock.installed(clock):
        yield clock


async def _room(
    stt: STTProvider,
    *,
    vad: bool,
    transcript_wait_ms: int = 1000,
    capabilities: VoiceCapability = VoiceCapability.NONE,
    **interruption: Any,
) -> tuple[RoomKit, VoiceChannel, VoiceSession, MockVoiceBackend, dict[str, list[Any]]]:
    """A bound session over a reply that plays; *interruption* overrides
    the SEMANTIC configuration's fields."""
    judged: list[tuple[str | None, float]] = []
    backend = MockVoiceBackend(capabilities=capabilities)
    config = InterruptionConfig(
        strategy=InterruptionStrategy.SEMANTIC,
        backchannel_detector=_KeywordDetector(judged),
        min_speech_ms=50,
        transcript_wait_ms=transcript_wait_ms,
    )
    channel = VoiceChannel(
        "voice-1",
        stt=stt,
        backend=backend,
        pipeline=AudioPipelineConfig(vad=MockVADProvider()) if vad else AudioPipelineConfig(),
        interruption=dataclasses.replace(config, **interruption),
    )
    kit = RoomKit(voice=backend)
    kit.register_channel(channel)
    await kit.create_room(room_id="r1")
    await kit.attach_channel("r1", "voice-1")
    session = await kit.connect_voice("r1", "user-1", "voice-1")
    channel.bind_session(
        session,
        "r1",
        ChannelBinding(room_id="r1", channel_id="voice-1", channel_type=ChannelType.VOICE),
    )
    assert channel._continuous_stt is not vad  # noqa: SLF001

    seen: dict[str, list[Any]] = {"barge_in": [], "backchannel": [], "judged": judged}

    @kit.hook(HookTrigger.ON_BARGE_IN, HookExecution.ASYNC)
    async def on_barge_in(event: Any, context: Any) -> None:
        seen["barge_in"].append(event)

    @kit.hook(HookTrigger.ON_BACKCHANNEL, HookExecution.ASYNC)
    async def on_backchannel(event: Any, context: Any) -> None:
        seen["backchannel"].append(event)

    channel._playing_sessions[session.id] = TTSPlaybackState(  # noqa: SLF001
        session_id=session.id,
        text="Your appointment is confirmed for Tuesday at ten.",
        started_at=datetime.now(UTC) - timedelta(seconds=1),
    )
    return kit, channel, session, backend, seen


async def _talk(
    backend: MockVoiceBackend,
    session: VoiceSession,
    clock: VirtualClock,
    frames: int,
    *,
    dip_every: int = 0,
) -> None:
    """*frames* frames of 20 ms, a quiet one every *dip_every*. The STT gets
    its first audio with the fifth frame, as the energy check fires."""
    for i in range(frames):
        dip = dip_every and i % dip_every == dip_every - 1
        await backend.simulate_audio_received(session, _QUIET if dip else _LOUD)
        await clock.advance(20)


# The STT loops run as long as their session; everything else the channel
# schedules is a decision under way (a held segment, a barge-in).
_STT_LOOPS = {"consume", "run_continuous"}


async def _closed(kit: RoomKit, channel: VoiceChannel) -> None:
    """Close once the channel's decisions under way are made; the close then
    waits for the ASYNC hooks that report them."""
    await settled(channel, lasting=_STT_LOOPS, timeout=3)
    await kit.close()


async def _second_look(clock: VirtualClock) -> None:
    """Until the channel's second look at the speech waits on the clock."""
    async with asyncio.timeout(2):
        while clock.pending() != 1:
            await asyncio.sleep(0.001)


class TestVadMode:
    async def test_a_slow_backchannel_partial_still_decides(self, clock: VirtualClock) -> None:
        """The partial lands after min_speech_ms: it is still what decides."""
        stt = _ScriptedSTT()
        kit, channel, session, backend, seen = await _room(stt, vad=True)

        channel._on_pipeline_vad_event(session, _ONSET)  # noqa: SLF001
        await _second_look(clock)
        await clock.advance(80)  # past min_speech_ms (50 ms)
        await stt.say("uh-huh")
        await _closed(kit, channel)

        assert seen["barge_in"] == []
        assert len(seen["backchannel"]) == 1

    async def test_no_words_by_the_cap_judges_on_duration(self, clock: VirtualClock) -> None:
        kit, channel, session, backend, seen = await _room(
            _ScriptedSTT(), vad=True, transcript_wait_ms=200
        )

        channel._on_pipeline_vad_event(session, _ONSET)  # noqa: SLF001
        channel._on_pipeline_speech_frame(session, _LOUD)  # noqa: SLF001
        await _second_look(clock)
        for _ in range(9):  # said in real time: 200 ms of speech by 180 ms on
            await clock.advance(20)
            channel._on_pipeline_speech_frame(session, _LOUD)  # noqa: SLF001
        await clock.advance(19)  # past min_speech_ms, still waiting for words
        assert clock.pending() == 1, "judged before transcript_wait_ms"

        await clock.advance(1)
        await _closed(kit, channel)
        assert len(seen["barge_in"]) == 1

    async def test_a_held_segment_s_words_are_judged_on_the_speech_heard(
        self, clock: VirtualClock
    ) -> None:
        """A partial of a held segment is judged with the speech heard so far,
        not the time since its onset: the loop stalls, and its wait is no
        speech (RMK-2580)."""
        stt = _ScriptedSTT()
        kit, channel, session, backend, seen = await _room(stt, vad=True)

        channel._on_pipeline_vad_event(session, _ONSET)  # noqa: SLF001
        for _ in range(3):  # 60 ms of speech
            channel._on_pipeline_speech_frame(session, _LOUD)  # noqa: SLF001
        await _second_look(clock)
        await clock.advance(500)  # the stall, inside transcript_wait_ms
        await stt.say("uh-huh")
        await _closed(kit, channel)

        assert seen["judged"] == [("uh-huh", 60.0)]

    async def test_a_held_segment_that_ends_wordless_is_judged_on_the_speech_heard(
        self, clock: VirtualClock
    ) -> None:
        """A held segment that ends before its first word is judged on its
        final words with the speech it was heard saying, not the time since
        its onset (RMK-2580)."""
        kit, channel, session, backend, seen = await _room(_FinalAtEndSTT("ok"), vad=True)

        channel._on_pipeline_vad_event(session, _ONSET)  # noqa: SLF001
        for _ in range(3):  # 60 ms of speech
            channel._on_pipeline_speech_frame(session, _LOUD)  # noqa: SLF001
        await _second_look(clock)
        await clock.advance(500)  # the stall; the segment's end is read after it
        channel._on_pipeline_speech_end(session, _LOUD.data * 3)  # noqa: SLF001
        await clock.advance(500)  # the second look falls due and finds the segment over
        await _closed(kit, channel)

        assert seen["judged"] == [("ok", 60.0)]

    async def test_a_vad_onset_and_a_transport_report_take_one_look(
        self, clock: VirtualClock
    ) -> None:
        """A VAD onset over a reply and the transport's report of the same
        speech, in one loop turn, arm one second look: the later arm cancels
        the earlier before it runs, so one look judges the speech and cuts
        (RMK-2587)."""
        kit, channel, session, backend, seen = await _room(
            _ScriptedSTT(),
            vad=True,
            transcript_wait_ms=200,
            capabilities=VoiceCapability.BARGE_IN,
        )

        channel._on_pipeline_vad_event(session, _ONSET)  # noqa: SLF001
        for _ in range(10):  # 200 ms of speech, no words
            channel._on_pipeline_speech_frame(session, _LOUD)  # noqa: SLF001
        await backend.simulate_barge_in(session)  # the transport's report, same turn
        await clock.advance(0)  # the looks armed start
        assert clock.pending() == 1, "two second looks"

        await clock.advance(200)
        await _closed(kit, channel)

        assert len(seen["judged"]) == 1
        assert len(seen["barge_in"]) == 1

    @pytest.mark.parametrize(
        "slow_trigger",
        [HookTrigger.ON_SPEECH_START, HookTrigger.ON_BARGE_IN],
        ids=["before the claim", "after the claim"],
    )
    async def test_an_arm_while_a_cut_runs_its_hooks_ends_the_reply(
        self, clock: VirtualClock, slow_trigger: HookTrigger
    ) -> None:
        """A second arm while a decided look's cut waits on a slow hook, before
        or after it claims the reply, does not cancel the cut: the reply ends
        once the hook does, not at the second look, and no claim stays taken
        on a reply that plays on (RMK-2587)."""
        kit, channel, session, backend, seen = await _room(
            _ScriptedSTT(),
            vad=True,
            transcript_wait_ms=200,
            capabilities=VoiceCapability.BARGE_IN,
        )
        gate, entered = asyncio.Event(), asyncio.Event()

        @kit.hook(slow_trigger, HookExecution.ASYNC)
        async def slow(event: Any, context: Any) -> None:
            entered.set()
            await gate.wait()

        channel._on_pipeline_vad_event(session, _ONSET)  # noqa: SLF001
        for _ in range(10):  # 200 ms of speech, no words
            channel._on_pipeline_speech_frame(session, _LOUD)  # noqa: SLF001
        await _second_look(clock)
        await clock.advance(200)  # the look decides and cuts; the slow hook runs
        async with asyncio.timeout(2):
            await entered.wait()
        await backend.simulate_barge_in(session)  # a second arm meanwhile
        gate.set()
        await clock.advance(0)  # the hook ends, the second look has not come

        assert session.id not in channel._playing_sessions  # noqa: SLF001
        await clock.advance(400)  # the second look falls due, finds no reply
        await _closed(kit, channel)

    async def test_a_cut_cancelled_while_its_hooks_run_still_ends_the_reply(
        self, clock: VirtualClock
    ) -> None:
        """A decided look cancelled while its ON_BARGE_IN hooks run (a close,
        any canceller) still cuts the reply it claimed: the cut is shielded
        from that cancellation (RMK-2587)."""
        kit, channel, session, backend, seen = await _room(
            _ScriptedSTT(), vad=True, transcript_wait_ms=200
        )
        gate, entered = asyncio.Event(), asyncio.Event()

        @kit.hook(HookTrigger.ON_BARGE_IN, HookExecution.ASYNC)
        async def slow(event: Any, context: Any) -> None:
            entered.set()
            await gate.wait()

        channel._on_pipeline_vad_event(session, _ONSET)  # noqa: SLF001
        for _ in range(10):  # 200 ms of speech, no words
            channel._on_pipeline_speech_frame(session, _LOUD)  # noqa: SLF001
        await _second_look(clock)
        await clock.advance(200)  # the look decides and cuts; its hooks run
        async with asyncio.timeout(2):
            await entered.wait()
        looks = [
            t for t in channel._scheduled_tasks if t.get_name().startswith("barge_in_confirm")
        ]  # noqa: SLF001
        for look in looks:
            look.cancel()
        gate.set()
        await clock.advance(0)  # what the cancellation leaves runs

        assert session.id not in channel._playing_sessions  # noqa: SLF001
        await _closed(kit, channel)

    @pytest.mark.parametrize(
        "words_before_the_reply", [True, False], ids=["words before", "words over the reply"]
    )
    async def test_a_turn_under_way_is_judged_on_its_words_over_the_reply(
        self, clock: VirtualClock, words_before_the_reply: bool
    ) -> None:
        """A segment that is the user's turn when a reply starts is judged on its
        own streamed words over that reply (RK-12.6-021, RK-12.3.13-018), at
        the reply's start or as they arrive: words that are no acknowledgement
        cut the reply, even for a detector that takes wordless speech for one
        (RMK-2583)."""
        judged: list[tuple[str | None, float]] = []
        stt = _ScriptedSTT()
        kit, channel, session, backend, seen = await _room(
            stt, vad=True, backchannel_detector=_OnlyWordsDetector(judged)
        )
        reply = channel._playing_sessions.pop(session.id)  # noqa: SLF001  nothing plays yet

        channel._on_pipeline_vad_event(session, _ONSET)  # noqa: SLF001  the user's turn
        for _ in range(10):
            channel._on_pipeline_speech_frame(session, _LOUD)  # noqa: SLF001
            await clock.advance(20)
        if words_before_the_reply:
            await stt.say("I wanted to ask about my booking")
        channel._playing_sessions[session.id] = reply  # noqa: SLF001  the reply starts
        for i in range(40):  # the sentence goes on over the reply
            channel._on_pipeline_speech_frame(session, _LOUD)  # noqa: SLF001
            await clock.advance(0)
            if i == 5 and not words_before_the_reply:
                await stt.say("I wanted to ask about my booking")
            await clock.advance(20)

        assert session.id not in channel._playing_sessions  # noqa: SLF001
        await _closed(kit, channel)
        assert len(seen["barge_in"]) == 1
        assert "I wanted to ask about my booking" in [words for words, _ in judged]

    async def test_a_transport_report_leaves_a_held_segment_to_its_look(
        self, clock: VirtualClock
    ) -> None:
        """A transport's report of speech the VAD holds as possible echo (begun
        over an earlier reply) leaves the segment's own look in place: it cuts
        the reply and lets the segment through as the user's turn, never
        discarded as echo at its end (RMK-2588)."""
        kit, channel, session, backend, seen = await _room(
            _FinalAtEndSTT("wait"),
            vad=True,
            strategy=InterruptionStrategy.CONFIRMED,
            min_speech_ms=300,
            capabilities=VoiceCapability.BARGE_IN,
            echo_guard_ms=0,
        )
        transcripts: list[str] = []

        @kit.hook(HookTrigger.ON_TRANSCRIPTION, HookExecution.ASYNC)
        async def on_transcription(event: Any, context: Any) -> None:
            transcripts.append(event.text)

        channel._on_pipeline_vad_event(session, _ONSET)  # noqa: SLF001  over reply A: held
        for _ in range(5):
            channel._on_pipeline_speech_frame(session, _LOUD)  # noqa: SLF001
            await clock.advance(20)
        channel._playing_sessions.pop(session.id)  # noqa: SLF001  A ends
        for _ in range(5):
            channel._on_pipeline_speech_frame(session, _LOUD)  # noqa: SLF001
            await clock.advance(20)
        channel._playing_sessions[session.id] = TTSPlaybackState(  # noqa: SLF001  B starts
            session_id=session.id, text="Anything else?", started_at=datetime.now(UTC)
        )
        channel._on_pipeline_speech_frame(session, _LOUD)  # noqa: SLF001  its first frame over B
        await backend.simulate_barge_in(session)  # the transport reports it, after the frame
        await clock.advance(0)
        for _ in range(20):  # the speech goes on over B
            channel._on_pipeline_speech_frame(session, _LOUD)  # noqa: SLF001
            await clock.advance(0)
            await clock.advance(20)

        assert len(seen["barge_in"]) == 1
        channel._on_pipeline_speech_end(session, _LOUD.data * 31)  # noqa: SLF001
        await _closed(kit, channel)
        assert transcripts == ["wait"]

    async def test_a_transport_report_gives_a_held_segment_with_no_look_its_own(
        self, clock: VirtualClock
    ) -> None:
        """A segment held with no look of its own, begun inside
        allow_during_first_ms, is judged when the transport reports it past
        that window: its own held look cuts the reply and lets it through as
        the user's turn (RMK-2588)."""
        kit, channel, session, backend, seen = await _room(
            _FinalAtEndSTT("wait"),
            vad=True,
            strategy=InterruptionStrategy.CONFIRMED,
            min_speech_ms=300,
            allow_during_first_ms=500,
            capabilities=VoiceCapability.BARGE_IN,
            echo_guard_ms=0,
        )
        transcripts: list[str] = []

        @kit.hook(HookTrigger.ON_TRANSCRIPTION, HookExecution.ASYNC)
        async def on_transcription(event: Any, context: Any) -> None:
            transcripts.append(event.text)

        reply = channel._playing_sessions[session.id]  # noqa: SLF001
        reply.started_at = datetime.now(UTC) - timedelta(seconds=0.1)
        channel._on_pipeline_vad_event(session, _ONSET)  # noqa: SLF001  too early: held, no look
        for _ in range(10):
            channel._on_pipeline_speech_frame(session, _LOUD)  # noqa: SLF001
            await clock.advance(20)
        reply.started_at = datetime.now(UTC) - timedelta(seconds=0.7)  # past the window
        await backend.simulate_barge_in(session)  # the transport reports the speech
        await clock.advance(0)
        for _ in range(20):  # the speech goes on
            channel._on_pipeline_speech_frame(session, _LOUD)  # noqa: SLF001
            await clock.advance(0)
            await clock.advance(20)

        assert len(seen["barge_in"]) == 1
        channel._on_pipeline_speech_end(session, _LOUD.data * 31)  # noqa: SLF001
        await _closed(kit, channel)
        assert transcripts == ["wait"]

    async def test_a_held_segment_judged_on_a_report_is_held_for_its_words(
        self, clock: VirtualClock
    ) -> None:
        """A segment held with no look and no stream (begun inside
        allow_during_first_ms) is held for its words when the transport's
        report finds SEMANTIC waiting for them: words that cut, said after
        the report, cut the reply, even for a detector that takes wordless
        speech for an acknowledgement (RMK-2592)."""
        judged: list[tuple[str | None, float]] = []
        stt = _ScriptedSTT()
        kit, channel, session, backend, seen = await _room(
            stt,
            vad=True,
            allow_during_first_ms=500,
            capabilities=VoiceCapability.BARGE_IN,
            echo_guard_ms=0,
            backchannel_detector=_OnlyWordsDetector(judged),
        )
        reply = channel._playing_sessions[session.id]  # noqa: SLF001
        reply.started_at = datetime.now(UTC) - timedelta(seconds=0.1)
        channel._on_pipeline_vad_event(session, _ONSET)  # noqa: SLF001  too early: held, no look
        for _ in range(5):
            channel._on_pipeline_speech_frame(session, _LOUD)  # noqa: SLF001
            await clock.advance(20)
        reply.started_at = datetime.now(UTC) - timedelta(seconds=0.7)  # past the window
        await backend.simulate_barge_in(session)  # the transport reports the speech
        for _ in range(10):  # the person goes on, their words streaming from here
            channel._on_pipeline_speech_frame(session, _LOUD)  # noqa: SLF001
            await clock.advance(0)
            await clock.advance(20)
        await stt.say("wait, stop")
        await clock.advance(0)

        assert session.id not in channel._playing_sessions  # noqa: SLF001
        await _closed(kit, channel)
        assert len(seen["barge_in"]) == 1
        assert seen["backchannel"] == []
        assert "wait, stop" in [words for words, _ in judged]


class TestContinuousMode:
    async def test_energy_does_not_cut_a_recognized_backchannel(self, clock: VirtualClock) -> None:
        stt = _ScriptedSTT()
        kit, channel, session, backend, seen = await _room(stt, vad=False)

        # The words come after the speech is long enough to be judged on its
        # duration (min_speech_ms), and the energy runs on past their verdict
        # for more than an energy cut needs.
        await _talk(backend, session, clock, 5)
        await stt.say("uh-huh")
        await _talk(backend, session, clock, 6)
        await _closed(kit, channel)

        assert seen["barge_in"] == []
        assert len(seen["backchannel"]) == 1

    async def test_a_real_interruption_partial_cuts(self, clock: VirtualClock) -> None:
        stt = _ScriptedSTT()
        kit, channel, session, backend, seen = await _room(stt, vad=False)

        await _talk(backend, session, clock, 5)
        await stt.say("attends, stop")
        await _closed(kit, channel)

        assert len(seen["barge_in"]) == 1
        assert seen["backchannel"] == []

    # Two guards hold a run without words, each alone in one case: SEMANTIC's
    # own wait for the words (RFC §12.3.13 timing constraint), with the echo
    # guard off, and the echo guard's, whatever the strategy (RK-12.3.13-035).
    @pytest.mark.parametrize(
        "interruption",
        [{"echo_guard_ms": 0}, {"strategy": InterruptionStrategy.IMMEDIATE}],
        ids=["semantic, no echo guard", "echo guard, immediate"],
    )
    async def test_energy_without_words_waits_for_the_cap(
        self, clock: VirtualClock, interruption: dict[str, Any]
    ) -> None:
        kit, channel, session, backend, seen = await _room(
            _ScriptedSTT(), vad=False, transcript_wait_ms=200, **interruption
        )

        await _talk(backend, session, clock, 6)
        await settled(channel, lasting=_STT_LOOPS)
        assert seen["barge_in"] == []  # energy fired and min_speech_ms passed, no words

        await _talk(backend, session, clock, 6)  # past transcript_wait_ms
        await _closed(kit, channel)
        assert len(seen["barge_in"]) == 1

    async def test_pauses_between_words_do_not_split_the_utterance(
        self, clock: VirtualClock
    ) -> None:
        """A quiet frame ends an energy run, not the utterance: its words and
        its verdict hold, ON_BACKCHANNEL fires once and nothing is cut."""
        stt = _ScriptedSTT()
        kit, channel, session, backend, seen = await _room(stt, vad=False, transcript_wait_ms=200)

        for _ in range(4):  # four runs, three pauses
            await _talk(backend, session, clock, 6, dip_every=6)
            await stt.say("uh-huh")  # repeated, as providers do
        await _closed(kit, channel)

        assert len(seen["backchannel"]) == 1
        assert seen["barge_in"] == []

    async def test_a_stall_after_a_transport_s_report_is_no_speech(
        self, clock: VirtualClock
    ) -> None:
        """A transport's barge-in is measured on the speech the channel heard,
        not the time since its report: the loop stalls past transcript_wait_ms
        after it, and the "uh-huh" said meanwhile still decides (RMK-2584)."""
        stt = _ScriptedSTT()
        kit, channel, session, backend, seen = await _room(
            stt,
            vad=False,
            transcript_wait_ms=200,
            capabilities=VoiceCapability.BARGE_IN,
            echo_guard_ms=0,
        )

        await _talk(backend, session, clock, 2, dip_every=1)  # the session's audio flows
        await backend.simulate_barge_in(session)  # the transport heard speech
        await _second_look(clock)
        await clock.advance(300)  # the stall: the second look falls due first
        for _ in range(8):  # what was said meanwhile, read at once
            await backend.simulate_audio_received(session, _LOUD)
        await stt.say("uh-huh")
        await clock.advance(200)  # the look it was left to take
        await _closed(kit, channel)

        assert seen["barge_in"] == []
        assert len(seen["backchannel"]) == 1

    async def test_transport_barge_in_reads_the_words_heard(self, clock: VirtualClock) -> None:
        stt = _ScriptedSTT()
        kit, channel, session, backend, seen = await _room(
            stt, vad=False, capabilities=VoiceCapability.BARGE_IN
        )
        await _talk(backend, session, clock, 6)
        await stt.say("uh-huh")

        await backend.simulate_barge_in(session)
        await _closed(kit, channel)

        assert seen["barge_in"] == []
        assert len(seen["backchannel"]) == 1

    @pytest.mark.parametrize("stall_ms", [0, 300], ids=["in real time", "after a stall"])
    async def test_a_run_lasts_the_audio_of_its_frames(
        self, clock: VirtualClock, stall_ms: int
    ) -> None:
        """An energy run's speech is the audio its frames carry, not the time
        they took to arrive: the frames a stalled loop held up come in a
        burst, and the stall is no speech (RMK-2575)."""
        stt = _ScriptedSTT()
        kit, channel, session, backend, seen = await _room(stt, vad=False, transcript_wait_ms=200)

        # "uh-huh" said in real time, a frame each 20 ms, in runs of 100 ms
        # between pauses. The loop stalls after the first frame; what was
        # said meanwhile is read at once when it resumes.
        read_ms = 0
        for i in range(16):
            at = max(20 * i, stall_ms) if i else 0
            if at > read_ms:
                await clock.advance(at - read_ms)
                read_ms = at
            await backend.simulate_audio_received(session, _QUIET if i % 6 == 5 else _LOUD)
        await stt.say("uh-huh")
        await _closed(kit, channel)

        assert len(seen["backchannel"]) == 1
        assert seen["barge_in"] == []
