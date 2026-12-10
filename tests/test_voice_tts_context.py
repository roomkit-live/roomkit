"""TTS conversation context kept by the Voice Channel (RFC §12.2.2, §17.6).

A provider that declares a ``context_level`` receives the dialogue of its
voice session on every streaming call: what the user said (text, and audio
when kept) and what it said itself, cut to what was actually heard.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Any

import pytest

from roomkit import (
    HookResult,
    HookTrigger,
    RoomKit,
    TTSContext,
    TTSContextConfig,
    TTSContextLevel,
    VoiceChannel,
)
from roomkit.models.channel import ChannelBinding
from roomkit.models.enums import ChannelType
from roomkit.models.event import EventSource, RoomEvent, TextContent
from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.base import AudioChunk, VoiceCapability, VoiceSession
from roomkit.voice.events import TranscriptionEvent
from roomkit.voice.pipeline import AudioPipelineConfig
from roomkit.voice.pipeline.dtmf.base import DTMFEvent, DTMFRedaction
from roomkit.voice.pipeline.dtmf.mock import MockDTMFDetector
from roomkit.voice.stt.mock import MockSTTProvider
from roomkit.voice.tts.base import TTSProvider
from roomkit.voice.tts.context import TTSContextStore
from roomkit.voice.tts.mock import MockTTSProvider

_RATE = 16000
_CHUNK_MS = 100
_CHUNK = b"\x01\x00" * (_RATE * _CHUNK_MS // 1000)  # 100 ms of 16-bit mono PCM


class _PacedTTS(TTSProvider):
    """Streams 100 ms PCM chunks, one per sentence word, at a steady pace."""

    def __init__(self, level: TTSContextLevel, *, pace_s: float = 0.0) -> None:
        self._level = level
        self._pace_s = pace_s
        self.contexts: list[TTSContext | None] = []
        self.released: list[str] = []

    @property
    def context_level(self) -> TTSContextLevel:
        return self._level

    @property
    def supports_streaming_input(self) -> bool:
        return True

    def release_context(self, context_id: str) -> None:
        self.released.append(context_id)

    async def synthesize(self, text: str, *, voice: str | None = None) -> Any:
        raise NotImplementedError

    async def _chunks(self, text: str) -> AsyncIterator[AudioChunk]:
        for _ in text.split():
            if self._pace_s:
                await asyncio.sleep(self._pace_s)
            yield AudioChunk(data=_CHUNK, sample_rate=_RATE)

    async def synthesize_stream(
        self, text: str, *, voice: str | None = None, context: TTSContext | None = None
    ) -> AsyncIterator[AudioChunk]:
        self.contexts.append(context)
        async for chunk in self._chunks(text):
            yield chunk

    async def synthesize_stream_input(
        self,
        text_stream: AsyncIterator[str],
        *,
        voice: str | None = None,
        context: TTSContext | None = None,
    ) -> AsyncIterator[AudioChunk]:
        self.contexts.append(context)
        async for sentence in text_stream:
            async for chunk in self._chunks(sentence):
                yield chunk


class _NoContextTTS(TTSProvider):
    """A provider whose ``synthesize_stream`` takes no ``context`` argument."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    async def synthesize(self, text: str, *, voice: str | None = None) -> Any:
        raise NotImplementedError

    async def synthesize_stream(  # ty: ignore[invalid-method-override]
        self, text: str, *, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        self.texts.append(text)
        yield AudioChunk(data=_CHUNK, sample_rate=_RATE)


async def _room(
    tts: TTSProvider,
    *,
    config: TTSContextConfig | None = None,
    stt: MockSTTProvider | None = None,
    pipeline: AudioPipelineConfig | None = None,
    participants: int = 1,
) -> tuple[RoomKit, VoiceChannel, MockVoiceBackend, list[VoiceSession]]:
    backend = MockVoiceBackend(capabilities=VoiceCapability.INTERRUPTION)
    channel = VoiceChannel(
        "voice-1", stt=stt, tts=tts, backend=backend, pipeline=pipeline, tts_context=config
    )
    kit = RoomKit(voice=backend)
    kit.register_channel(channel)
    await kit.create_room(room_id="r1")
    await kit.attach_channel("r1", "voice-1")
    sessions = [await kit.connect_voice("r1", f"user-{i}", "voice-1") for i in range(participants)]
    return kit, channel, backend, sessions


async def _heard(channel: VoiceChannel, session: VoiceSession, ms: float) -> None:
    """Until *ms* of the playback under way were handed to the transport and
    20 ms of it played: what was heard is the time it played, at most the
    audio sent, and a turn nothing of which was heard is not kept."""
    async with asyncio.timeout(5):
        while True:
            playing = channel._playing_sessions.get(session.id)  # noqa: SLF001
            if playing is not None and (playing.audio_ms or 0) >= ms:
                break
            await asyncio.sleep(0.001)
    assert playing.first_audio_at is not None
    await asyncio.sleep(max(0.0, playing.first_audio_at + 0.02 - time.monotonic()))


async def _started(channel: VoiceChannel, session: VoiceSession) -> None:
    """Until a playback took *session*, before its first audio."""
    async with asyncio.timeout(5):
        while channel._playing_sessions.get(session.id) is None:  # noqa: SLF001
            await asyncio.sleep(0.001)


def _binding() -> ChannelBinding:
    return ChannelBinding(room_id="r1", channel_id="voice-1", channel_type=ChannelType.VOICE)


class TestPassingRules:
    async def test_a_provider_at_none_is_called_without_context(self) -> None:
        tts = _NoContextTTS()
        kit, channel, backend, [session] = await _room(tts)

        await channel.say(session, "hello there")

        assert tts.texts == ["hello there"]
        assert channel._tts_context is None
        await kit.close()

    async def test_the_second_call_hears_the_first(self) -> None:
        tts = _PacedTTS(TTSContextLevel.TEXT)
        kit, channel, backend, [session] = await _room(tts)

        await channel.say(session, "one two three")
        await channel.say(session, "four")

        first, second = tts.contexts
        assert first is not None and first.turns == ()
        assert second is not None and second.context_id == session.id
        [turn] = second.turns
        assert turn.role == "assistant"
        assert turn.text == "one two three"
        assert turn.turn_id == first.next_turn_id
        assert turn.played_ms == 3 * _CHUNK_MS
        assert turn.interrupted is False
        assert turn.audio is None  # TEXT level never carries audio
        await kit.close()

    async def test_audio_is_opt_in_even_at_audio_level(self) -> None:
        tts = _PacedTTS(TTSContextLevel.AUDIO)
        kit, channel, backend, [session] = await _room(tts)

        await channel.say(session, "one two")
        await channel.say(session, "three")

        assert tts.contexts[1] is not None
        assert tts.contexts[1].turns[0].audio is None
        await kit.close()

    async def test_audio_kept_when_asked(self) -> None:
        tts = _PacedTTS(TTSContextLevel.AUDIO)
        kit, channel, backend, [session] = await _room(
            tts, config=TTSContextConfig(include_audio=True)
        )

        await channel.say(session, "one two")
        await channel.say(session, "three")

        audio = tts.contexts[1].turns[0].audio  # type: ignore[union-attr]
        assert audio is not None
        assert audio.data == _CHUNK * 2
        await kit.close()

    async def test_disabled_config_keeps_nothing(self) -> None:
        tts = _PacedTTS(TTSContextLevel.TEXT)
        kit, channel, backend, [session] = await _room(tts, config=TTSContextConfig(enabled=False))

        await channel.say(session, "one")

        assert tts.contexts == [None]
        await kit.close()


class TestOneContextPerSession:
    async def test_each_session_hears_only_its_own_dialogue(self) -> None:
        tts = _PacedTTS(TTSContextLevel.TEXT)
        kit, channel, backend, sessions = await _room(tts, participants=2)

        await channel.say(sessions[0], "only for the first")
        event = RoomEvent(
            room_id="r1",
            source=EventSource(channel_id="ai-1", channel_type=ChannelType.AI),
            content=TextContent(body="for both"),
        )
        context = await kit._build_context("r1")
        await channel._deliver_voice(event, _binding(), context)

        by_session = {c.context_id: c for c in tts.contexts[1:] if c is not None}
        assert [t.text for t in by_session[sessions[0].id].turns] == ["only for the first"]
        assert by_session[sessions[1].id].turns == ()
        turn = channel._tts_context.turns(sessions[1].id)[0]  # type: ignore[union-attr]
        assert turn.participant_id == "ai-1"
        await kit.close()


class TestUserTurns:
    async def test_the_utterance_is_recorded_after_transcription_hooks(self) -> None:
        tts = _PacedTTS(TTSContextLevel.AUDIO)
        stt = MockSTTProvider(transcripts=["my card is 4111"])
        kit, channel, backend, [session] = await _room(
            tts, config=TTSContextConfig(include_audio=True), stt=stt
        )
        utterance = b"\x02\x00" * 1600

        await channel._process_speech_end(session, utterance, "r1")

        [turn] = channel._tts_context.turns(session.id)  # type: ignore[union-attr]
        assert (turn.role, turn.participant_id, turn.text) == ("user", "user-0", "my card is 4111")
        assert turn.audio is not None and turn.audio.data == utterance
        await kit.close()

    async def test_a_redacted_transcript_keeps_no_audio(self) -> None:
        tts = _PacedTTS(TTSContextLevel.AUDIO)
        stt = MockSTTProvider(transcripts=["my card is 4111"])
        kit, channel, backend, [session] = await _room(
            tts, config=TTSContextConfig(include_audio=True), stt=stt
        )

        @kit.hook(HookTrigger.ON_TRANSCRIPTION)
        async def redact(event: TranscriptionEvent, context: Any) -> HookResult:
            return HookResult.modify(replace(event, text="my card is ****"))

        await channel._process_speech_end(session, b"\x02\x00" * 1600, "r1")

        [turn] = channel._tts_context.turns(session.id)  # type: ignore[union-attr]
        assert turn.text == "my card is ****"
        assert turn.audio is None
        await kit.close()

    async def test_dtmf_drops_the_audio_of_the_segment_it_was_heard_in(self) -> None:
        """The mark belongs to the segment the tones were in, not to whichever
        transcription finishes first."""
        tts = _PacedTTS(TTSContextLevel.AUDIO)
        stt = MockSTTProvider(transcripts=["first", "second"])
        pipeline = AudioPipelineConfig(dtmf=MockDTMFDetector(), dtmf_redaction=DTMFRedaction())
        kit, channel, backend, [session] = await _room(
            tts, config=TTSContextConfig(include_audio=True), stt=stt, pipeline=pipeline
        )
        before, during = b"\x02\x00" * 1600, b"\x04\x00" * 1600

        channel._on_pipeline_speech_end(session, before)
        channel._on_pipeline_dtmf(session, object())
        channel._on_pipeline_speech_end(session, during)
        async with asyncio.timeout(5):  # both transcriptions recorded
            while len(channel._tts_context.turns(session.id)) < 2:  # type: ignore[union-attr]
                await asyncio.sleep(0.001)

        first, second = channel._tts_context.turns(session.id)  # type: ignore[union-attr]
        assert (first.text, first.audio is not None) == ("first", True)
        assert (second.text, second.audio) == ("second", None)
        await kit.close()

    @pytest.mark.parametrize("channels", [1, 2])
    async def test_a_routed_batch_flush_is_recorded(self, channels: int) -> None:
        tts = _PacedTTS(TTSContextLevel.AUDIO)
        stt = MockSTTProvider(transcripts=["dictated note", "keypad", "keypad again"])
        backend = MockVoiceBackend()
        channel = VoiceChannel(
            "voice-1",
            stt=stt,
            tts=tts,
            backend=backend,
            batch_mode=True,
            pipeline=AudioPipelineConfig(
                inbound_dsp_threads=1,
                dtmf=MockDTMFDetector(events=[None, DTMFEvent(digit="5", duration_ms=100)]),
                dtmf_redaction=DTMFRedaction(),
            ),
            tts_context=TTSContextConfig(include_audio=True),
        )
        kit = RoomKit(voice=backend)
        kit.register_channel(channel)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "voice-1")
        session = await kit.connect_voice("r1", "user-0", "voice-1")
        recorded = b"\x03\x00" * 1600
        frame = AudioFrame(
            recorded if channels == 1 else b"\x02\x00\x04\x00" * 1600, channels=channels
        )
        await backend.simulate_audio_received(session, frame)

        first = asyncio.create_task(channel.flush_stt(session, route=True))
        await asyncio.sleep(0)  # Place the boundary before the next microphone frame.
        await backend.simulate_audio_received(session, frame)
        await first
        await channel.flush_stt(session, route=True)

        turn, keypad = channel._tts_context.turns(session.id)  # type: ignore[union-attr]
        assert [input_frame.data for input_frame in stt.calls] == [frame.data, frame.data]
        assert keypad.text == "keypad" and keypad.audio is None
        assert turn.text == "dictated note"
        assert turn.audio is not None and turn.audio.data == recorded
        channel._on_pipeline_dtmf(session, DTMFEvent(digit="6", duration_ms=100))
        assert (await channel.flush_stt(session)).text == ""
        await backend.simulate_audio_received(session, frame)
        await channel.flush_stt(session, route=True)
        assert channel._tts_context.turns(session.id)[-1].audio is None
        await kit.close()


class TestBargeIn:
    @pytest.mark.wallclock
    async def test_the_assistant_turn_holds_only_what_was_heard(self) -> None:
        tts = _PacedTTS(TTSContextLevel.AUDIO, pace_s=0.005)
        kit, channel, backend, [session] = await _room(
            tts, config=TTSContextConfig(include_audio=True)
        )

        speaking = asyncio.create_task(
            channel.say(session, "a b c d e f g h i j k l m n o p q r s t")
        )
        await _heard(channel, session, 2 * _CHUNK_MS)
        # What was heard is the time it played, at most the audio sent: 60 ms.
        started = channel._playing_sessions[session.id].first_audio_at  # noqa: SLF001
        assert started is not None
        await asyncio.sleep(max(0.0, started + 0.06 - time.monotonic()))
        await channel.interrupt(session, reason="barge_in")
        await speaking

        [turn] = channel._tts_context.turns(session.id)  # type: ignore[union-attr]
        assert turn.interrupted is True
        assert turn.played_ms is not None and 50 <= turn.played_ms <= 1000
        assert turn.audio is not None
        heard_ms = len(turn.audio.data) / 2 / _RATE * 1000
        assert heard_ms <= turn.played_ms
        await kit.close()

    async def test_the_timeline_records_the_same_played_ms(self) -> None:
        tts = _PacedTTS(TTSContextLevel.TEXT, pace_s=0.005)
        kit, channel, backend, [session] = await _room(tts)

        speaking = asyncio.create_task(channel.say(session, "a b c d e f g h i j"))
        await _heard(channel, session, 2 * _CHUNK_MS)
        await channel.interrupt(session, reason="barge_in")
        await speaking

        events = await kit.store.list_events("r1")
        [stored] = [e for e in events if e.metadata.get("interrupted")]
        [turn] = channel._tts_context.turns(session.id)  # type: ignore[union-attr]
        assert stored.metadata["played_ms"] == turn.played_ms
        await kit.close()

    async def test_a_call_cut_before_any_audio_leaves_no_turn(self) -> None:
        tts = _PacedTTS(TTSContextLevel.TEXT, pace_s=0.5)
        kit, channel, backend, [session] = await _room(tts)

        speaking = asyncio.create_task(channel.say(session, "never heard"))
        await _started(channel, session)
        await channel.interrupt(session, reason="barge_in")
        speaking.cancel()
        await asyncio.gather(speaking, return_exceptions=True)

        assert channel._tts_context.turns(session.id) == ()  # type: ignore[union-attr]
        await kit.close()

    async def test_a_replacing_call_hears_the_turn_it_cut(self) -> None:
        tts = _PacedTTS(TTSContextLevel.TEXT, pace_s=0.005)
        kit, channel, backend, [session] = await _room(tts)

        speaking = asyncio.create_task(channel.say(session, "a b c d e f g h i j"))
        await _heard(channel, session, 2 * _CHUNK_MS)
        await channel.say(session, "sorry")
        await speaking

        replacing = tts.contexts[1]
        assert replacing is not None
        [cut] = replacing.turns
        assert (cut.text, cut.interrupted) == ("a b c d e f g h i j", True)
        stored = channel._tts_context.turns(session.id)  # type: ignore[union-attr]
        assert [t.text for t in stored] == ["a b c d e f g h i j", "sorry"]
        await kit.close()

    async def test_without_flush_the_timeline_and_context_agree(self) -> None:
        from roomkit.voice.interruption import InterruptionConfig

        tts = _PacedTTS(TTSContextLevel.TEXT, pace_s=0.005)
        backend = MockVoiceBackend(capabilities=VoiceCapability.INTERRUPTION)
        channel = VoiceChannel(
            "voice-1",
            tts=tts,
            backend=backend,
            interruption=InterruptionConfig(flush_partial_tts=False),
        )
        kit = RoomKit(voice=backend)
        kit.register_channel(channel)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "voice-1")
        session = await kit.connect_voice("r1", "user-0", "voice-1")

        speaking = asyncio.create_task(channel.say(session, "a b c d e f g h"))
        await _heard(channel, session, 2 * _CHUNK_MS)
        await channel.interrupt(session, reason="barge_in")
        await speaking

        [stored] = [e for e in await kit.store.list_events("r1") if e.metadata.get("interrupted")]
        [turn] = channel._tts_context.turns(session.id)  # type: ignore[union-attr]
        assert turn.interrupted is True
        assert stored.metadata["played_ms"] == turn.played_ms
        await kit.close()


class TestStreamedResponse:
    async def test_a_streamed_response_is_recorded_as_one_turn(self) -> None:
        tts = _PacedTTS(TTSContextLevel.TEXT)
        kit, channel, backend, [session] = await _room(tts)
        event = RoomEvent(
            room_id="r1",
            source=EventSource(channel_id="ai-1", channel_type=ChannelType.AI),
            content=TextContent(body=""),
        )

        async def tokens() -> AsyncIterator[str]:
            yield "Hello there, how are you today? "
            yield "Fine thanks."

        context = await kit._build_context("r1")
        await channel.deliver_stream(tokens(), event, _binding(), context)

        [turn] = channel._tts_context.turns(session.id)  # type: ignore[union-attr]
        assert turn.role == "assistant"
        assert turn.participant_id == "ai-1"
        assert turn.text == "Hello there, how are you today? Fine thanks."
        assert turn.played_ms == 8 * _CHUNK_MS
        await kit.close()


class TestLifecycle:
    async def test_unbind_releases_the_context(self) -> None:
        tts = _PacedTTS(TTSContextLevel.TEXT)
        kit, channel, backend, [session] = await _room(tts)
        await channel.say(session, "hello")

        channel.unbind_session(session)

        assert tts.released == [session.id]
        assert channel._tts_context.turns(session.id) == ()  # type: ignore[union-attr]
        await kit.close()

    async def test_a_turn_finishing_after_unbind_is_not_kept(self) -> None:
        tts = _PacedTTS(TTSContextLevel.AUDIO, pace_s=0.005)
        kit, channel, backend, [session] = await _room(
            tts, config=TTSContextConfig(include_audio=True)
        )

        speaking = asyncio.create_task(channel.say(session, "a b c d e f"))
        await _heard(channel, session, _CHUNK_MS)
        channel.unbind_session(session)
        await speaking

        assert channel._tts_context.turns(session.id) == ()  # type: ignore[union-attr]
        assert channel._tts_context.sessions() == []  # type: ignore[union-attr]
        await kit.close()

    async def test_close_releases_every_context(self) -> None:
        tts = MockTTSProvider(context_level=TTSContextLevel.TEXT)
        kit, channel, backend, [session] = await _room(tts)
        await channel.say(session, "hello")

        await channel.close()

        assert tts.released == [session.id]
        await kit.close()


class TestStoreBounds:
    def test_oldest_turns_go_past_max_turns(self) -> None:
        store = TTSContextStore(TTSContextConfig(max_turns=2), TTSContextLevel.TEXT)
        store.open("s")
        for text in ("one", "two", "three"):
            store.add_user_turn("s", "u", text)

        assert [t.text for t in store.turns("s")] == ["two", "three"]

    def test_oldest_audio_goes_past_max_audio_seconds_and_its_text_stays(self) -> None:
        store = TTSContextStore(
            TTSContextConfig(include_audio=True, max_audio_seconds=1.5), TTSContextLevel.AUDIO
        )
        store.open("s")
        one_second = b"\x00\x00" * _RATE
        store.add_user_turn("s", "u", "first", audio=one_second, sample_rate=_RATE)
        store.add_user_turn("s", "u", "second", audio=one_second, sample_rate=_RATE)

        first, second = store.turns("s")
        assert (first.text, first.audio) == ("first", None)
        assert second.audio is not None
        assert store.audio_seconds("s") == pytest.approx(1.0)

    def test_release_forgets_the_session(self) -> None:
        store = TTSContextStore(TTSContextConfig(), TTSContextLevel.TEXT)
        store.open("s")
        store.add_user_turn("s", "u", "hello")

        store.release("s")

        assert store.turns("s") == ()
        assert store.sessions() == []
        store.add_user_turn("s", "u", "too late")
        assert store.sessions() == []

    def test_self_level_sees_only_its_own_turns(self) -> None:
        store = TTSContextStore(TTSContextConfig(), TTSContextLevel.SELF)
        store.open("s")
        store.add_user_turn("s", "u", "private words")

        context, _ = store.begin_assistant_turn("s")

        assert context.turns == ()

    def test_invalid_bounds_are_refused(self) -> None:
        with pytest.raises(ValueError):
            TTSContextConfig(max_turns=0)
        with pytest.raises(ValueError):
            TTSContextConfig(max_audio_seconds=-1)
