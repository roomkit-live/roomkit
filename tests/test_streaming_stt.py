"""One voice provider contract for prefix decoding and native previews (RFC §12.2)."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any
from unittest.mock import AsyncMock

import pytest

from roomkit import HookExecution, HookResult, HookTrigger, RoomKit, VoiceChannel
from roomkit.channels import _voice_stt
from roomkit.core.task_utils import cancel_and_wait
from roomkit.telemetry import Attr, MockTelemetryProvider, SpanKind
from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.base import AudioChunk, TranscriptionResult
from roomkit.voice.pipeline import AudioPipelineConfig, MockVADProvider
from roomkit.voice.pipeline.vad.base import VADEvent, VADEventType
from roomkit.voice.stt import MockSTTProvider, StreamingSTTAdapter, StreamingSTTConfig
from roomkit.voice.tts import MockTTSProvider
from tests.channel_tasks import settled


async def chunks(*items: AudioChunk) -> AsyncIterator[AudioChunk]:
    for item in items:
        yield item


async def queued(queue: asyncio.Queue[AudioChunk | None]) -> AsyncIterator[AudioChunk]:
    while (item := await queue.get()) is not None:
        yield item


def block(value: int = 1) -> AudioChunk:
    # 100 ms, stereo at 8 kHz.
    return AudioChunk(bytes([value]) * 3200, 8000, 2, "pcm", timestamp_ms=17)


async def test_prefixes_advance_in_audio_time_and_preserve_the_final() -> None:
    provider = MockSTTProvider(["bon", "bonjour", "bonjour"], languages=["fr", None, "fr-CA"])
    stt = StreamingSTTAdapter(provider, config=StreamingSTTConfig(interval_ms=200))
    assert stt.supports_streaming and stt.requires_stream_end and stt.supports_language_override
    queue: asyncio.Queue[AudioChunk | None] = asyncio.Queue()
    async with asyncio.timeout(3):
        results = stt.transcribe_stream(queued(queue), language="fr")
        for i, text in enumerate(("bon", "bonjour")):
            queue.put_nowait(block(1))
            queue.put_nowait(block(2))
            result = await anext(results)
            assert (result.text, result.is_final, result.language) == (
                text,
                False,
                ["fr", None][i],
            )
        queue.put_nowait(AudioChunk(b"", is_final=True))
        assert [r async for r in results] == [TranscriptionResult("bonjour", language="fr-CA")]
    assert provider.languages_requested == ["fr"] * 3
    data = block().data + block(2).data
    assert provider.calls == [
        AudioChunk(data, 8000, 2, "pcm", 17),
        AudioChunk(data * 2, 8000, 2, "pcm", 17),
        AudioChunk(data * 2, 8000, 2, "pcm", 17, is_final=True),
    ]


async def test_a_busy_preview_coalesces_audio_and_ends_before_the_final() -> None:
    provider = MockSTTProvider()
    started = asyncio.Event()
    stalled = asyncio.Event()
    release = asyncio.Event()
    finish = asyncio.Event()
    ended = asyncio.Event()
    sizes = []

    async def decode(chunk: AudioChunk) -> TranscriptionResult:
        sizes.append(len(chunk.data))
        if chunk.is_final:
            # A decode the preview abandoned ends before the final pass starts:
            # in a thread it could not be stopped, and would run beside it.
            assert ended.is_set()
            return TranscriptionResult("final", words=[{"word": "final"}])
        if not started.is_set():
            started.set()
            await release.wait()
            return TranscriptionResult("first")
        stalled.set()
        await finish.wait()
        ended.set()
        return TranscriptionResult("abandoned")

    async def audio() -> AsyncIterator[AudioChunk]:
        yield block()
        await started.wait()
        for _ in range(5):
            yield block()
        release.set()
        await stalled.wait()
        yield AudioChunk(b"1234", 8000, 2, is_final=True)
        pytest.fail("read past the explicit end of audio")

    provider.transcribe = AsyncMock(side_effect=decode)
    stt = StreamingSTTAdapter(provider, config=StreamingSTTConfig(interval_ms=100))
    async with asyncio.timeout(3):
        results = stt.transcribe_stream(audio())
        assert (await anext(results)).text == "first"
        final = asyncio.ensure_future(anext(results))
        await asyncio.sleep(0)
        assert not final.done()
        finish.set()
        assert await final == TranscriptionResult("final", words=[{"word": "final"}])
        assert [r async for r in results] == []
    assert sizes == [3200, 19200, 19204]


async def test_a_failed_input_waits_for_a_prefix_decode_running_in_a_thread() -> None:
    running = 0
    peak = 0
    entered = threading.Event()
    go = threading.Event()
    fail = asyncio.Event()

    def decode_in_thread() -> TranscriptionResult:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        entered.set()
        go.wait(2)
        running -= 1
        return TranscriptionResult("prefix")

    class ThreadDecoder(MockSTTProvider):
        async def transcribe(self, audio: Any, **kwargs: Any) -> TranscriptionResult:
            return await asyncio.to_thread(decode_in_thread)

    async def audio() -> AsyncIterator[AudioChunk]:
        yield block()
        await fail.wait()
        raise OSError("source")

    stt = StreamingSTTAdapter(ThreadDecoder(), config=StreamingSTTConfig(interval_ms=100))

    async def consume() -> None:
        async for _ in stt.transcribe_stream(audio()):
            pass

    task = asyncio.create_task(consume())
    async with asyncio.timeout(3):
        await asyncio.to_thread(entered.wait, 2)
        fail.set()
        # The stream holds until the thread's decode ends, which only go allows.
        await asyncio.wait({task}, timeout=0.05)
        assert not task.done()
        go.set()
        with pytest.raises(OSError, match="source"):
            await task
    assert running == 0 and peak == 1


async def test_a_cancelled_stream_cuts_a_prefix_decode_that_never_ends() -> None:
    entered = asyncio.Event()
    cut = asyncio.Event()

    class HungDecoder(MockSTTProvider):
        async def transcribe(self, audio: Any, **kwargs: Any) -> TranscriptionResult:
            entered.set()
            try:
                await asyncio.Future()
            finally:
                cut.set()
            raise AssertionError("unreachable")

    stt = StreamingSTTAdapter(HungDecoder(), config=StreamingSTTConfig(interval_ms=100))
    queue: asyncio.Queue[AudioChunk | None] = asyncio.Queue()
    queue.put_nowait(block())

    async def consume() -> None:
        async for _ in stt.transcribe_stream(queued(queue)):
            pass

    task = asyncio.create_task(consume())
    async with asyncio.timeout(3):
        await entered.wait()
        task.cancel()
        await asyncio.wait({task})
    assert task.cancelled() and cut.is_set()


class _Native(MockSTTProvider):
    def __init__(self) -> None:
        super().__init__(streaming=True)
        self.stopped = asyncio.Event()

    async def transcribe_stream(
        self, audio_stream: AsyncIterator[AudioChunk], *, language: str | None = None
    ) -> AsyncIterator[TranscriptionResult]:
        self.languages_requested.append(language)
        try:
            async for chunk in audio_stream:
                self.calls.append(chunk)
                yield TranscriptionResult(" ", is_speech_start=True)
                yield TranscriptionResult("brouillon", confidence=0.4, is_speech_end=True)
                yield TranscriptionResult("brouillon", is_final=False)
                raise RuntimeError("preview unavailable")
        finally:
            self.stopped.set()


async def test_native_endpoint_is_only_a_preview_and_failure_does_not_lose_audio() -> None:
    provider = MockSTTProvider(["bonjour"])
    preview = _Native()
    stt = StreamingSTTAdapter(provider, preview=preview)
    queue: asyncio.Queue[AudioChunk | None] = asyncio.Queue()
    results = stt.transcribe_stream(queued(queue), language="fr")
    async with asyncio.timeout(3):
        queue.put_nowait(block())
        assert await anext(results) == TranscriptionResult(
            "brouillon", is_final=False, confidence=0.4
        )
        await preview.stopped.wait()
        assert provider.calls == []
        queue.put_nowait(block(2))
        queue.put_nowait(None)
        assert [r async for r in results] == [TranscriptionResult("bonjour")]
    assert preview.languages_requested == provider.languages_requested == ["fr"]
    assert preview.calls == [block()]
    assert provider.calls == [AudioChunk(block().data + block(2).data, 8000, 2, "pcm", 17, True)]


@pytest.mark.parametrize("cancel", [True, False])
async def test_cancellation_and_early_close_release_input_without_a_final(cancel: bool) -> None:
    stopped = asyncio.Event()

    async def source() -> AsyncIterator[AudioChunk]:
        try:
            yield block()
            await asyncio.Future()
        finally:
            stopped.set()

    provider = MockSTTProvider()
    stt = StreamingSTTAdapter(provider, config=StreamingSTTConfig(interval_ms=100))
    async with asyncio.timeout(3), aclosing(stt.transcribe_stream(source())) as results:
        assert not (await anext(results)).is_final
        if cancel:
            pending = asyncio.ensure_future(anext(results))
            await asyncio.sleep(0)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
    assert stopped.is_set()
    assert len(provider.calls) == 1


async def test_streams_are_isolated_and_empty_audio_never_calls_stt() -> None:
    provider = MockSTTProvider()
    stt = StreamingSTTAdapter(provider)

    async def run(i: int) -> None:
        results = [r async for r in stt.transcribe_stream(chunks(block(i)), language=str(i))]
        assert len(results) == 1 and results[0].is_final

    await asyncio.gather(run(1), run(2))
    assert [r async for r in stt.transcribe_stream(chunks(AudioChunk(b"")))] == []
    assert sorted(
        (lang, c.data)
        for lang, c in zip(provider.languages_requested, provider.calls, strict=True)
    ) == [("1", block(1).data), ("2", block(2).data)]


@pytest.mark.parametrize(
    "bad",
    [
        AudioChunk(b"x", 8000, 2),
        AudioChunk(b"1234", 0, 2),
        AudioChunk(b"1234", 8000, 0),
        AudioChunk(b"1234", 8000, 2, "opus"),
        AudioChunk(b"1234", 16000, 2),
        AudioChunk(b"1234", 8000, 1),
        block(2),
    ],
)
async def test_invalid_or_oversized_audio_is_never_finalized(bad: AudioChunk) -> None:
    provider = MockSTTProvider()
    stt = StreamingSTTAdapter(provider, config=StreamingSTTConfig(max_segment_ms=150))
    with pytest.raises(ValueError):
        await anext(stt.transcribe_stream(chunks(block(), bad)))
    assert not provider.calls


async def test_source_and_final_errors_propagate() -> None:
    async def failed() -> AsyncIterator[AudioChunk]:
        yield block()
        raise OSError("source")

    provider = MockSTTProvider()
    stt = StreamingSTTAdapter(provider)
    with pytest.raises(OSError, match="source"):
        await anext(stt.transcribe_stream(failed()))
    provider.transcribe = AsyncMock(
        return_value=TranscriptionResult("unconfirmed", is_final=False)
    )
    with pytest.raises(ValueError, match="final"):
        await anext(stt.transcribe_stream(chunks(block())))
    provider.transcribe = AsyncMock(side_effect=RuntimeError("decoder"))
    with pytest.raises(RuntimeError, match="decoder"):
        await anext(stt.transcribe_stream(chunks(block())))


async def test_capabilities_validation_and_lifecycle() -> None:
    class Legacy(MockSTTProvider):
        supports_language_override = False

        async def transcribe(self, audio: Any) -> TranscriptionResult:
            return TranscriptionResult("ok")

    provider = Legacy()
    preview = _Native()
    with pytest.raises(ValueError, match="preview"):
        StreamingSTTAdapter(provider, preview=MockSTTProvider())
    with pytest.raises(ValueError, match="preview"):
        StreamingSTTAdapter(preview, preview=preview)
    with pytest.raises(ValueError, match="interval_ms"):
        StreamingSTTConfig(interval_ms=0)
    with pytest.raises(ValueError, match="max_segment_ms"):
        StreamingSTTConfig(max_segment_ms=-1)
    stt = StreamingSTTAdapter(provider, preview=preview)
    assert not stt.supports_language_override
    with pytest.raises(ValueError, match="language"):
        await anext(stt.transcribe_stream(chunks(block()), language="fr"))
    assert (await stt.transcribe(block())).text == "ok"
    for engine in (provider, preview):
        engine.warmup = AsyncMock()
        engine.close = AsyncMock()
    preview.close.side_effect = RuntimeError("cleanup")
    await stt.warmup()
    with pytest.raises(RuntimeError, match="cleanup"):
        await stt.close()
    await stt.close()
    for engine in (provider, preview):
        engine.warmup.assert_awaited_once()
        engine.close.assert_awaited_once()


@pytest.mark.parametrize("final", ["", "bonjour"])
async def test_only_full_audio_can_supply_the_voice_turn(final: str) -> None:
    backend = MockVoiceBackend()
    provider = MockSTTProvider(["brouillon", final, "unexpected retry"])
    stt = StreamingSTTAdapter(provider, config=StreamingSTTConfig(interval_ms=100))
    with pytest.raises(ValueError, match="local VAD"):
        VoiceChannel("continuous", backend=backend, stt=stt)
    vad = MockVADProvider(
        events=[
            VADEvent(type=VADEventType.SPEECH_START),
            None,
            VADEvent(type=VADEventType.SPEECH_END, audio_bytes=bytes(3200)),
        ]
    )
    channel = VoiceChannel(
        "voice", stt=stt, backend=backend, pipeline=AudioPipelineConfig(vad=vad)
    )
    kit = RoomKit(stt=stt, voice=backend)
    kit.register_channel(channel)
    seen = []
    preview = asyncio.Event()

    @kit.hook(HookTrigger.ON_PARTIAL_TRANSCRIPTION, execution=HookExecution.ASYNC)
    async def on_preview(event, ctx):
        seen.append(event.text)
        preview.set()

    @kit.hook(HookTrigger.ON_TRANSCRIPTION)
    async def on_final(event, ctx):
        seen.append(event.text)
        return HookResult.allow()

    try:
        room = await kit.create_room()
        await kit.attach_channel(room.id, "voice")
        session = await kit.connect_voice(room.id, "one", "voice")
        async with asyncio.timeout(3):
            for _ in range(2):
                await backend.simulate_audio_received(session, AudioFrame(data=bytes(3200)))
            await preview.wait()
            await backend.simulate_audio_received(session, AudioFrame(data=bytes(3200)))
            await settled(channel)
        assert seen == (["brouillon", final] if final else ["brouillon"])
        assert len(provider.calls) == 2
    finally:
        await kit.close()


class _Recognizer(MockSTTProvider):
    """Previews every prefix; keeps the audio of each complete recognition,
    which takes *delay* seconds."""

    def __init__(self, delay: float = 0.0) -> None:
        super().__init__(["bonjour"])
        self.delay = delay
        self.complete: list[bytes] = []

    async def transcribe(self, audio: Any, **kwargs: Any) -> TranscriptionResult:
        if isinstance(audio, AudioFrame) or audio.is_final:
            self.complete.append(bytes(audio.data))
            await asyncio.sleep(self.delay)
        return TranscriptionResult("bonjour")


class _AdaptedRoom:
    """A voice channel over an adapted *stt*, its VAD cutting *segment* from
    four 100 ms frames, and what reached the room."""

    def __init__(self, stt: StreamingSTTAdapter, segment: bytes, telemetry: Any = None) -> None:
        vad = MockVADProvider(
            events=[
                VADEvent(type=VADEventType.SPEECH_START),
                None,
                None,
                VADEvent(type=VADEventType.SPEECH_END, audio_bytes=segment),
            ]
        )
        self.backend = MockVoiceBackend()
        self.channel = VoiceChannel(
            "voice", stt=stt, backend=self.backend, pipeline=AudioPipelineConfig(vad=vad)
        )
        self.kit = RoomKit(voice=self.backend, telemetry=telemetry)
        self.kit.register_channel(self.channel)
        self.seen: list[str] = []
        self.errors: list[Any] = []

        @self.kit.hook(HookTrigger.ON_TRANSCRIPTION)
        async def on_final(event, ctx):
            self.seen.append(event.text)
            return HookResult.allow()

        @self.kit.on("stt_error")
        async def on_error(event):
            self.errors.append(event)

    async def connect(self) -> Any:
        room = await self.kit.create_room()
        await self.kit.attach_channel(room.id, "voice")
        return await self.kit.connect_voice(room.id, "one", "voice")

    async def speak(self, session: Any, frames: int) -> None:
        for _ in range(frames):
            await self.backend.simulate_audio_received(session, AudioFrame(data=bytes(3200)))


@pytest.mark.parametrize(
    ("max_segment_ms", "delay", "spoken"),
    [(150, 0.0, 0), (30_000, 0.05, 0), (30_000, 0.0, 1)],
    ids=["past-the-recording-bound", "slower-than-the-stream-deadline", "the-vad-segment"],
)
async def test_an_adapted_turn_is_one_complete_recognition_of_the_vad_segment(
    max_segment_ms: int, delay: float, spoken: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def stream_deadline(task: asyncio.Task[None], session_id: str) -> None:
        # The 5 s a channel gives a stream to end, on the test's scale.
        await asyncio.wait({task}, timeout=0.02)
        await cancel_and_wait(task)

    monkeypatch.setattr(_voice_stt, "_await_stream_end", stream_deadline)
    decoder = _Recognizer(delay)
    config = StreamingSTTConfig(interval_ms=100, max_segment_ms=max_segment_ms)
    # 400 ms at 16 kHz. The VAD's segment, once *spoken* differs, is not the
    # audio the stream was fed: only the segment is the utterance.
    segment = bytes([spoken, 0]) * 6400
    telemetry = MockTelemetryProvider()
    room = _AdaptedRoom(StreamingSTTAdapter(decoder, config=config), segment, telemetry)
    try:
        session = await room.connect()
        async with asyncio.timeout(3):
            await room.speak(session, 4)
            await settled(room.channel)
    finally:
        await room.kit.close()
    assert (room.seen, room.errors) == (["bonjour"], [])
    assert decoder.complete == [segment]
    recognitions = [s for s in telemetry.spans if s.kind == SpanKind.STT_TRANSCRIBE]
    assert [(s.name, s.attributes[Attr.STT_MODE]) for s in recognitions] == [
        ("stt.adapted", "adapted")
    ]


async def test_a_preview_hook_under_way_when_the_speech_ends_runs_to_its_end() -> None:
    decoder = _Recognizer()
    stt = StreamingSTTAdapter(decoder, config=StreamingSTTConfig(interval_ms=100))
    room = _AdaptedRoom(stt, bytes(6400))
    entered, release = asyncio.Event(), asyncio.Event()
    finished: list[str] = []

    @room.kit.hook(HookTrigger.ON_PARTIAL_TRANSCRIPTION, execution=HookExecution.ASYNC)
    async def on_preview(event, ctx):
        entered.set()
        await release.wait()
        finished.append(event.text)

    try:
        session = await room.connect()
        async with asyncio.timeout(3):
            await room.speak(session, 2)
            await entered.wait()
            await room.speak(session, 2)  # the speech ends while the hook runs
            release.set()
            await settled(room.channel)
    finally:
        await room.kit.close()
    assert finished and set(finished) == {"bonjour"}
    assert room.seen == ["bonjour"]


async def test_closing_the_kit_cuts_a_preview_decode_that_never_ends() -> None:
    entered = asyncio.Event()
    cut = asyncio.Event()

    class HungPreviews(MockSTTProvider):
        async def transcribe(self, audio: Any, **kwargs: Any) -> TranscriptionResult:
            if isinstance(audio, AudioFrame):
                return TranscriptionResult("bonjour")
            entered.set()
            try:
                await asyncio.Future()
            finally:
                cut.set()
            raise AssertionError("unreachable")

    stt = StreamingSTTAdapter(HungPreviews(), config=StreamingSTTConfig(interval_ms=100))
    room = _AdaptedRoom(stt, bytes(6400))
    session = await room.connect()
    async with asyncio.timeout(3):
        await room.speak(session, 2)
        await entered.wait()
        await room.speak(session, 2)  # the turn waits for the decode under way
        await room.kit.close()
    assert cut.is_set() and room.seen == []


async def test_closing_the_kit_during_a_preview_hook_cuts_the_decode_under_way() -> None:
    hooked = asyncio.Event()
    decoding = asyncio.Event()
    cut = asyncio.Event()

    class SecondPrefixHangs(MockSTTProvider):
        async def transcribe(self, audio: Any, **kwargs: Any) -> TranscriptionResult:
            if not hooked.is_set():
                return TranscriptionResult("bon")
            decoding.set()
            try:
                await asyncio.Future()
            finally:
                cut.set()
            raise AssertionError("unreachable")

    stt = StreamingSTTAdapter(SecondPrefixHangs(), config=StreamingSTTConfig(interval_ms=100))
    room = _AdaptedRoom(stt, bytes(6400))

    @room.kit.hook(HookTrigger.ON_PARTIAL_TRANSCRIPTION, execution=HookExecution.ASYNC)
    async def on_preview(event, ctx):
        hooked.set()
        await asyncio.Future()  # the channel hands its previews on here

    session = await room.connect()
    async with asyncio.timeout(3):
        await room.speak(session, 1)
        await hooked.wait()
        await room.speak(session, 1)
        await decoding.wait()
        await room.kit.close()
    # Closed with the stream, not left to the garbage collector.
    assert cut.is_set()


@pytest.mark.parametrize(("empty_final", "expected"), [(True, None), (False, "preview")])
async def test_blank_final_retracts_a_native_preview(
    empty_final: bool, expected: str | None
) -> None:
    class Recognizer(MockSTTProvider):
        async def transcribe_stream(
            self, audio_stream: AsyncIterator[AudioChunk], *, language: str | None = None
        ) -> AsyncIterator[TranscriptionResult]:
            async for _ in audio_stream:
                pass
            yield TranscriptionResult("preview", is_final=False)
            if empty_final:
                yield TranscriptionResult("")

    stt = Recognizer(streaming=True)
    backend = MockVoiceBackend()
    channel = VoiceChannel(
        "voice", stt=stt, backend=backend, pipeline=AudioPipelineConfig(vad=MockVADProvider())
    )
    kit = RoomKit(stt=stt, voice=backend)
    kit.register_channel(channel)
    try:
        room = await kit.create_room()
        await kit.attach_channel(room.id, "voice")
        session = await kit.connect_voice(room.id, "one", "voice")
        channel._start_stt_stream(session, room.id)
        state = channel._end_stt_stream(session.id)
        assert state is not None and state.task is not None
        await state.task
        assert not state.error
        assert (
            state.final_text if state.final_text is not None else state.partial_text
        ) == expected
    finally:
        await kit.close()


async def test_past_the_recording_bound_previews_stop_and_a_batch_call_reads_it_all() -> None:
    provider = MockSTTProvider(["bon", "bonjour tout le monde"])
    config = StreamingSTTConfig(interval_ms=100, max_segment_ms=150)
    stt = StreamingSTTAdapter(provider, config=config)
    queue: asyncio.Queue[AudioChunk | None] = asyncio.Queue()
    async with asyncio.timeout(3):
        results = stt.transcribe_stream(queued(queue))
        queue.put_nowait(block())
        assert (await anext(results)).text == "bon"
        for _ in range(3):
            queue.put_nowait(block())  # past 150 ms: recorded no more, previewed no more
        queue.put_nowait(None)
        # Only a complete pass elsewhere, the channel's, can confirm the utterance.
        with pytest.raises(ValueError, match="max_segment_ms"):
            await anext(results)
    assert len(provider.calls) == 1
    whole = AudioFrame(data=bytes(3200 * 4), sample_rate=8000, channels=2)
    assert (await stt.transcribe(whole)).text == "bonjour tout le monde"


class _PreviewDecoder(MockSTTProvider):
    @property
    def supports_batch_previews(self) -> bool:
        return True


async def test_auto_previews_are_channel_local_and_preserve_ownership() -> None:
    decoder = _PreviewDecoder()
    decoder.close = AsyncMock()
    live = VoiceChannel(
        "live",
        stt=decoder,
        pipeline=AudioPipelineConfig(vad=MockVADProvider()),
        streaming=False,
        close_providers=False,
    )
    once = VoiceChannel(
        "once",
        stt=decoder,
        stt_mode="batch",
        pipeline=AudioPipelineConfig(vad=MockVADProvider()),
        close_providers=False,
    )
    manual = VoiceChannel("manual", stt=decoder, batch_mode=True)
    assert isinstance(live._stt, StreamingSTTAdapter)
    assert once._stt is decoder and manual._stt is decoder
    assert live.info["stt"] == decoder.name
    assert not decoder.supports_streaming
    await live.close()
    await once.close()
    decoder.close.assert_not_awaited()
    await manual.close()
    decoder.close.assert_awaited_once()


async def test_wrapped_providers_record_the_kits_telemetry() -> None:
    # A provider reads the telemetry the kit hands its channel, as the
    # Sherpa-ONNX and ElevenLabs providers do for their inference metrics.
    class Recording:
        def record(self, name: str) -> None:
            telemetry = getattr(self, "_telemetry", None)
            if telemetry is not None:
                telemetry.record_metric(name, 1.0)

    class Decoder(Recording, _PreviewDecoder):
        async def transcribe(self, audio: Any, **kwargs: Any) -> TranscriptionResult:
            self.record("stt.inner")
            return await super().transcribe(audio, **kwargs)

    class Engine(Recording, MockTTSProvider):
        supports_sentence_synthesis = True

        async def synthesize(self, text: str, *, voice: str | None = None) -> Any:
            self.record("tts.inner")
            return await super().synthesize(text, voice=voice)

    telemetry = MockTelemetryProvider()
    kit = RoomKit(telemetry=telemetry)
    channel = VoiceChannel(
        "v",
        stt=Decoder(),
        tts=Engine(),
        backend=MockVoiceBackend(),
        pipeline=AudioPipelineConfig(vad=MockVADProvider()),
    )
    kit.register_channel(channel)
    try:
        assert isinstance(channel._stt, StreamingSTTAdapter)
        await channel._stt.transcribe(AudioFrame(data=bytes(320)))
        await channel._tts.synthesize("Bonjour.")
        assert {"stt.inner", "tts.inner"} <= {m["name"] for m in telemetry.metrics}
    finally:
        await kit.close()


def test_auto_keeps_native_streams_and_explicit_adapters() -> None:
    for provider in (_PreviewDecoder(streaming=True), StreamingSTTAdapter(_PreviewDecoder())):
        channel = VoiceChannel(
            "v", stt=provider, pipeline=AudioPipelineConfig(vad=MockVADProvider())
        )
        assert channel._stt is provider
    with pytest.raises(ValueError):
        VoiceChannel("v", stt=MockSTTProvider(), stt_mode="typo")


def test_offline_sherpa_offers_previews_but_its_transducer_uses_its_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import ModuleType

    from roomkit.voice.stt import SherpaOnnxSTTConfig, SherpaOnnxSTTProvider

    monkeypatch.setitem(sys.modules, "sherpa_onnx", ModuleType("sherpa_onnx"))
    for mode in ("whisper", "transducer"):
        decoder = SherpaOnnxSTTProvider(SherpaOnnxSTTConfig(mode=mode))
        assert decoder.supports_batch_previews == (mode == "whisper")
        channel = VoiceChannel(
            "v", stt=decoder, pipeline=AudioPipelineConfig(vad=MockVADProvider())
        )
        assert isinstance(channel._stt, StreamingSTTAdapter) == (mode == "whisper")
