"""A VoiceChannel refuses a TTS chunk that is not 16-bit PCM (RMK-415, RFC §12.2)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import replace

import pytest

from roomkit import RoomKit, VoiceChannel
from roomkit.models.channel import ChannelBinding
from roomkit.models.context import RoomContext
from roomkit.models.enums import ChannelType
from roomkit.models.event import EventSource, RoomEvent, TextContent
from roomkit.models.room import Room
from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.base import AudioChunk, VoiceSession
from roomkit.voice.pipeline.aec.mock import MockAECProvider
from roomkit.voice.pipeline.config import AudioPipelineConfig, AudioPipelineContract
from roomkit.voice.pipeline.postprocessor import AudioPostProcessor
from roomkit.voice.pipeline.recorder import RecordingConfig
from roomkit.voice.pipeline.recorder.mock import MockAudioRecorder
from roomkit.voice.pipeline.resampler.mock import MockResamplerProvider
from roomkit.voice.tts.base import TTSProvider

AUDIO = b"ID3\x04\x00\x00"  # an even length: with a pipeline, AudioFrame would take it


class _TTS(TTSProvider):
    """A TTS streaming every chunk in *fmt*, as a vendor configured for it does."""

    def __init__(self, fmt: str) -> None:
        self._fmt = fmt

    @property
    def supports_streaming_input(self) -> bool:
        return True

    async def synthesize(self, text: str, *, voice: str | None = None) -> object:
        raise NotImplementedError

    async def synthesize_stream(
        self, text: str, *, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        yield AudioChunk(data=AUDIO, format=self._fmt)
        yield AudioChunk(data=b"", format=self._fmt, is_final=True)

    async def synthesize_stream_input(
        self, text_stream: AsyncIterator[str], *, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        async for _sentence in text_stream:
            yield AudioChunk(data=AUDIO, format=self._fmt)
        yield AudioChunk(data=b"", format=self._fmt, is_final=True)


class _Room:
    """One voice session on a VoiceChannel, and the three ways to make it speak."""

    def __init__(self, kit: RoomKit, channel: VoiceChannel, session: VoiceSession) -> None:
        self.kit, self.channel, self.session = kit, channel, session
        room_id = session.room_id
        self.binding = ChannelBinding(
            room_id=room_id, channel_id="voice-1", channel_type=ChannelType.VOICE
        )
        self.context = RoomContext(room=Room(id=room_id), bindings=[self.binding])

    def event(self, body: str) -> RoomEvent:
        return RoomEvent(
            room_id=self.session.room_id,
            source=EventSource(channel_id="ai-1", channel_type=ChannelType.AI),
            content=TextContent(body=body),
        )

    async def say(self) -> None:
        await self.channel.say(self.session, "Hello there.")

    async def deliver(self) -> None:
        await self.channel.deliver(self.event("Hello there."), self.binding, self.context)

    async def deliver_stream(self) -> None:
        async def text() -> AsyncIterator[str]:
            yield "Hello there."

        await self.channel.deliver_stream(text(), self.event(""), self.binding, self.context)


async def _room(
    backend: MockVoiceBackend, tts: TTSProvider, *, pipeline: bool | AudioPipelineConfig
) -> _Room:
    config = pipeline if isinstance(pipeline, AudioPipelineConfig) else AudioPipelineConfig()
    channel = VoiceChannel(
        "voice-1",
        tts=tts,
        backend=backend,
        pipeline=config if pipeline else None,
    )
    kit = RoomKit(voice=backend)
    kit.register_channel(channel)
    room = await kit.create_room()
    await kit.attach_channel(room.id, "voice-1")
    session = await kit.join(room.id, "voice-1", participant_id="user-1")
    assert isinstance(session, VoiceSession)
    return _Room(kit, channel, session)


Speak = Callable[[_Room], Awaitable[None]]
ENTRY_POINTS = pytest.mark.parametrize(
    "speak",
    [_Room.say, _Room.deliver, _Room.deliver_stream],
    ids=["say", "deliver", "deliver_stream"],
)
# The refusal is raised inside the TTS stream the backend reads, and every
# backend hands it back (RMK-448): say() and deliver() log it as a failed
# synthesis, deliver_stream() as the session's early stop (RFC §12.2 12s.d).
PIPELINE = pytest.mark.parametrize("pipeline", [False, True], ids=["no-pipeline", "pipeline"])


def _played(backend: MockVoiceBackend) -> bytes:
    return b"".join(data for _session_id, data in backend.sent_audio)


@ENTRY_POINTS
@PIPELINE
@pytest.mark.parametrize("fmt", ["mp3", "opus", "ulaw", "mulaw", "alaw"])
async def test_an_encoded_tts_chunk_is_refused_before_a_byte_plays(
    speak: Speak, pipeline: bool, fmt: str, caplog: pytest.LogCaptureFixture
) -> None:
    backend = MockVoiceBackend()
    room = await _room(backend, _TTS(fmt), pipeline=pipeline)
    refusal = f"VoiceChannel expects decoded PCM, got format '{fmt}'"

    await speak(room)

    assert refusal in caplog.text

    assert _played(backend) == b""
    await room.kit.close()


@ENTRY_POINTS
@PIPELINE
@pytest.mark.parametrize("fmt", ["pcm_s16le", "pcm"])
async def test_pcm_still_plays(speak: Speak, pipeline: bool, fmt: str) -> None:
    backend = MockVoiceBackend()
    room = await _room(backend, _TTS(fmt), pipeline=pipeline)

    await speak(room)

    assert _played(backend) == AUDIO
    await room.kit.close()


class _InPlaceEffect(AudioPostProcessor):
    def __init__(self, width: int, value: bytes) -> None:
        self.width, self.value = width, value

    @property
    def name(self) -> str:
        return f"effect-{self.width}"

    def process(self, frame: AudioFrame, stream: str) -> AudioFrame:
        if self.width == 2:
            frame.metadata["mix"] = {"mute": False}
        else:
            frame.metadata["mix"]["mute"] = True
        frame.data = self.value
        frame.sample_width = self.width
        return frame


class _ApplyMix(AudioPostProcessor):
    @property
    def name(self) -> str:
        return "mix"

    def process(self, frame: AudioFrame, stream: str) -> AudioFrame:
        if frame.metadata["mix"]["mute"]:
            frame.data = bytes(len(frame.data))
        return frame


@ENTRY_POINTS
@pytest.mark.parametrize("width", [1, 4])
async def test_postprocessor_width_warning_preserves_the_previous_effect(
    speak: Speak, width: int, caplog: pytest.LogCaptureFixture
) -> None:
    backend = MockVoiceBackend()
    effects = [_InPlaceEffect(2, b"AB"), _InPlaceEffect(width, bytes(width)), _ApplyMix()]
    room = await _room(
        backend, _TTS("pcm_s16le"), pipeline=AudioPipelineConfig(postprocessors=effects)
    )
    try:
        await speak(room)
        assert _played(backend) == b"AB"
        assert f"'effect-{width}' returned sample_width={width}" in caplog.text
    finally:
        await room.kit.close()


@pytest.mark.parametrize("width", [2, 4])
async def test_channel_taps_only_accepted_audio_in_its_preconversion_format(width: int) -> None:
    class Converter(MockResamplerProvider):
        def resample(
            self,
            frame: AudioFrame,
            target_rate: int,
            target_channels: int,
            target_width: int,
            stream: str,
        ) -> AudioFrame:
            frame.metadata["converted"] = True
            return replace(frame, data=bytes(width), sample_width=width)

    recorder, aec, backend = MockAudioRecorder(), MockAECProvider(), MockVoiceBackend()
    room = await _room(
        backend,
        _TTS("pcm"),
        pipeline=AudioPipelineConfig(
            aec=aec,
            recorder=recorder,
            recording_config=RecordingConfig(),
            resampler=Converter(),
            contract=AudioPipelineContract(),
        ),
    )
    try:
        await room.say()
        expected = [AUDIO] if width == 2 else []
        frames = [frame for _, frame in recorder.outbound_frames]
        assert [frame.data for frame in frames] == expected
        assert [frame.data for frame in aec.reference_frames] == expected
        assert all("converted" not in frame.metadata for frame in frames + aec.reference_frames)
        assert _played(backend) == (bytes(2) if width == 2 else b"")
    finally:
        await room.kit.close()
