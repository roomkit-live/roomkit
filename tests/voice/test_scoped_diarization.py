"""A delayed hook cannot publish into a later binding of the same microphone."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from roomkit import HookResult, HookTrigger, VoiceChannel
from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.base import SpeakerSegment, TranscriptionResult
from roomkit.voice.pipeline import AudioPipelineConfig, MockVADProvider
from roomkit.voice.stt.mock import MockSTTProvider
from tests.channel_tasks import settled
from tests.voice.test_pipeline_speakers import _Room, _utterance


class Recognizer(MockSTTProvider):
    supports_diarization = True
    supports_segmented_diarization = True

    def open_diarization_session(self) -> Recognizer:
        return Recognizer()

    async def transcribe(
        self, audio: AudioFrame, *, language: str | None = None
    ) -> TranscriptionResult:
        return TranscriptionResult(text="hello", segments=[SpeakerSegment("A", "hello")])


@pytest.mark.parametrize("moves", [False, True], ids=["bound again", "another room"])
async def test_rebinding_the_same_session_during_a_hook_discards_the_old_passage(
    moves: bool,
) -> None:
    stt = Recognizer()
    backend = MockVoiceBackend()
    voice = VoiceChannel(
        "voice-1",
        stt=stt,
        backend=backend,
        pipeline=AudioPipelineConfig(vad=MockVADProvider(events=_utterance() * 2)),
    )
    room = _Room(voice, backend, stt)
    entered, finish = asyncio.Event(), asyncio.Event()

    @room.kit.hook(HookTrigger.ON_TRANSCRIPTION)
    async def hold(event, ctx):
        entered.set()
        await finish.wait()
        return HookResult.allow()

    await room.start()
    try:
        session = room.session
        _, binding = voice._session_bindings[session.id]
        await room.frames(3)
        await asyncio.wait_for(entered.wait(), 3)
        left = room.room_id
        if moves:
            room.room_id = (await room.kit.create_room()).id
            await room.kit.attach_channel(room.room_id, "voice-1")
            await room.kit.join(room.room_id, "voice-1", session=session)
        else:
            voice.unbind_session(session)
            voice.bind_session(session, room.room_id, binding)
        finish.set()
        await settled(voice)
        assert not await room.messages(0)
        await room.frames(3)
        assert [msg.content.body for msg in await room.messages(1)] == ["hello"]
        if moves:
            room.room_id = left
            assert not await room.messages(0)
    finally:
        await room.kit.close()


async def test_blocked_segments_leave_the_pending_reply_alone() -> None:
    stt = Recognizer()
    backend = MockVoiceBackend()
    voice = VoiceChannel(
        "voice-1",
        stt=stt,
        backend=backend,
        pipeline=AudioPipelineConfig(vad=MockVADProvider(events=_utterance())),
    )
    room = _Room(voice, backend, stt)
    supersede = AsyncMock(return_value=False)
    voice._supersede_unheard_turn = supersede

    @room.kit.hook(HookTrigger.ON_TRANSCRIPTION)
    async def block(event, ctx):
        return HookResult.block("blocked")

    await room.start()
    try:
        await room.frames(3)
        await settled(voice)
        supersede.assert_not_awaited()
        assert not await room.messages(0)
    finally:
        await room.kit.close()
