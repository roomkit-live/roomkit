"""VoxtralSTTProvider's speaker labels, in a file and live (RFC §12.2.3).

Frames and answers are shaped as the live service sent them on 2026-10-21.
"""

from __future__ import annotations

import base64
from typing import Any

import pytest
from roomkit_providers.stt.voxtral import (
    VoxtralSTTConfig,
    VoxtralSTTProvider,
)

from roomkit import HookResult, HookTrigger, RoomKit, VoiceChannel
from roomkit.models.enums import EventType
from roomkit.voice.audio_frame import AudioFrame
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.base import AudioChunk, TranscriptionResult
from roomkit.voice.pipeline import AudioPipelineConfig, MockVADProvider
from tests.voice.stt.test_voxtral_stt import (
    _PCM_16K,
    Script,
    _collect,
    _done,
    _eventually,
    _Record,
    _scripted,
    _server,
)


def _segment(speaker: str | None, text: str) -> dict[str, Any]:
    return {
        "type": "transcription.segment",
        "text": text,
        "start": None,
        "end": None,
        "speaker_id": speaker,
    }


def _diarizing(url: str = "ws://unused", **config: Any) -> VoxtralSTTProvider:
    config.setdefault("diarized_pause_ms", 150)
    return VoxtralSTTProvider(
        VoxtralSTTConfig(
            api_key="test-key", realtime_url=url, diarize=True, turn_detection=None, **config
        )
    )


def _said(results: list[TranscriptionResult]) -> list[tuple[str | None, str]]:
    return [(r.speaker, r.text) for r in results if r.is_final]


class TestStreaming:
    async def test_the_session_asks_for_labels_and_names_the_references(self) -> None:
        record = _Record()
        async with _server(_scripted(record, on_end=[_done("")])) as url:
            await _collect(
                _diarizing(url, speaker_references={"Julie": b"RIFF-julie"}),
                AudioChunk(data=_PCM_16K, sample_rate=16000),
            )

        session = record.update["session"]
        assert session["diarize"] is True
        assert "turn_detection" not in session
        assert session["speaker_references"] == {"Julie": base64.b64encode(b"RIFF-julie").decode()}

    @pytest.mark.wallclock  # a real pause past diarized_pause_ms ends a turn
    async def test_each_speakers_turn_is_a_final_naming_them(self) -> None:
        # The live dialogue: a few words per segment, no turn events.
        record = _Record()
        script: Script = [
            _segment("speaker_1", "Hi,"),
            _segment("speaker_1", " Julie."),
            0.05,
            _segment("speaker_2", " Yes, I read it"),
            _segment("speaker_2", " this morning."),
            0.4,  # a pause longer than diarized_pause_ms ends speaker 2's turn
            _segment("speaker_2", " Friday works."),
        ]
        async with _server(_scripted(record, on_audio=script, on_end=[_done("")])) as url:
            results = await _collect(_diarizing(url), AudioChunk(data=_PCM_16K, sample_rate=16000))

        assert _said(results) == [
            ("1", "Hi, Julie."),
            ("2", "Yes, I read it this morning."),
            ("2", "Friday works."),
        ]
        assert all(len(r.segments) == 1 for r in results if r.is_final)


class TestVoiceChannel:
    async def test_two_voices_reach_the_room_named_on_one_session(self) -> None:
        record = _Record()
        script: Script = [
            _segment("speaker_1", "Did you read the report?"),
            _segment("speaker_2", " Yes, this morning."),
        ]
        handler = _scripted(record, on_audio=script, on_end=[_done("")])

        async with _server(handler) as url:
            stt = _diarizing(url)
            backend = MockVoiceBackend()
            channel = VoiceChannel(
                "voice-1", stt=stt, backend=backend, pipeline=AudioPipelineConfig()
            )
            kit = RoomKit(stt=stt, voice=backend)
            kit.register_channel(channel)
            transcripts: list[str] = []

            @kit.hook(HookTrigger.ON_TRANSCRIPTION)
            async def on_transcription(event: Any, ctx: Any) -> HookResult:
                transcripts.append(event.text)
                return HookResult.allow()

            room = await kit.create_room()
            await kit.attach_channel(room.id, "voice-1")
            session = await kit.join(room.id, "voice-1", participant_id="owner")
            await backend.simulate_audio_received(session, AudioFrame(data=_PCM_16K * 2))
            await _eventually(lambda: len(transcripts) == 2)
            events = await kit.store.list_events(room.id, offset=0, limit=20)
            await channel.close()

        said = [
            (e.metadata.get("sender_name"), e.content.body)
            for e in events
            if e.type == EventType.MESSAGE and e.source.channel_id == "voice-1"
        ]
        assert said == [
            ("Speaker 1", "Did you read the report?"),
            ("Speaker 2", "Yes, this morning."),
        ]
        assert record.connections == 1

    def test_behind_a_vad_the_channel_refuses_it(self) -> None:
        with pytest.raises(ValueError, match="labels speakers"):
            VoiceChannel(
                "voice-1",
                stt=_diarizing(),
                backend=MockVoiceBackend(),
                pipeline=AudioPipelineConfig(vad=MockVADProvider()),
            )
