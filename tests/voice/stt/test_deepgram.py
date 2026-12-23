"""Use native Deepgram capabilities to select the RoomKit recognition mode."""

from __future__ import annotations

import secrets
from typing import Any

import pytest
from roomkit_providers.stt.deepgram import DeepgramSTTConfig, DeepgramSTTProvider

from roomkit import VoiceChannel
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.pipeline import AudioPipelineConfig, MockVADProvider


def _provider(**options: Any) -> DeepgramSTTProvider:
    return DeepgramSTTProvider(DeepgramSTTConfig(api_key=secrets.token_hex(16), **options))


@pytest.mark.parametrize(
    ("endpointing", "word_gap", "boundary"),
    [(False, None, False), (0, None, False), (100, None, True), (False, 1000, True)],
)
async def test_nova_stays_connected_with_or_without_boundaries(
    endpointing: bool | int, word_gap: int | None, boundary: bool
) -> None:
    provider = _provider(endpointing=endpointing, utterance_end_ms=word_gap)
    assert provider.name == "DeepgramSTT"
    assert provider.supports_speech_end is boundary
    assert provider.keeps_stream_across_turns
    assert provider.supports_streaming
    assert provider.supports_language_override
    await provider.close()


def test_speaker_segments_require_continuous_mode() -> None:
    stt = _provider(diarize_model="latest")
    assert stt.supports_diarization
    VoiceChannel("voice", stt=stt, backend=MockVoiceBackend(), pipeline=AudioPipelineConfig())
    with pytest.raises(ValueError, match="continuous mode"):
        VoiceChannel(
            "voice",
            stt=stt,
            backend=MockVoiceBackend(),
            pipeline=AudioPipelineConfig(vad=MockVADProvider(events=[])),
        )


def test_legacy_word_labels_can_follow_local_vad() -> None:
    stt = _provider(diarize=True)
    assert not stt.supports_diarization
    VoiceChannel(
        "voice",
        stt=stt,
        backend=MockVoiceBackend(),
        pipeline=AudioPipelineConfig(vad=MockVADProvider(events=[])),
    )
