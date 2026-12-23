"""Gradium speech recognition plugs into both RoomKit input modes."""

from __future__ import annotations

import secrets

import pytest
from roomkit_providers.stt.gradium import GradiumSTTConfig, GradiumSTTProvider

from roomkit import VoiceChannel
from roomkit.models import AudioContent
from roomkit.voice.backends.mock import MockVoiceBackend
from roomkit.voice.pipeline import AudioPipelineConfig, MockVADProvider
from roomkit.voice.stt import STTMode


@pytest.mark.parametrize("local_vad", [False, True])
async def test_gradium_accepts_continuous_and_vad_gated_audio(local_vad: bool) -> None:
    provider = GradiumSTTProvider(GradiumSTTConfig(api_key=secrets.token_hex(16)))
    channel = VoiceChannel(
        "voice",
        stt=provider,
        stt_mode=STTMode.NATIVE,
        backend=MockVoiceBackend(),
        pipeline=AudioPipelineConfig(vad=MockVADProvider(events=[]) if local_vad else None),
    )
    try:
        assert provider.name == "GradiumSTT"
        assert provider.keeps_stream_across_turns
        assert provider.supports_speech_end
        assert provider.supports_language_override
    finally:
        await channel.close()
        await provider.close()


async def test_gradium_rejects_remote_recordings_before_connecting() -> None:
    provider = GradiumSTTProvider(GradiumSTTConfig(api_key=secrets.token_hex(16)))
    try:
        with pytest.raises(ValueError):
            await provider.transcribe(AudioContent(url="https://example.invalid/clip.wav"))
    finally:
        await provider.close()
