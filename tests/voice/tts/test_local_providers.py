"""SDK compatibility paths for local speech synthesizers."""

from __future__ import annotations

import sys

import pytest
from roomkit_providers.tts.neutts import NeuTTSConfig, NeuTTSProvider
from roomkit_providers.tts.qwen3 import Qwen3TTSConfig, Qwen3TTSProvider, VoiceCloneConfig
from roomkit_providers.tts.vui import VuiTTSConfig, VuiTTSProvider, VuiVoice

from roomkit import VoiceChannel, voice
from roomkit.voice.backends.mock import MockVoiceBackend


def test_local_synthesis_getters_use_the_provider_package() -> None:
    assert voice.get_neutts_config() is NeuTTSConfig
    assert voice.get_neutts_provider() is NeuTTSProvider
    assert voice.get_qwen3_tts_config() is Qwen3TTSConfig
    assert voice.get_qwen3_tts_provider() is Qwen3TTSProvider
    assert voice.get_qwen3_voice_clone_config() is VoiceCloneConfig
    assert voice.get_vui_tts_config() is VuiTTSConfig
    assert voice.get_vui_tts_provider() is VuiTTSProvider
    assert voice.get_vui_voice() is VuiVoice


def test_old_neutts_import_refuses_nano_options() -> None:
    from roomkit.voice.tts import NeuTTSConfig as LegacyConfig

    with pytest.raises(ValueError, match="backbone_repo"):
        LegacyConfig(**{"backbone_repo": "nano"})


async def test_neutts_mini_channel_without_python_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "neutts", None)
    provider = NeuTTSProvider(NeuTTSConfig(language="fr"))
    try:
        channel = VoiceChannel("voice", backend=MockVoiceBackend(), tts=provider)
        assert channel.supports_streaming_delivery
        frames = [frame async for frame in provider.synthesize_stream(" ")]
        assert [(f.sample_rate, f.is_final, f.data) for f in frames] == [(24000, True, b"")]
    finally:
        await provider.close()
