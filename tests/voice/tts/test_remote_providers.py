"""Check that the SDK voice channel accepts each remote native synthesizer."""

import secrets
from typing import Any

import pytest
from roomkit_providers.tts.azure_speech import AzureSpeechTTSConfig, AzureSpeechTTSProvider
from roomkit_providers.tts.elevenlabs import ElevenLabsConfig, ElevenLabsTTSProvider
from roomkit_providers.tts.fish_audio import FishAudioTTSConfig, FishAudioTTSProvider
from roomkit_providers.tts.fluxions import FluxionsTTSConfig, FluxionsTTSProvider
from roomkit_providers.tts.gemini import GeminiTTSConfig, GeminiTTSProvider
from roomkit_providers.tts.gradium import GradiumTTSConfig, GradiumTTSProvider
from roomkit_providers.tts.grok import GrokTTSConfig, GrokTTSProvider
from roomkit_providers.tts.rime import RimeTTSConfig, RimeTTSProvider
from roomkit_providers.tts.voxtral import VoxtralTTSConfig, VoxtralTTSProvider

from roomkit import VoiceChannel, voice
from roomkit.voice.backends.mock import MockVoiceBackend


@pytest.mark.parametrize(
    ("vendor", "config", "provider", "options"),
    [
        ("azure_speech", AzureSpeechTTSConfig, AzureSpeechTTSProvider, {"region": "westus"}),
        ("fluxions", FluxionsTTSConfig, FluxionsTTSProvider, {}),
        ("elevenlabs", ElevenLabsConfig, ElevenLabsTTSProvider, {}),
        ("fish_audio", FishAudioTTSConfig, FishAudioTTSProvider, {}),
        ("gemini", GeminiTTSConfig, GeminiTTSProvider, {}),
        ("gradium", GradiumTTSConfig, GradiumTTSProvider, {}),
        ("grok", GrokTTSConfig, GrokTTSProvider, {}),
        ("rime", RimeTTSConfig, RimeTTSProvider, {}),
        ("voxtral", VoxtralTTSConfig, VoxtralTTSProvider, {}),
    ],
)
async def test_remote_synthesizer(
    vendor: str, config: Any, provider: Any, options: dict[str, str]
) -> None:
    if vendor == "elevenlabs":
        assert voice.get_elevenlabs_provider() is provider
        assert voice.get_elevenlabs_config() is config
    elif vendor != "rime":
        assert getattr(voice, f"get_{vendor}_tts_config")() is config
        assert getattr(voice, f"get_{vendor}_tts_provider")() is provider
    settings = config(api_key=secrets.token_hex(), **options)
    client = provider(settings)
    try:
        assert client.default_voice == (
            settings.voice_id if hasattr(settings, "voice_id") else settings.voice
        )
        assert isinstance(client, voice.TTSProvider)
        channel = VoiceChannel("voice", backend=MockVoiceBackend(), tts=client)
        assert channel.channel_id == "voice"
    finally:
        await client.close()
