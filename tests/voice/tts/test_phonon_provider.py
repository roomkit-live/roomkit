"""Test native Phonon at the SDK boundary without a checkpoint or microphone."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from roomkit_providers.tts.phonon import PhononTTSConfig, PhononTTSProvider

from roomkit import VoiceChannel
from roomkit.providers.ai import ProviderError
from roomkit.voice import TTSProvider, get_phonon_tts_config, get_phonon_tts_provider
from roomkit.voice.backends.mock import MockVoiceBackend


def test_lazy_getters_return_the_native_types() -> None:
    assert get_phonon_tts_config() is PhononTTSConfig
    assert get_phonon_tts_provider() is PhononTTSProvider


async def test_voice_channel_can_use_phonon_without_python_ptts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "ptts", None)
    config = PhononTTSConfig(
        model=str(tmp_path / "absent"),
        language="fr",
        voice="Coralie",
        duration_delta=-0.2,
    )
    tts = PhononTTSProvider(config)
    try:
        assert isinstance(tts, TTSProvider)
        assert tts.default_voice == "Coralie"
        assert tts.supports_sentence_synthesis and not tts.supports_streaming_input
        channel = VoiceChannel("voice", backend=MockVoiceBackend(), tts=tts)
        assert channel.supports_streaming_delivery
        frames = [frame async for frame in tts.synthesize_stream(" ")]
        assert [(f.sample_rate, f.is_final, f.data) for f in frames] == [(24000, True, b"")]
        with pytest.raises(ProviderError, match="no checkpoint"):
            await tts.warmup()
    finally:
        await tts.close()


def test_missing_phonon_wheel_does_not_break_voice_imports() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules["roomkit_providers"] = None
from roomkit.voice.tts import MockTTSProvider, StripEmoji, TTSProvider
assert issubclass(MockTTSProvider, TTSProvider)
try:
    from roomkit.voice.tts import PhononTTSProvider
except ImportError as error:
    assert "roomkit-providers>=0.12.0" in str(error), error
else:
    raise AssertionError("expected the native Phonon wheel to be required")
""",
        ],
        check=True,
    )


@pytest.mark.skipif(not os.getenv("PHONON_TEST_MODEL"), reason="requires a cached Phonon model")
async def test_offline_warmup_and_voice_selection() -> None:
    voice = os.environ.get("PHONON_TEST_VOICE", "Coralie")
    tts = PhononTTSProvider(
        PhononTTSConfig(model=os.environ["PHONON_TEST_MODEL"], language="fr", voice=voice)
    )
    try:
        await tts.warmup()
        voices = await tts.list_voices(language="fr", query=voice)
        assert any(item.name == voice for item in voices)
    finally:
        await tts.close()
