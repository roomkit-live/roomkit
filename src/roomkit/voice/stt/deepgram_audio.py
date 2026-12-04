"""Describe the PCM sent to Deepgram and the options for a single batch transcript."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from roomkit.voice.base import AudioChunk, require_pcm16

if TYPE_CHECKING:
    from roomkit.voice.audio_frame import AudioFrame
    from roomkit.voice.stt.deepgram import DeepgramConfig


def pcm_format(audio: AudioChunk | AudioFrame) -> tuple[int, int]:
    """Validate the samples before labelling them linear16 on the wire."""
    if isinstance(audio, AudioChunk):
        require_pcm16(audio, "Deepgram STT")
    elif audio.sample_width != 2:
        raise ValueError("Deepgram STT requires 16-bit PCM audio")
    if audio.sample_rate <= 0 or audio.channels not in (1, 2):
        raise ValueError(
            "Deepgram STT requires a positive PCM sample rate and one or two channels"
        )
    return audio.sample_rate, audio.channels


def batch_options(config: DeepgramConfig, language: str | None) -> dict[str, Any]:
    """Request one mixed transcript and honor the host's privacy settings."""
    options: dict[str, Any] = {
        "model": config.model,
        "language": language or config.language,
        "smart_format": config.smart_format,
        "punctuate": config.punctuate,
        "multichannel": False,
    }
    for name in ("profanity_filter", "mip_opt_out", "filler_words", "redact", "extra"):
        value = getattr(config, name)
        if value:
            options[name] = value
    return options
