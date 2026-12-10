"""One bound microphone's caller-delimited STT audio."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from roomkit.voice.audio_frame import AudioFrame

if TYPE_CHECKING:
    from roomkit.voice.base import VoiceSession

logger = logging.getLogger("roomkit.voice")


@dataclass
class BatchBuffer:
    session: VoiceSession
    data: bytearray = field(default_factory=bytearray)
    format: tuple[int, int, int] | None = None

    def append(self, frame: AudioFrame, limit: int) -> None:
        if not frame.data:
            return
        if len(self.data) + len(frame.data) > limit:
            logger.warning("Batch buffer full for %s, dropping frame", self.session.id)
            return
        incoming = (frame.sample_rate, frame.channels, frame.sample_width)
        if self.format is not None and self.format != incoming:
            logger.warning(
                "Batch STT format changed for %s from %s to %s, dropping frame",
                self.session.id,
                self.format,
                incoming,
            )
            return
        self.format = incoming
        self.data.extend(frame.data)

    def clear(self) -> int:
        count = len(self.data)
        self.data.clear()
        self.format = None
        return count

    def take(self) -> AudioFrame | None:
        if self.format is None:
            return None
        rate, channels, width = self.format
        frame = AudioFrame(
            bytes(self.data), sample_rate=rate, channels=channels, sample_width=width
        )
        self.clear()
        return frame


def context_pcm(frame: AudioFrame, stream: str) -> bytes:
    """Convert a complete batch into the PCM16 mono format of TTS history."""
    from roomkit.voice.pipeline.resampler.linear import LinearResamplerProvider

    converter = LinearResamplerProvider()
    # Convert whole sample frames in blocks so a long dictation stays bounded.
    step = 8192 * frame.channels * frame.sample_width
    return b"".join(
        converter.resample(
            replace(frame, data=frame.data[i : i + step]), frame.sample_rate, 1, 2, stream
        ).data
        for i in range(0, len(frame.data), step)
    )
