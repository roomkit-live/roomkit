"""Use a detection-only copy without replacing the samples sent to recognition."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from roomkit.voice.pipeline.vad.base import VADEventType, VADProvider

if TYPE_CHECKING:
    from roomkit.voice.audio_frame import AudioFrame
    from roomkit.voice.pipeline.denoiser.base import DenoiserProvider
    from roomkit.voice.pipeline.vad.base import VADConfig, VADEvent

_HISTORY_MS = 30_000


class DenoisedVADProvider(VADProvider):
    """Wrap a VAD whose onset and end buffers include the triggering frame.

    Only decisions use the denoised copy. Set delay_ms to the denoiser's fixed
    delay, e.g. 50 for DPDFNet on 20 ms blocks. Payloads longer than the
    30-second history are omitted. This adapter owns both providers.
    """

    def __init__(self, vad: VADProvider, denoiser: DenoiserProvider, *, delay_ms: int = 0) -> None:
        if not isinstance(delay_ms, int) or not 0 <= delay_ms <= _HISTORY_MS:
            raise ValueError("delay_ms must be between 0 and 30000")
        self._vad = vad
        self._denoiser = denoiser
        self._delay_ms = delay_ms
        self._closed = False
        self._streams: dict[str, tuple[tuple[int, int, int], bytearray]] = {}

    @property
    def name(self) -> str:
        return "denoised_vad"

    def configure(self, config: VADConfig) -> None:
        self._vad.configure(config)

    def process(self, frame: AudioFrame, stream: str) -> VADEvent | None:
        if self._closed:
            return None
        fmt = frame.sample_rate, frame.channels, frame.sample_width
        if stream in self._streams and self._streams[stream][0] != fmt:
            self.reset(stream)
        stride = frame.channels * frame.sample_width
        delay = (frame.sample_rate * self._delay_ms // 1000) * stride
        limit = (frame.sample_rate * _HISTORY_MS // 1000) * stride
        history = self._streams.setdefault(stream, (fmt, bytearray()))[1]
        if not history:
            history.extend(bytes(delay))
        history.extend(frame.data)
        if len(history) > limit + delay:
            del history[: len(history) - limit - delay]
        copy = self._denoiser.process(replace(frame, metadata=frame.metadata.copy()), stream)
        if (copy.sample_rate, copy.channels, copy.sample_width) != fmt or len(copy.data) != len(
            frame.data
        ):
            self.reset(stream)
            raise ValueError("Detection denoiser changed the audio format or length")
        event = self._vad.process(copy, stream)
        if event is None or not event.audio_bytes:
            return event
        count = len(event.audio_bytes)
        start = len(history) - delay - count
        end = len(history) if event.type == VADEventType.SPEECH_START else len(history) - delay
        audio = bytes(history[start:end]) if start >= 0 and count % stride == 0 else None
        return replace(event, audio_bytes=audio)

    def reset(self, stream: str) -> None:
        self._streams.pop(stream, None)
        self._denoiser.reset(stream)
        self._vad.reset(stream)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._streams.clear()
        self._denoiser.close()
        self._vad.close()
