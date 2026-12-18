"""Suppress correlated local playback, separately from the outbound AEC."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING

from roomkit.voice.pipeline.denoiser.base import DenoiserProvider

if TYPE_CHECKING:
    from collections.abc import Callable

    from roomkit.voice.audio_frame import AudioFrame
    from roomkit.voice.pipeline.denoiser._subband import SubbandFilter

logger = logging.getLogger(__name__)


class PlaybackDenoiserProvider(DenoiserProvider):
    """Filter 20 ms mono PCM16LE blocks at 16 kHz with 60 ms signal delay.

    The host owns the tap. Its nonblocking callback returns the paired stereo
    frame for this capture timestamp and stream, or None on loss. The host
    excludes its own assistant output when using a separate AEC for that audio.
    """

    def __init__(
        self, reference: Callable[[AudioFrame, str], AudioFrame | None], *, gain_db: float = 12.0
    ) -> None:
        try:
            from roomkit.voice.pipeline.denoiser._subband import SubbandFilter
        except ImportError as exc:
            raise ImportError(
                "Playback suppression requires NumPy: pip install roomkit[local-audio]"
            ) from exc
        self._filter_type = SubbandFilter
        if not 0 <= gain_db <= 24:
            raise ValueError("gain_db must be between 0 and 24")
        self._reference = reference
        self._gain_db = gain_db
        self._filters: dict[str, SubbandFilter] = {}
        self._warned: set[tuple[int, ...]] = set()
        self._reported_error = False
        self._closed = False

    @property
    def name(self) -> str:
        return "playback"

    def process(self, frame: AudioFrame, stream: str) -> AudioFrame:
        if self._closed:
            return frame
        fmt = (frame.sample_rate, frame.channels, frame.sample_width, len(frame.data))
        if fmt != (16000, 1, 2, 640):
            if fmt not in self._warned:
                self._warned.add(fmt)
                logger.warning("Unsupported playback denoiser input format %s", fmt)
            self.reset(stream)
            return frame
        if stream not in self._filters:
            self._filters[stream] = self._filter_type(self._gain_db)
        state = self._filters[stream]
        try:
            ref = self._reference(frame, stream)
        except Exception:
            if not self._reported_error:
                logger.warning("Playback reference unavailable, passing delayed microphone audio")
                self._reported_error = True
            ref = None
        data = None
        if ref is not None and (
            ref.sample_rate,
            ref.channels,
            ref.sample_width,
            len(ref.data),
        ) == (16000, 2, 2, 1280):
            data = ref.data
        output = state.process(data, frame.data)
        return replace(frame, data=output, metadata=frame.metadata.copy())

    def reset(self, stream: str) -> None:
        self._filters.pop(stream, None)

    def close(self) -> None:
        self._closed = True
        self._filters.clear()
