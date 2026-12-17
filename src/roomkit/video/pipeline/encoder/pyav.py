"""PyAV H.264 encoder for outbound video."""

from __future__ import annotations

import logging
from fractions import Fraction
from typing import Any

from roomkit.video._annexb import split_annex_b
from roomkit.video.pipeline._pixels import raw_image
from roomkit.video.pipeline.encoder.base import VideoEncoderProvider
from roomkit.video.video_frame import ENCODED_CODECS, VideoFrame

logger = logging.getLogger("roomkit.video.pipeline.encoder")


def _import_deps() -> tuple[Any, Any]:
    try:
        import av
        import numpy as np

        return av, np
    except ImportError as exc:
        raise ImportError(
            "av and numpy are required for PyAVVideoEncoder. "
            "Install with: pip install roomkit[video]"
        ) from exc


class PyAVVideoEncoder(VideoEncoderProvider):
    """Encode raw RoomKit frames to H.264 NAL units using PyAV/libx264.

    Outputs individual NAL units (split from Annex B stream) suitable
    for RTP packetization.  Uses Constrained Baseline profile for
    WebRTC compatibility.

    Args:
        width: Frame width (must match input frames).
        height: Frame height.
        fps: Target frame rate (sets encoder time_base).
        codec: Encoder name (default ``libx264``).
    """

    def __init__(
        self,
        width: int = 512,
        height: int = 512,
        fps: int = 30,
        codec: str = "libx264",
        bitrate: int = 2_500_000,
        preset: str = "veryfast",
    ) -> None:
        self._av, _ = _import_deps()
        self._width = width
        self._height = height
        self._fps = fps
        self._codec_name = codec
        self._bitrate = bitrate
        self._preset = preset
        self._ctx: Any = None
        self._pts = 0

    def _ensure_ctx(self, width: int, height: int) -> None:
        """Create encoder context on first frame (or if dimensions change)."""
        if self._ctx is not None and self._width == width and self._height == height:
            return
        if self._ctx is not None:
            self._ctx = None  # release old

        self._width = width
        self._height = height
        ctx = self._av.CodecContext.create(self._codec_name, "w")
        ctx.width = width
        ctx.height = height
        ctx.pix_fmt = "yuv420p"
        ctx.time_base = Fraction(1, self._fps)
        ctx.bit_rate = self._bitrate
        ctx.gop_size = self._fps * 2
        ctx.options = {
            "tune": "zerolatency",
            "preset": self._preset,
            "profile": "baseline",
            "level": "3.1",
            # Force IDR on first frame and at GOP boundaries
            "forced-idr": "1",
        }
        ctx.open()
        self._ctx = ctx
        self._pts = 0
        logger.info("H.264 encoder opened: %dx%d @ %dfps", width, height, self._fps)

    @property
    def name(self) -> str:
        return "pyav-h264"

    def encode(self, frame: VideoFrame) -> list[bytes]:
        """Encode a raw VideoFrame, return H.264 NAL units."""
        # Skip already-encoded frames
        if frame.codec in ENCODED_CODECS:
            return [frame.data]

        av_frame = raw_image(frame)
        self._ensure_ctx(frame.width, frame.height)
        av_frame.pts = self._pts
        self._pts += 1

        nals: list[bytes] = []
        for pkt in self._ctx.encode(av_frame):
            nals.extend(split_annex_b(bytes(pkt)))
        return nals

    def flush(self) -> list[bytes]:
        if self._ctx is None:
            return []
        nals: list[bytes] = []
        ctx = self._ctx
        self.reset()
        for pkt in ctx.encode(None):
            nals.extend(split_annex_b(bytes(pkt)))
        return nals

    def reset(self) -> None:
        """Discard references so the next frame starts a new stream."""
        self._ctx = None
        self._pts = 0

    def close(self) -> None:
        self.reset()
