"""PyAV video recorder — H.264/H.265 encoding to MP4.

Produces properly compressed MP4 files using FFmpeg via PyAV.
Supports software encoding (libx264) and hardware encoding
(h264_nvenc on NVIDIA GPUs).

Requires the ``av`` package::

    pip install roomkit[video]
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from roomkit.video.pipeline._pixels import raw_image
from roomkit.video.recorder.base import (
    VideoRecorder,
    VideoRecordingConfig,
    VideoRecordingHandle,
    VideoRecordingResult,
    build_recording_path,
    store_finished_recording,
)

if TYPE_CHECKING:
    from roomkit.video.base import VideoSession
    from roomkit.video.video_frame import VideoFrame

logger = logging.getLogger("roomkit.video.recorder.pyav")


def _import_av() -> Any:
    """Import PyAV, raising a clear error if missing."""
    try:
        import av

        return av
    except ImportError as exc:
        raise ImportError(
            "av (PyAV) is required for PyAVVideoRecorder. Install with: pip install roomkit[video]"
        ) from exc


def _pick_codec(config: VideoRecordingConfig, av_mod: Any) -> str:
    """Pick the best available codec."""
    codec = config.codec
    if codec == "auto":
        try:
            av_mod.codec.Codec("h264_nvenc", "w")
            return "h264_nvenc"
        except Exception:
            return "libx264"
    return codec


def _create_stream(av: Any, path: str, codec: str, fps: float) -> tuple[Any, Any]:
    container = av.open(path, mode="w")
    try:
        stream = container.add_stream(codec, rate=int(fps))
        stream.pix_fmt = "yuv420p"
        stream.width = stream.height = 0
        return container, stream
    except Exception:
        container.close()
        raise


def _open_encoder(stream: Any, width: int, height: int) -> None:
    # 4:2:0 video has even sizes; the encoder scales each frame to the stream's.
    stream.width, stream.height = max(2, width & ~1), max(2, height & ~1)
    stream.codec_context.open()


class _ActiveRecording:
    __slots__ = (
        "container",
        "stream",
        "frame_count",
        "start_time",
        "path",
        "av",
        "config",
        "auto_nvenc",
    )

    def __init__(
        self,
        codec: str,
        path: str,
        av_mod: Any,
        config: VideoRecordingConfig,
    ) -> None:
        self.container, self.stream = _create_stream(av_mod, path, codec, config.fps)
        self.auto_nvenc = config.codec == "auto" and codec == "h264_nvenc"
        self.path = path
        self.av = av_mod
        self.config = config
        self.frame_count = 0
        self.start_time = time.monotonic()

    def open_encoder(self, frame: VideoFrame) -> None:
        # Codec discovery does not prove that a device can encode this resolution.
        try:
            _open_encoder(self.stream, frame.width, frame.height)
        except self.av.error.FFmpegError:
            if not self.auto_nvenc:
                raise
            logger.warning("NVENC could not start, using libx264 for this recording")
            self.container.close()
            self.auto_nvenc = False
            self.container, self.stream = _create_stream(
                self.av, self.path, "libx264", self.config.fps
            )
            _open_encoder(self.stream, frame.width, frame.height)


def _flush_and_close(active: _ActiveRecording) -> None:
    """Flush encoder (if frames were written) and close container safely."""
    try:
        if active.frame_count > 0:
            for packet in active.stream.encode():
                active.container.mux(packet)
    finally:
        active.container.close()


def _finish(active: _ActiveRecording) -> tuple[str, int, dict[str, object]]:
    """Close the file, then store it as configured, even when closing raised.

    A flush or close that fails must not keep the file from its encryption:
    it would stay on the storage in the clear (RFC §17.6).
    """
    try:
        _flush_and_close(active)
    finally:
        stored = store_finished_recording(active.config, active.path)
    return stored


class PyAVVideoRecorder(VideoRecorder):
    """Video recorder using PyAV (FFmpeg) for H.264/H.265 encoding.

    Produces compressed MP4 files — 10-50x smaller than raw OpenCV output.
    Supports NVIDIA hardware encoding (h264_nvenc) when available.
    """

    def __init__(self) -> None:
        self._av = _import_av()
        self._active: dict[str, _ActiveRecording] = {}

    @property
    def name(self) -> str:
        return "PyAVVideoRecorder"

    def start(self, session: VideoSession, config: VideoRecordingConfig) -> VideoRecordingHandle:
        rec_id = uuid4().hex[:12]
        fmt_override = "mp4" if config.format == "mp4v" else None
        base = Path(build_recording_path(session, config, format_override=fmt_override))
        path = str(base.with_stem(f"{base.stem}_{rec_id}"))
        codec = _pick_codec(config, self._av)
        handle = VideoRecordingHandle(
            id=rec_id,
            session_id=session.id,
            path=path,
        )
        self._active[rec_id] = _ActiveRecording(
            codec=codec, path=path, av_mod=self._av, config=config
        )
        logger.info("Recording started: %s → %s (codec=%s)", rec_id, path, codec)
        return handle

    def stop(self, handle: VideoRecordingHandle) -> VideoRecordingResult:
        handle.state = "stopped"
        active = self._active.pop(handle.id, None)
        if active is None:
            return VideoRecordingResult(id=handle.id)

        elapsed = time.monotonic() - active.start_time
        url, size, metadata = _finish(active)

        logger.info(
            "Recording stopped: %s (%d frames, %.1fs, %d bytes)",
            handle.id,
            active.frame_count,
            elapsed,
            size,
        )
        return VideoRecordingResult(
            id=handle.id,
            url=url,
            frame_count=active.frame_count,
            duration_seconds=round(elapsed, 2),
            format=os.path.splitext(active.path)[1].lstrip("."),
            size_bytes=size,
            metadata=metadata,
        )

    def tap_frame(self, handle: VideoRecordingHandle, frame: VideoFrame) -> None:
        active = self._active.get(handle.id)
        if active is None or not frame.is_raw:
            return

        av_frame = raw_image(frame)
        if not active.stream.codec_context.is_open:
            active.open_encoder(frame)
        av_frame.pts = active.frame_count
        for packet in active.stream.encode(av_frame):
            active.container.mux(packet)
        active.frame_count += 1

    def close(self) -> None:
        # A recording still open is stored as configured too, or closing the
        # recorder would leave it in the clear; one failing stops no other.
        for rec_id, active in list(self._active.items()):
            try:
                _finish(active)
            except Exception:
                logger.exception("Recording %s failed to close", rec_id)
            else:
                logger.info("Recording closed: %s", rec_id)
        self._active.clear()
