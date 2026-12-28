"""Video recorder ABC and related data types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from roomkit.video.base import VideoSession
    from roomkit.video.video_frame import VideoFrame
    from roomkit.voice.pipeline.recorder.base import RecordingEncryption


@dataclass
class VideoRecordingConfig:
    """Configuration for video recording.

    Attributes:
        storage: Directory the recorder writes to, created if it does not
            exist. Empty selects ``./recordings`` (the working directory's).
            A URL (``s3://bucket``) or a path with a ``..`` component is
            refused when the recording starts (RFC §12.8.10, §12.3.7).
        format: Output container format (``mp4``, ``avi``, ``mkv``), the
            file's extension: one that is no plain extension is refused when
            the recording starts (RFC §12.11).
        codec: Video codec. For PyAV: ``auto`` (NVENC if available,
            else libx264), ``libx264``, ``h264_nvenc``, ``libx265``.
            For OpenCV: ``mp4v``, ``XVID``.
        fps: Output frame rate.
        metadata: Provider-specific extra configuration.
        encryption: Encryption applied to each finished recording file
            (RFC §17.6), the same
            :class:`~roomkit.voice.pipeline.recorder.base.RecordingEncryption`
            the audio and room recorders take. The result then names the
            encrypted artifact; a file the cipher cannot encrypt is deleted.
        storage_encrypted_at_rest: Whether the configured storage encrypts
            every byte at rest: an explicit deployment assertion, not
            encryption performed by RoomKit. Without ``encryption``, the
            file is stored as written and the result says ``"encryption":
            "storage"``; ``encryption``, when also set, still applies. With
            neither, the file is stored as written, unencrypted.
    """

    storage: str = ""
    format: str = "mp4"
    codec: str = "auto"
    fps: float = 15.0
    metadata: dict[str, object] = field(default_factory=dict)
    encryption: RecordingEncryption | None = None
    storage_encrypted_at_rest: bool = False


@dataclass
class VideoRecordingHandle:
    """Handle to an active video recording."""

    id: str
    session_id: str
    state: str = "recording"
    started_at: datetime | None = None
    path: str = ""


@dataclass
class VideoRecordingResult:
    """Result returned when a video recording is stopped."""

    id: str
    url: str = ""
    duration_seconds: float = 0.0
    frame_count: int = 0
    format: str = "mp4"
    size_bytes: int = 0
    metadata: dict[str, object] = field(default_factory=dict)


class VideoRecorder(ABC):
    """Abstract base class for video recording providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name."""
        ...

    @abstractmethod
    def start(self, session: VideoSession, config: VideoRecordingConfig) -> VideoRecordingHandle:
        """Start recording a video session."""
        ...

    @abstractmethod
    def stop(self, handle: VideoRecordingHandle) -> VideoRecordingResult:
        """Stop an active recording and finalize the file."""
        ...

    @abstractmethod
    def tap_frame(self, handle: VideoRecordingHandle, frame: VideoFrame) -> None:
        """Feed a video frame to the recorder."""
        ...

    def reset(self) -> None:  # noqa: B027
        """Reset internal state."""

    def close(self) -> None:  # noqa: B027
        """Release resources."""
