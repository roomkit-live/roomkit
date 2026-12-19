"""Session video recordings for classic and realtime calls."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from threading import RLock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from roomkit.video.base import VideoSession
    from roomkit.video.pipeline.config import VideoPipelineConfig
    from roomkit.video.recorder.base import VideoRecordingHandle
    from roomkit.video.video_frame import VideoFrame
    from roomkit.voice.base import VoiceSession

logger = logging.getLogger(__name__)


@dataclass
class _Recording:
    call: VoiceSession
    track: VideoSession
    handle: VideoRecordingHandle
    writing: bool = False
    ending: bool = False
    failed: bool = False


class CallVideoRecordings:
    """The call owns its recording even when the backend drops the track first."""

    def __init__(self, pipeline: VideoPipelineConfig | None) -> None:
        self._recorder = pipeline.recorder if pipeline else None
        self._config = pipeline.recording_config if pipeline else None
        self._active: dict[str, _Recording] = {}
        self._closed = False
        self._lock = RLock()

    def start(self, call: VoiceSession, track: VideoSession) -> None:
        if self._recorder is None or self._config is None:
            return
        with self._lock:
            if self._closed or call.id in self._active:
                raise RuntimeError("Cannot admit this video recording")
            handle = self._recorder.start(track, self._config)
            self._active[call.id] = _Recording(call, track, handle)

    def pause(self, call: VoiceSession) -> _Recording | None:
        """Take no more frames in the recording of *call*, and return it still
        open: another may start, then the caller ends this one or resumes it."""
        with self._lock:
            entry = self._active.get(call.id)
            return self._active.pop(call.id) if entry and entry.call is call else None

    def resume(self, recording: _Recording) -> None:
        with self._lock:
            self._active[recording.call.id] = recording

    def tap(self, session: VoiceSession | VideoSession, frame: VideoFrame) -> None:
        if self._recorder is None:
            return
        with self._lock:
            entry = self._active.get(session.id)
            if (
                not entry
                or entry.ending
                or (session is not entry.track and session is not entry.call)
            ):
                return
            entry.writing = True
            try:
                self._recorder.tap_frame(entry.handle, frame)
                entry.failed = False
            except Exception:
                if not entry.failed:
                    logger.exception("Failed to record video frame for %s", entry.handle.id)
                entry.failed = True
            finally:
                entry.writing = False
                if entry.ending:
                    self.end(entry)

    def stop(self, session: VoiceSession | VideoSession) -> Exception | None:
        with self._lock:
            entry = self._active.get(session.id)
            if not entry or (session is not entry.call and session is not entry.track):
                return None
            del self._active[session.id]
            return self.end(entry)

    def end(self, recording: _Recording) -> Exception | None:
        """Stop a recording that takes no more frames."""
        with self._lock:
            # A recorder callback can synchronously disconnect the call.
            recording.ending = True
            if recording.writing:
                return None
            assert self._recorder is not None
            try:
                self._recorder.stop(recording.handle)
            except Exception as exc:
                logger.exception("Video recording %s failed to stop", recording.handle.id)
                return exc
            return None

    def close(self) -> Exception | None:
        with self._lock:
            if self._closed or self._recorder is None:
                return None
            self._closed = True
            errors = [self.stop(entry.call) for entry in list(self._active.values())]
            try:
                self._recorder.close()
            except Exception as exc:
                logger.exception("Video recorder failed to close")
                errors.append(exc)
            return next((error for error in errors if error is not None), None)
