"""Own each open recorder handle until exactly one session teardown claims it."""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from roomkit.voice.base import VoiceSession
    from roomkit.voice.pipeline.recorder.base import RecordingHandle


@dataclass(eq=False)
class SessionRecording:
    session: VoiceSession
    handle: RecordingHandle
    announced: Future[None] = field(default_factory=Future)
    settling: bool = False


class RecordingSessions:
    def __init__(self) -> None:
        self.admitted: dict[str, RecordingHandle] = {}
        self._opening: dict[str, object] = {}
        self._open: dict[str, SessionRecording] = {}
        self._lock = Lock()

    def reserve(self, key: str) -> object:
        token = object()
        with self._lock:
            self._opening[key] = token
        return token

    def attach(
        self, session: VoiceSession, token: object, handle: RecordingHandle | None
    ) -> SessionRecording | None:
        with self._lock:
            if self._opening.get(session.id) is not token:
                return None
            del self._opening[session.id]
            if handle is None:
                return None
            recording = SessionRecording(session, handle)
            self._open[session.id] = recording
            return recording

    def finish_start(self, recording: SessionRecording, *, heard: bool) -> bool | None:
        """Claim completion once. True asks the caller to discard a refused recording."""
        key = recording.session.id
        with self._lock:
            if recording.settling:
                return None
            recording.settling = True
            if self._open.get(key) is not recording:
                return False
            if heard:
                self.admitted[key] = recording.handle
                return False
            del self._open[key]
            return True

    def take(self, key: str) -> SessionRecording | None:
        with self._lock:
            self._opening.pop(key, None)
            self.admitted.pop(key, None)
            return self._open.pop(key, None)

    def take_all(self) -> list[SessionRecording]:
        with self._lock:
            recordings = list(self._open.values())
            self._opening.clear()
            self._open.clear()
            self.admitted.clear()
            return recordings
