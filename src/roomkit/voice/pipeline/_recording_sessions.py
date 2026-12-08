"""Own each open recorder handle until exactly one session teardown claims it."""

from __future__ import annotations

import logging
from concurrent.futures import Future
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from roomkit.voice.base import VoiceSession
    from roomkit.voice.pipeline.recorder.base import (
        AudioRecorder,
        RecordingHandle,
        RecordingResult,
    )


@dataclass(eq=False)
class SessionRecording:
    session: VoiceSession
    handle: RecordingHandle
    provider: AudioRecorder
    announced: Future[None] = field(default_factory=Future)
    settling: bool = False


class RecordingSessions:
    def __init__(self) -> None:
        self._providers: dict[int, AudioRecorder] = {}
        self._in_use = 0
        self.closed = False
        self._close_requested = False
        self.admitted: dict[str, RecordingHandle] = {}
        self._opening: dict[str, object] = {}
        self._open: dict[str, SessionRecording] = {}
        self._lock = Lock()

    def reserve(self, key: str) -> object | None:
        token = object()
        with self._lock:
            if self.closed:
                return None
            self._opening[key] = token
        return token

    def begin_open(self, key: str, token: object, provider: AudioRecorder) -> bool:
        with self._lock:
            if self._opening.get(key) is not token:
                return False
            self._providers[id(provider)] = provider
            self._in_use += 1
            return True

    def release(self) -> None:
        # Each start owns the provider until it fails or its handle finishes stopping.
        with self._lock:
            self._in_use -= 1
            close = self._close_requested and self._in_use == 0
        if close:
            try:
                self._close_idle_providers()
            except Exception:
                logging.getLogger(__name__).exception("Deferred audio recorder close failed")

    def stop(self, recording: SessionRecording) -> RecordingResult:
        try:
            return recording.provider.stop(recording.handle)
        finally:
            self.release()

    def close(self) -> None:
        with self._lock:
            self._close_requested = True
        self._close_idle_providers()

    def _close_idle_providers(self) -> None:
        with self._lock:
            if self._in_use:
                return
            providers, self._providers = self._providers, {}
        failures = []
        for provider in providers.values():
            try:
                provider.close()
            except Exception as exc:
                failures.append(exc)
        if failures:
            raise ExceptionGroup("closing audio recorders failed", failures)

    def attach(self, key: str, token: object, recording: SessionRecording | None) -> bool:
        with self._lock:
            if self._opening.get(key) is not token:
                return False
            del self._opening[key]
            if recording is not None:
                self._open[key] = recording
            return True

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

    def admitted_recording(self, key: str) -> SessionRecording | None:
        with self._lock:
            return self._open.get(key) if key in self.admitted else None

    def still_admitted(self, recording: SessionRecording) -> bool:
        return self.admitted_recording(recording.session.id) is recording

    def take(self, key: str) -> SessionRecording | None:
        with self._lock:
            self._opening.pop(key, None)
            self.admitted.pop(key, None)
            return self._open.pop(key, None)

    def take_all(self) -> list[SessionRecording]:
        with self._lock:
            return self._drain()

    def begin_close(self, configured: AudioRecorder | None) -> list[SessionRecording] | None:
        with self._lock:
            if self.closed:
                return None
            self.closed = True
            if configured is not None:
                self._providers[id(configured)] = configured
            return self._drain()

    def _drain(self) -> list[SessionRecording]:
        recordings = list(self._open.values())
        self._opening.clear()
        self._open.clear()
        self.admitted.clear()
        return recordings
