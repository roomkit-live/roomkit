"""Playback sources keeping a stream-local or global echo canceller active."""

from __future__ import annotations

import logging
import threading
from collections import deque
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from roomkit.voice.pipeline.aec.base import AECProvider

logger = logging.getLogger("roomkit.voice.pipeline")


class EchoActivity:
    def __init__(self) -> None:
        self._sources: dict[str, set[str]] = {}
        self._lock = threading.Lock()
        self._edges: deque[bool] = deque()
        self._delivering = False

    def streams(self) -> set[str]:
        with self._lock:
            return set(self._sources)

    def clear(self) -> None:
        with self._lock:
            self._sources.clear()
            self._edges.clear()

    def update(self, aec: AECProvider, stream: str, source: str | None, active: bool) -> None:
        local = aec.supports_stream_activity
        with self._lock:
            before_global = bool(self._sources)
            previous = self._sources.get(stream, set())
            sources = previous.copy()
            if source is None:
                sources.clear()
            elif active:
                sources.add(source)
            else:
                sources.discard(source)
            if sources:
                self._sources[stream] = sources
            else:
                self._sources.pop(stream, None)
            after_global = bool(self._sources)
            if not local:
                if before_global != after_global:
                    self._edges.append(after_global)
                if self._delivering or not self._edges:
                    return
                self._delivering = True

        if not local:
            self._deliver_global(aec)
        elif bool(previous) != bool(sources):
            try:
                aec.set_stream_active(stream, bool(sources))
            except Exception:
                if source is not None:
                    with self._lock:
                        if self._sources.get(stream, set()) == sources:
                            if previous:
                                self._sources[stream] = previous
                            else:
                                self._sources.pop(stream, None)
                logger.exception("AEC activation error for stream %s", stream)

    def _deliver_global(self, aec: AECProvider) -> None:
        """Deliver edges in order without holding the registry during provider code."""
        while True:
            with self._lock:
                if not self._edges:
                    self._delivering = False
                    return
                active = self._edges.popleft()
            try:
                aec.set_active(active)
            except Exception:
                with self._lock:
                    if not self._edges:
                        self._edges.appendleft(active)
                        self._delivering = False
                        logger.exception("Global AEC activation error")
                        return
                logger.exception("Global AEC activation error")
