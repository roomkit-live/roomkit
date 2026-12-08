"""Serialize a stream's stage setup and release, including releases from DSP callbacks."""

from __future__ import annotations

import threading
from collections.abc import Callable
from types import TracebackType


class StageLock:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._handoff = threading.Lock()
        self._pending: Callable[[], None] | None = None
        self._depth = 0
        self._reset_owner: int | None = None
        self._cleanup_owner: int | None = None

    def resetting_here(self) -> bool:
        return self._reset_owner == threading.get_ident()

    def reset(self, stages: Callable[[], None]) -> None:
        if self.resetting_here():
            return
        self._reset_owner = threading.get_ident()
        try:
            stages()
        finally:
            self._reset_owner = None

    def __enter__(self) -> StageLock:
        self._lock.acquire()
        self._depth += 1
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._leave()

    def _leave(self) -> None:
        while True:
            with self._handoff:
                if self._depth > 1 or self._pending is None:
                    self._depth -= 1
                    self._lock.release()
                    return
                cleanup, self._pending = self._pending, None
            try:
                self._cleanup(cleanup)
            except BaseException:
                with self._handoff:
                    self._depth -= 1
                    self._lock.release()
                raise

    def _cleanup(self, callback: Callable[[], None]) -> None:
        self._cleanup_owner = threading.get_ident()
        try:
            callback()
        finally:
            self._cleanup_owner = None

    def release_or_defer(self, cleanup: Callable[[], None], *, after_use: bool = False) -> None:
        # A provider working on A can release B while another working on B
        # releases A. Let each current owner finish its own pending cleanup.
        with self._handoff:
            if self._cleanup_owner == threading.get_ident():
                return
            if (after_use and self._depth) or self.resetting_here():
                self._pending = cleanup
                return
            if not self._lock.acquire(blocking=False):
                self._pending = cleanup
                return
            self._depth += 1
        try:
            self._cleanup(cleanup)
        finally:
            self._leave()
