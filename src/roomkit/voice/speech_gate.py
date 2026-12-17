"""Coordinate an agent and asynchronous speech recognition in one session."""

import asyncio

__all__ = ["SpeechGate"]


class SpeechGate:
    """Pause dispatch on voice activity and invalidate work on a real correction.

    Use the token returned by begin() when committing a transcript and when
    releasing the pause after steering. Empty transcripts only resume.
    """

    def __init__(self) -> None:
        self._token = 0
        self._revision = 0
        self._stopped = False
        self._ready = asyncio.Event()
        self._ready.set()
        self._committed = 0

    @property
    def revision(self) -> int:
        """Version of the instructions a generation started with."""
        return self._revision

    def begin(self) -> int:
        """Pause and supersede any pending transcription token."""
        self._token += 1
        if not self._stopped:
            self._ready.clear()
        return self._token

    def commit(self, token: int, transcript: str) -> bool:
        """Accept a nonempty current transcript once, before handing it to the kit."""
        if (
            self._stopped
            or self._ready.is_set()
            or token != self._token
            or token == self._committed
            or not transcript.strip()
        ):
            return False
        self._committed = token
        self._revision += 1
        return True

    def resume(self, token: int) -> None:
        """Release only the current pause after steering or an empty transcript."""
        if token == self._token:
            self._ready.set()

    def stop(self) -> None:
        """Wake waiters and permanently refuse dispatch for this session."""
        self._stopped = True
        self._ready.set()

    async def wait(self, revision: int | None) -> bool:
        """Whether dispatch may continue with the supplied instructions."""
        while not self._ready.is_set():
            await self._ready.wait()
        return not self._stopped and (revision is None or revision == self._revision)
