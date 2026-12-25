"""Turn decisions and playback marks for interruptible voice cascades (RFC §12.4.1)."""

from __future__ import annotations

from bisect import bisect_right
from typing import Literal

__all__ = ["DuplexPlayback", "DuplexTurn"]


class DuplexTurn:
    """One user utterance overlapping one response. Never reuse across utterances."""

    __slots__ = ("_candidate", "_closed")

    def __init__(self) -> None:
        self._candidate = ""
        self._closed = False

    def observe(
        self, decision: Literal["keep", "wait", "yield", "stop"], candidate: str, is_final: bool
    ) -> bool:
        """Return true exactly when the channel should be told to interrupt.

        A stop is immediate. A provisional yield needs the same request opening
        twice in a row. A final either cuts once or ends the observation silently.
        """
        if self._closed:
            return False
        cut = decision == "stop" or (
            decision == "yield"
            and (is_final or (bool(candidate) and self._candidate == candidate))
        )
        self._candidate = candidate if decision == "yield" and not cut else ""
        self._closed = cut or is_final
        return cut


class DuplexPlayback:
    """One synthesized response with monotone, source-preserving end marks."""

    __slots__ = ("_marks", "_text")

    def __init__(self, text: str) -> None:
        self._text = text
        self._marks: list[tuple[int, int]] = []

    def mark(self, prefix: str, end_ms: int) -> bool:
        """Record a completed word or segment. Reject invalid marks without mutation."""
        if not prefix or end_ms <= 0 or not self._text.startswith(prefix):
            return False
        if self._marks:
            prior, length = self._marks[-1]
            if end_ms < prior or len(prefix) < length:
                return False
        self._marks.append((end_ms, len(prefix)))
        return True

    def heard(self, played_ms: int) -> str:
        """Return the source prefix completed through the reported playback time."""
        index = bisect_right(self._marks, (played_ms, len(self._text)))
        return self._text[: self._marks[index - 1][1]] if index else ""
