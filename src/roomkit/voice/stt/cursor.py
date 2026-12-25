"""Cumulative speech recognition into append-only text (RFC §12.4.1)."""

from __future__ import annotations


class TranscriptCursor:
    """Extract confirmed text once for one session, speaker and recognition segment.

    Start a fresh cursor for each segment. The cursor does not decide when
    speech ends, guess stability from repeated hypotheses or insert spaces.
    """

    __slots__ = ("_committed", "_sealed")

    def __init__(self) -> None:
        self._committed = ""
        self._sealed = False

    def advance(
        self, text: str, *, stable_prefix: str | None = None, is_final: bool = False
    ) -> str:
        """Return only the new suffix, or the empty string when nothing advanced.

        Supply the recognizer's full hypothesis and any explicitly confirmed
        prefix, in the original spelling. A final commits all remaining text.
        A revision of confirmed text, invalid prefix or update after a final
        raises ValueError without changing state or exposing caller text.
        """
        if self._sealed:
            raise ValueError("transcript segment is already final")
        confirmed = self._committed if stable_prefix is None else stable_prefix
        if not confirmed.startswith(self._committed) or not text.startswith(confirmed):
            raise ValueError("inconsistent transcript prefix")
        if is_final:
            confirmed = text
        delta = confirmed[len(self._committed) :]
        self._committed = confirmed
        self._sealed = is_final
        return delta
