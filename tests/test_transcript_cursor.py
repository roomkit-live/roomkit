"""Committed text from cumulative recognition (RFC §12.4.1)."""

from __future__ import annotations

import pytest

from roomkit.voice import TranscriptCursor


def test_rejected_final_keeps_cursor_open_and_does_not_disclose_text() -> None:
    cursor = TranscriptCursor()
    assert cursor.advance("secret?", stable_prefix="secret") == "secret"
    with pytest.raises(ValueError) as error:
        cursor.advance("secret!", stable_prefix="secret?", is_final=True)
    assert "secret" not in str(error.value)
    assert "secret" not in repr(cursor)
    assert cursor.advance("secret!", is_final=True) == "!"


def test_empty_final_seals_only_this_segment() -> None:
    cursor = TranscriptCursor()
    assert cursor.advance("maybe") == ""
    assert cursor.advance("", is_final=True) == ""
    with pytest.raises(ValueError):
        cursor.advance("")
    assert TranscriptCursor().advance("maybe", is_final=True) == "maybe"
