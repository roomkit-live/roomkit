"""What an ACP agent's tool-end event keeps of its output's text (RFC §21.5)."""

from __future__ import annotations

from typing import Any

from roomkit.channels._tool_event_text import TOOL_EVENT_TEXT_MAX_CHARS, tool_event_text
from roomkit.channels._tool_eviction import _preview


def _lines(prefix: str, count: int, *, ending: str = "\n") -> str:
    return ending.join(f"{prefix} {n:05d}" for n in range(count))


def _kept(structured: Any = None, result: Any = None, error: Any = None) -> tuple[Any, Any, Any]:
    result, structured, error = tool_event_text(result, structured, error)
    return structured, result, error


class TestText:
    def test_a_text_past_the_budget_keeps_its_first_and_last_lines(self) -> None:
        text = _lines("line", 5000)
        (shown,), _, _ = _kept([text])
        assert len(shown) <= TOOL_EVENT_TEXT_MAX_CHARS
        assert shown.startswith("line 00000\n") and shown.endswith("line 04999")
        assert "lines omitted" in shown

    def test_one_line_past_the_budget_keeps_its_start(self) -> None:
        (shown,), _, _ = _kept(["z" * 20_000])
        assert shown.startswith("z" * 9_000) and shown.endswith("chars truncated ...]")

    def test_the_structured_copy_comes_first_then_the_result_then_the_error(self) -> None:
        text = _lines("line", 5000)
        (copy,), result, error = _kept([text], text, text)
        assert len(copy) > 9_000
        assert 0 < len(result) <= 256 and 0 < len(error) <= 256

    def test_a_short_value_is_kept_whole_past_the_budget(self) -> None:
        _, result, _ = _kept(["x" * 10_000], {"type": "y" * 256, "path": "/a"})
        assert result == {"type": "y" * 256, "path": "/a"}

    def test_binary_payloads_are_not_counted(self) -> None:
        uri = "data:image/png;base64," + "A" * 600_000
        image = {"type": "image", "data": "B" * 600_000, "mimeType": "image/png"}
        text = "x" * 9_000
        (kept_uri, kept_image, kept_text), _, _ = _kept([uri, image, text])
        assert (kept_uri, kept_image, kept_text) == (uri, image, text)

    def test_a_text_past_the_budget_by_its_line_breaks_alone_is_kept_whole(self) -> None:
        text = _lines("abc", 950, ending="\r\n")
        assert len(text) > TOOL_EVENT_TEXT_MAX_CHARS
        (shown,), _, _ = _kept([text])
        assert shown == text

    def test_an_image_block_with_an_empty_payload_is_not_walked(self) -> None:
        node = {"type": "image", "source": {"data": ""}, "caption": "c" * 20_000}
        (kept,), _, _ = _kept([node])
        assert kept == node

    def test_json_deeper_than_the_walk_is_kept_as_it_is(self) -> None:
        deep: Any = "x" * 20_000
        for _ in range(40):
            deep = [deep]
        (kept,), _, _ = _kept([deep])
        assert kept == deep


def _file(lines: int, changed: int | None = None) -> str:
    return "\n".join(f"def f{n}(): return {-1 if n == changed else n}" for n in range(lines))


class TestDiff:
    def test_a_diff_that_fits_is_kept_whole(self) -> None:
        diff = {"type": "diff", "path": "/a.py", "oldText": _file(20), "newText": _file(20, 3)}
        (kept,), _, _ = _kept([diff])
        assert kept == diff

    def test_a_diff_past_the_budget_keeps_its_change_with_context(self) -> None:
        diff = {
            "type": "diff",
            "path": "/a.py",
            "oldText": _file(600),
            "newText": _file(600, changed=300),
        }
        (kept,), _, _ = _kept([diff])
        assert list(kept) == list(diff)
        old, new = kept["oldText"].split("\n"), kept["newText"].split("\n")
        assert old[0] == new[0] == "[... 297 lines omitted ...]"
        assert old[-1] == new[-1] == "[... 296 lines omitted ...]"
        assert old[1:-1] == [f"def f{n}(): return {n}" for n in range(297, 304)]
        assert new[1:-1] == [
            f"def f{n}(): return {-1 if n == 300 else n}" for n in range(297, 304)
        ]

    def test_a_diffs_other_members_are_walked_after_its_texts(self) -> None:
        diff = {
            "type": "diff",
            "path": "/a.py",
            "oldText": _file(20),
            "newText": _file(20, 3),
            "_meta": {"note": "n" * 50_000},
        }
        (kept, after), _, _ = _kept([diff, "x" * 9_000])
        assert (kept["oldText"], kept["newText"]) == (diff["oldText"], diff["newText"])
        assert len(kept["_meta"]["note"]) < 10_000
        assert len(after) <= 256

    def test_a_new_file_keeps_the_share_and_no_old_text(self) -> None:
        diff = {"type": "diff", "path": "/new.py", "newText": _file(2000)}
        (kept,), _, _ = _kept([diff])
        assert "oldText" not in kept
        assert 9_000 < len(kept["newText"]) <= TOOL_EVENT_TEXT_MAX_CHARS

    def test_a_rewrite_still_past_the_budget_cuts_both_texts_equally(self) -> None:
        old = _lines("old", 2000)
        new = _lines("new", 2000)
        diff = {"type": "diff", "path": "/a.txt", "oldText": old, "newText": new}
        (kept,), _, _ = _kept([diff])
        assert 4_500 < len(kept["oldText"]) <= 5_000
        assert 4_500 < len(kept["newText"]) <= 5_000
        assert kept["oldText"].endswith("old 01999") and kept["newText"].endswith("new 01999")

    def test_a_diff_past_the_budget_is_still_shown_within_the_floor(self) -> None:
        diff = {"type": "diff", "path": "/a.py", "oldText": _file(600), "newText": _file(600, 300)}
        (_, kept), _, _ = _kept(["x" * 10_000, diff])
        assert "def f300(): return -1" in kept["newText"]


def test_a_preview_without_a_line_cap_takes_what_the_budget_holds() -> None:
    text = _lines("line", 1000)
    capped = _preview(text, 2_000)
    uncapped = _preview(text, 2_000, head_lines=None, tail_lines=None)
    assert capped.count("\n") < 15
    assert uncapped.count("line ") > 150
    assert uncapped.startswith("line 00000\n") and uncapped.endswith("line 00999")
    assert len(uncapped) <= 2_000
