"""What an ACP agent's ``TOOL_CALL_END`` event keeps of its output's text.

The agent read its tool's output itself and no model reads the event's copy,
so an output of megabytes would be stored whole for its readers alone: the
surfaces that show the call, and the hooks that read the room. The event keeps
a readable share of the text and states what it left out (RFC §21.5); its
binary payloads are :mod:`roomkit.channels._tool_event_result`'s, which bounds
them afterwards.
"""

from __future__ import annotations

from typing import Any

from roomkit.channels._tool_event_result import (
    _DATA_URI,
    _DATA_URI_HEADER_MAX,
    _MAX_DEPTH,
    _binary_block,
)
from roomkit.channels._tool_eviction import _omission_marker, _preview

# Text characters an event keeps of a call's texts, its display copy, its raw
# output and its error together, in that order; every text is counted.
TOOL_EVENT_TEXT_MAX_CHARS = 10_000

# A string this short is a value of the payload's form (a block's type, an id,
# a path, a status): never cut, so the display copy stays readable to the
# surfaces that render it. A longer string past the share is still shown
# within this many characters.
_FORM_MAX_CHARS = 256

# Lines kept on each side of a diff's change when the lines both of its texts
# share are left out.
_DIFF_CONTEXT_LINES = 3


class _TextBudget:
    """The text characters an event has left to keep."""

    def __init__(self) -> None:
        self.left = TOOL_EVENT_TEXT_MAX_CHARS

    def share(self) -> int:
        """What a text past the budget is shown within."""
        return max(self.left, _FORM_MAX_CHARS)

    def take(self, *texts: str | None) -> None:
        self.left = max(0, self.left - sum(len(text or "") for text in texts))

    def kept(self, text: str) -> str:
        """*text* whole while it fits or is a value of the form, else cut
        within :meth:`share`; counted either way."""
        if len(text) > _FORM_MAX_CHARS and len(text) > self.left:
            text = _cut(text, self.share())
        self.take(text)
        return text


def _cut(text: str, budget: int) -> str:
    """*text* within *budget* characters: its first and last lines, or the
    start of a single line, stating the lines and characters left out (the
    preview of an evicted result). *text* itself when the preview would leave
    nothing out, only its line breaks being past the budget."""
    shown = _preview(text, budget, head_lines=None, tail_lines=None)
    return text if shown == "\n".join(text.splitlines()) else shown


def _is_diff(node: dict[str, Any]) -> bool:
    """Whether *node* is an ACP diff block: a file's text before and after."""
    return (
        node.get("type") == "diff"
        and isinstance(node.get("newText"), str)
        and isinstance(node.get("oldText"), str | None)
    )


def _around_the_change(old: str, new: str) -> tuple[str, str]:
    """*old* and *new* without the lines both share at their start and at
    their end, past :data:`_DIFF_CONTEXT_LINES` of context around the change;
    each run left out is the same marker in both, so a reader that diffs them
    reads it as unchanged."""
    old_lines, new_lines = old.splitlines(), new.splitlines()
    shortest = min(len(old_lines), len(new_lines))
    start = 0
    while start < shortest and old_lines[start] == new_lines[start]:
        start += 1
    end = 0
    while end < shortest - start and old_lines[-1 - end] == new_lines[-1 - end]:
        end += 1
    before = max(0, start - _DIFF_CONTEXT_LINES)
    after = max(0, end - _DIFF_CONTEXT_LINES)
    if not before and not after:
        return old, new

    def trimmed(lines: list[str]) -> str:
        kept = lines[before : len(lines) - after]
        head = [_omission_marker(before)] if before else []
        tail = [_omission_marker(after)] if after else []
        return "\n".join(head + kept + tail)

    return trimmed(old_lines), trimmed(new_lines)


def _diff_texts(old: str | None, new: str, budget: _TextBudget) -> tuple[str | None, str]:
    """A diff's two texts within what is left, as one: whole while both fit,
    else the lines both share around the change left out, then, still past
    what is left, each text cut within an equal part of it; a new file's text
    (no old text) has it alone. A diff past the budget is still shown within
    a form value's floor for each of its texts."""
    if len(old or "") + len(new) <= budget.left:
        budget.take(old, new)
        return old, new
    if old is not None:
        old, new = _around_the_change(old, new)
    share = max(budget.left, 2 * _FORM_MAX_CHARS)
    if len(old or "") + len(new) > share:
        part = share if old is None else share // 2
        old = None if old is None else _cut(old, part)
        new = _cut(new, part)
    budget.take(old, new)
    return old, new


def _kept_diff(node: dict[str, Any], budget: _TextBudget, depth: int) -> dict[str, Any]:
    """A diff block as the event keeps it: its texts first (:func:`_diff_texts`),
    then its other members walked as any value."""
    old, new = _diff_texts(node.get("oldText"), node["newText"], budget)
    texts = {"oldText": old, "newText": new}
    return {
        key: texts[key] if key in texts else _walk_text(value, budget, depth + 1)
        for key, value in node.items()
    }


def _walk_text(node: Any, budget: _TextBudget, depth: int = 0) -> Any:
    if depth > _MAX_DEPTH:
        return node
    if isinstance(node, str):
        if _DATA_URI.match(node, 0, _DATA_URI_HEADER_MAX) is not None:
            return node
        return budget.kept(node)
    if isinstance(node, list):
        return [_walk_text(item, budget, depth + 1) for item in node]
    if not isinstance(node, dict) or _binary_block(node) is not None:
        return node
    if _is_diff(node):
        return _kept_diff(node, budget, depth)
    return {key: _walk_text(value, budget, depth + 1) for key, value in node.items()}


def tool_event_text(result: Any, structured_content: Any, error: Any) -> tuple[Any, Any, Any]:
    """*result*, *structured_content* and *error* with the text an ACP agent's
    ``TOOL_CALL_END`` event keeps of them (RFC §21.5).

    One budget of :data:`TOOL_EVENT_TEXT_MAX_CHARS` for the three, the
    structured copy first, as :func:`~roomkit.channels._tool_event_result.
    tool_event_payload` walks it, then the result, then the error. A string
    is kept while it fits; a longer one past it is cut (:func:`_cut`), and a
    diff block is cut as one (:func:`_kept_diff`). Binary payloads are not
    counted. A short string is the payload's form and is kept whole, and a
    string past the budget is still shown within :data:`_FORM_MAX_CHARS`, so
    a payload of many values passes the budget by those.

    *error* is a value: the error's text, or the output a failed call's error
    is written from, which the caller writes again from what is kept.
    """
    budget = _TextBudget()
    structured = _walk_text(structured_content, budget)
    result = _walk_text(result, budget)
    return result, structured, _walk_text(error, budget)
