"""A target's ``max_length`` and ``caption_max_length`` (RFC §6.6, Max
length enforcement): after transcoding, these texts of a content are cut to
``max_length``: a text's and a system notice's body, a rich text's body and
plain text, a native edit's new content by the same rules, and each such
part of a composite. A media's caption is cut to the smaller of the two
limits, ``caption_max_length`` set for a platform that takes less of a
caption than of a text. A template is never cut: it is checked against the
model approved for it, which a cut would break. Nothing else is cut (a
location's label and address are not).
"""

from __future__ import annotations

from roomkit.models.event import (
    CompositeContent,
    EditContent,
    EventContent,
    MediaContent,
    RichContent,
    SystemContent,
    TextContent,
)

CUT_MARKER = "..."
"""What ends a cut text (RFC §6.6): three ASCII dots, since U+2026 is outside
the GSM 7-bit alphabet and would turn an SMS into UCS-2."""


def cut_content(
    content: EventContent, max_length: int | None, caption_max_length: int | None = None
) -> EventContent:
    """*content* with its body, rich body and plain text cut to *max_length*,
    its caption to the smaller of *caption_max_length* and *max_length*, a
    native edit's new content and a composite's parts alike (RFC §6.6); a
    limit of ``None`` is none. The same object when nothing is cut."""
    if isinstance(content, TextContent | SystemContent):
        return _cut_body(content, max_length)
    if isinstance(content, RichContent):
        return _cut_rich(content, max_length)
    if isinstance(content, MediaContent):
        return _cut_caption(content, _smaller(max_length, caption_max_length))
    if isinstance(content, EditContent):
        new = cut_content(content.new_content, max_length, caption_max_length)
        if new is content.new_content:
            return content
        return content.model_copy(update={"new_content": new})
    if isinstance(content, CompositeContent):
        parts = [cut_content(part, max_length, caption_max_length) for part in content.parts]
        if all(new is old for new, old in zip(parts, content.parts, strict=True)):
            return content
        return content.model_copy(update={"parts": parts})
    return content


def _smaller(a: int | None, b: int | None) -> int | None:
    """The smaller of two limits, ``None`` being no limit."""
    if a is None or b is None:
        return b if a is None else a
    return min(a, b)


def _cut(text: str, max_length: int | None) -> str:
    """*text* cut to *max_length* Unicode code points, never inside one: it
    ends with :data:`CUT_MARKER` within the limit, except below four code
    points, where the cut has no marker. The same string when it fits or
    when there is no limit."""
    if max_length is None or len(text) <= max_length:
        return text
    if max_length > len(CUT_MARKER):
        return text[: max_length - len(CUT_MARKER)] + CUT_MARKER
    return text[:max_length]


def _cut_body[T: TextContent | SystemContent](content: T, max_length: int | None) -> T:
    """*content*, a text or a system notice, its body cut; every other field
    kept."""
    body = _cut(content.body, max_length)
    return content if body is content.body else content.model_copy(update={"body": body})


def _cut_rich(rich: RichContent, max_length: int | None) -> RichContent:
    """*rich*, its body and its plain text each cut as a text is: a
    transport sends one or the other (Telegram and Discord the plain text
    first). Its buttons, cards and quick replies are kept.

    The body is cut with no regard for its markup, whatever its format: a
    cut markdown body is still a CommonMark document (an open fence closes
    at its end, the marker inside it), and an HTML one may end inside a tag.
    """
    body = _cut(rich.body, max_length)
    plain_text = None if rich.plain_text is None else _cut(rich.plain_text, max_length)
    if body is rich.body and plain_text is rich.plain_text:
        return rich
    return rich.model_copy(update={"body": body, "plain_text": plain_text})


def _cut_caption(media: MediaContent, max_length: int | None) -> MediaContent:
    """*media*, its caption cut as a text is to *max_length*, the smaller
    of the target's two limits; the file itself is untouched."""
    if media.caption is None:
        return media
    caption = _cut(media.caption, max_length)
    return media if caption is media.caption else media.model_copy(update={"caption": caption})
