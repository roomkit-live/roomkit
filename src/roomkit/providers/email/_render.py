"""How an email provider writes a room event: one email, its plain-text
body, its HTML body and the files it carries, every part of a composite in
its place, in order (RMK-2415).

A media given by an http(s) link is written in the bodies, never fetched:
its URL in the plain text, a picture shown by it in the HTML
(``<img src>``), another file linked (``<a href>``). A ``data:`` URI is
decoded and its bytes attached; a picture among them is shown in the HTML
where it sits, by its ``cid:``, when the provider can place a file inline.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field

from roomkit._media import is_link
from roomkit.models.event import (
    CompositeContent,
    EventContent,
    MediaContent,
    RichContent,
    SystemContent,
    TemplateContent,
    TextContent,
)
from roomkit.providers.utils import parse_data_uri

# The contents an email writes as their text: any other kind (a tool call,
# a location or a recording the room did not transcode) is left out.
_TEXTUAL = (TextContent, SystemContent, TemplateContent)


@dataclass(frozen=True)
class EmailFile:
    """A file an email carries: a ``data:`` URI's bytes, attached under
    *filename* and *mime_type*. *content_id* names a picture the HTML body
    shows by ``cid:``; ``None`` is a file attached only."""

    filename: str
    mime_type: str
    data: bytes
    content_id: str | None = None


@dataclass
class EmailBody:
    """What an email carries: an empty body is one not sent."""

    text: str = ""
    html: str = ""
    files: list[EmailFile] = field(default_factory=list)


def render_email(content: EventContent, *, inline_pictures: bool = True) -> EmailBody:
    """Write *content* as one email, its parts in order.

    A text, a system message or a template is a line of the plain text and
    a paragraph of the HTML; a rich text is its body in the HTML, as it is
    sent alone, and its ``plain_text``, when it gives one, its line of the
    plain text, the HTML's alternative (none is derived from its HTML); a
    media is written as the module says, after its caption. A
    composite's parts are written in order, its own composites' included,
    one line or one HTML block each. The HTML body is written only when a
    part needs it (a rich text, a link, a picture shown inline): text alone
    is sent as plain text, as it always was.

    Args:
        content: The content of the event the room delivers.
        inline_pictures: Whether a ``data:`` picture is shown in the HTML
            by its ``cid:``; ``False`` attaches it as any other file.

    Raises:
        ValueError: A media no email can carry: a reference (RFC §6.4),
            which only the application resolves, or a ``data:`` URI that
            does not decode.
    """
    writer = _Writer(inline_pictures)
    for part in _parts_of(content):
        writer.write(part)
    return writer.body()


def _parts_of(content: EventContent) -> list[EventContent]:
    """*content* itself, or a composite's parts, its own composites'
    included, in order."""
    if isinstance(content, CompositeContent):
        return [inner for part in content.parts for inner in _parts_of(part)]
    return [content]


class _Writer:
    """The bodies and the files of one email, written part by part."""

    def __init__(self, inline_pictures: bool) -> None:
        self._inline_pictures = inline_pictures
        self._text: list[str] = []
        self._html: list[str] = []
        self._files: list[EmailFile] = []
        self._html_needed = False

    def write(self, part: EventContent) -> None:
        if isinstance(part, MediaContent):
            self._media(part)
        elif isinstance(part, RichContent):
            self._rich(part)
        elif isinstance(part, _TEXTUAL) and part.body:
            self._text.append(part.body)
            self._html.append(f"<p>{_escaped(part.body)}</p>")

    def body(self) -> EmailBody:
        return EmailBody(
            text="\n".join(self._text),
            html="\n".join(self._html) if self._html_needed else "",
            files=self._files,
        )

    def _rich(self, rich: RichContent) -> None:
        if rich.plain_text:
            self._text.append(rich.plain_text)
        if rich.body:
            self._html.append(rich.body)
            self._html_needed = True

    def _media(self, media: MediaContent) -> None:
        if is_link(media.url):
            self._linked(media)
        else:
            # parse_data_uri refuses a reference as well as a corrupt URI.
            mime_type, data = parse_data_uri(media.url, fallback_mime=media.mime_type)
            self._attached(media, mime_type, data)

    def _linked(self, media: MediaContent) -> None:
        url = html.escape(media.url)
        if _is_picture(media.mime_type):
            shown = f'<img src="{url}" alt="{html.escape(media.filename or "")}">'
        else:
            shown = f'<a href="{url}">{html.escape(media.filename or media.url)}</a>'
        self._text.append(f"{media.caption}\n{media.url}" if media.caption else media.url)
        self._html.append(_paragraph(media.caption, shown))
        self._html_needed = True

    def _attached(self, media: MediaContent, mime_type: str, data: bytes) -> None:
        name = media.filename or f"attachment.{mime_type.partition('/')[2] or 'bin'}"
        said = media.caption or name
        self._text.append(said)
        if not (self._inline_pictures and _is_picture(mime_type)):
            self._files.append(EmailFile(name, mime_type, data))
            self._html.append(f"<p>{_escaped(said)}</p>")
            return
        content_id = f"image-{sum(1 for f in self._files if f.content_id) + 1}"
        self._files.append(EmailFile(name, mime_type, data, content_id))
        shown = f'<img src="cid:{content_id}" alt="{html.escape(media.filename or "")}">'
        self._html.append(_paragraph(media.caption, shown))
        self._html_needed = True


def _is_picture(mime_type: str) -> bool:
    return mime_type.split("/", 1)[0].strip().lower() == "image"


def _paragraph(caption: str | None, shown: str) -> str:
    """The HTML paragraph of a media *shown*, after its caption."""
    return f"<p>{_escaped(caption)}<br>{shown}</p>" if caption else f"<p>{shown}</p>"


def _escaped(text: str) -> str:
    """*text* as HTML: its markup characters escaped, its line breaks kept."""
    return html.escape(text).replace("\n", "<br>")
