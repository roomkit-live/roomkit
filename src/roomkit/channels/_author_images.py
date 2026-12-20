"""What an image an author sent becomes in a model's input (RFC §6.4).

A ``MediaContent`` an event brings (alone, or a part of a ``CompositeContent``)
reaches a model that sees as an image after its caption, with the words of the
event. Its URL is a data URI, a link handed to the provider as it is, or a
reference the application's :data:`MediaResolver` turns into bytes as the turn
is built: the store and every broadcast carry the reference alone, and nothing
is kept from one turn to the next. An application that keeps a message's media
beside its content names them through its :data:`AttachedMedia` reader, and the
channel reads the event with them as parts (:func:`with_attached_media`).

Per turn the newest ``max_author_images`` images go, history and input counted
together, of a type and a size every vision provider takes. Anything else
takes the image's place as a text mention, never a failed turn: a media that
is no such image reads as its label (RFC §6.6), an image for a model that does
not see as an image that model cannot see, an image past the bound as an
earlier image not shown, a reference that does not resolve as an image
unavailable, an image a provider refused as refused. A request that carried
author images and failed on a provider error not retried marks them refused in
the room (:class:`RefusedImages`): one the provider refused would fail every
later turn while it stays in the window.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from roomkit._media import (
    canonical_data_uri,
    is_data_uri,
    is_reference,
    is_vision_image,
    media_label,
    vision_image_type,
)
from roomkit._text import quoted
from roomkit.core._changes import is_deleted
from roomkit.models.enums import EventType
from roomkit.models.event import (
    CompositeContent,
    EventContent,
    MediaContent,
    RoomEvent,
    TextContent,
)
from roomkit.providers.ai.base import AIImagePart, AITextPart
from roomkit.providers.utils import _percent_decoded, is_base64_data_uri, to_data_uri

logger = logging.getLogger("roomkit.channels.ai")

MediaResolver = Callable[[MediaContent, str], Awaitable[bytes | None]]
"""An application's resolver (RFC §6.4): ``(media, room_id)`` → the bytes of the
media a reference names, or None when it has none to give. Handed to the
framework (``RoomKit(media_resolver=...)``), it serves every AI channel
registered on it. Any participant can write a reference: answer only for a
media the room *room_id* may show, None for any other."""

AttachedMedia = Callable[[RoomEvent], Sequence[MediaContent]]
"""An application's reader of the media an event carries outside its content
(RFC §6.4): ``event`` → the media it names, the same ones in the same order
every time it is asked, since an image is known by its event and its place.
Handed to the framework (``RoomKit(attached_media=...)``), it serves every AI
channel registered on it: each reads the events of a turn with the media named
after their own content (:func:`with_attached_media`), the store and the
broadcasts keeping the events as stored."""

DEFAULT_MAX_AUTHOR_IMAGES = 4
"""The newest author images a turn sends, history and input together."""

# A lone surrogate, which no UTF-8 writes: sized as the three bytes UTF-8
# gives any other character of its range.
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")

MAX_AUTHOR_IMAGE_BYTES = 5 * 1024 * 1024
"""The size of an image every vision provider takes: Anthropic's documented
per-image limit, read on the image's bytes (Claude Haiku 5.5 took 5.4 MiB, its
base64 7.2 MiB, on 2026-10-14)."""

ImageKey = tuple[str, int]
"""An author image: the id of the event that brought it, and its part's index."""

_EARLIER = "Earlier image not shown"
_NOT_SEEN = "Image not shown, this model does not see images"
_UNAVAILABLE = "Image unavailable"
_REFUSED = "Image refused by the model's provider"
_NAME_CHARS = 120
_MAX_ROOMS = 100  # FIFO cap across rooms a shared channel serves


def with_attached_media(event: RoomEvent, reader: AttachedMedia | None) -> RoomEvent:
    """*event* as an AI channel reads it (RFC §6.4): its content, then the media
    the application's *reader* names for it, as the parts of one composite.
    The event itself when the reader names none or fails, an instruction,
    the application's own direction, as it is, and a deleted event with its
    content withheld, its media with it (§10.3)."""
    if reader is None or event.type == EventType.INSTRUCTION or is_deleted(event):
        return event
    try:
        attached = [media for media in reader(event) if isinstance(media, MediaContent)]
    except Exception:
        logger.warning("The attached-media reader failed on event %s", event.id, exc_info=True)
        return event
    if not attached:
        return event
    return event.model_copy(update={"content": _followed_by(event.content, attached)})


def _followed_by(content: EventContent, attached: list[MediaContent]) -> EventContent:
    """*content*'s parts then *attached*; a text without words gives them its place."""
    if isinstance(content, CompositeContent):
        own: list[EventContent] = list(content.parts)
    elif isinstance(content, TextContent) and not content.body.strip():
        own = []
    else:
        own = [content]
    parts = [*own, *attached]
    return parts[0] if len(parts) == 1 else CompositeContent(parts=parts)


def media_of(content: EventContent) -> list[tuple[int, MediaContent]]:
    """The media *content* carries, each with its part's index (0 for a lone media)."""
    if isinstance(content, MediaContent):
        return [(0, content)]
    if isinstance(content, CompositeContent):
        return [
            (i, part) for i, part in enumerate(content.parts) if isinstance(part, MediaContent)
        ]
    return []


@dataclass(frozen=True)
class AuthorImages:
    """What each author image of one turn becomes: the image part it is sent as,
    or the mention that takes its place. A media it does not name reads as its
    label (RFC §6.6)."""

    decided: Mapping[ImageKey, AIImagePart | str] = field(default_factory=dict)

    @property
    def sent(self) -> frozenset[ImageKey]:
        """The images the turn sends as images."""
        return frozenset(
            key for key, part in self.decided.items() if isinstance(part, AIImagePart)
        )

    def parts(
        self, event_id: str, index: int, media: MediaContent
    ) -> list[AITextPart | AIImagePart]:
        """The parts *media* reads as: its caption then its image, else its mention."""
        decided = self.decided.get((event_id, index))
        if isinstance(decided, AIImagePart):
            caption = [AITextPart(text=media.caption)] if media.caption else []
            return [*caption, decided]
        return [AITextPart(text=decided if decided is not None else media_label(media))]


def unseen_images(events: Sequence[RoomEvent]) -> AuthorImages:
    """What each image *events* carry becomes for a model that does not see: a
    mention that it cannot see it, so it says so rather than answer as if it
    had (RFC §6.4). Nothing is resolved, and the bound does not apply."""
    return AuthorImages(
        {
            (event.id, index): _mention(_NOT_SEEN, media)
            for event in events
            for index, media in media_of(event.content)
            if is_vision_image(media)
        }
    )


async def author_images(
    events: Sequence[RoomEvent],
    *,
    room_id: str,
    resolver: MediaResolver | None,
    limit: int | None,
    refused: frozenset[ImageKey],
) -> AuthorImages:
    """Decide what each image *events* carry becomes, the newest first, and
    resolve the references among those sent."""
    decided, references = _decide(events, limit=limit, refused=refused)
    resolved = await asyncio.gather(
        *(_resolved(media, room_id, resolver) for media in references.values())
    )
    decided.update(zip(references, resolved, strict=True))
    return AuthorImages(decided)


def _decide(
    events: Sequence[RoomEvent], *, limit: int | None, refused: frozenset[ImageKey]
) -> tuple[dict[ImageKey, AIImagePart | str], dict[ImageKey, MediaContent]]:
    """The image or mention each image of *events* gets, and the references
    still to resolve among the images kept: the newest *limit* of them."""
    decided: dict[ImageKey, AIImagePart | str] = {}
    references: dict[ImageKey, MediaContent] = {}
    kept = 0
    for event in reversed(events):
        for index, media in reversed(media_of(event.content)):
            key = (event.id, index)
            if key in decided or key in references or not is_vision_image(media):
                continue
            if key in refused:
                decided[key] = _mention(_REFUSED, media)
            elif limit is not None and kept >= limit:
                decided[key] = _mention(_EARLIER, media)
            elif is_reference(media.url):
                kept += 1
                references[key] = media
            else:
                kept += 1
                decided[key] = _inline(media)
    return decided, references


def _inline(media: MediaContent) -> AIImagePart | str:
    """A data URI or a link as the image part sent, its type folded as it was
    read; a data URI with no data or past the size, a mention."""
    kind = vision_image_type(media)
    if not is_data_uri(media.url):
        return AIImagePart(url=media.url, mime_type=kind)
    if not 0 < _data_uri_bytes(media.url) <= MAX_AUTHOR_IMAGE_BYTES:
        return _mention(_UNAVAILABLE, media)
    return AIImagePart(url=canonical_data_uri(media.url), mime_type=kind)


def _data_uri_bytes(url: str) -> int:
    """The decoded size of a ``data:`` URI: three quarters of its payload's
    length when base64, else the octets its payload percent-encodes (RFC
    2397), as :func:`parse_data_uri` decodes them, which costs less than
    counting them. A lone surrogate is sized as three bytes, never raised
    on."""
    payload = url.split(",", 1)[-1]
    if is_base64_data_uri(url):
        return len(payload) * 3 // 4
    try:
        return len(_percent_decoded(payload))
    except UnicodeEncodeError:
        return len(_percent_decoded(_LONE_SURROGATE.sub("\ufffd", payload)))


async def _resolved(
    media: MediaContent, room_id: str, resolver: MediaResolver | None
) -> AIImagePart | str:
    """The image a reference names, as the application's resolver gives it,
    or the mention that takes its place when it gives none to send."""
    if resolver is None:
        return _mention(_UNAVAILABLE, media)
    try:
        data = await resolver(media, room_id)
    except Exception:
        logger.warning("The media resolver failed on an image in room %s", room_id, exc_info=True)
        return _mention(_UNAVAILABLE, media)
    if not data or len(data) > MAX_AUTHOR_IMAGE_BYTES:
        return _mention(_UNAVAILABLE, media)
    kind = vision_image_type(media)
    return AIImagePart(url=to_data_uri(data, kind), mime_type=kind)


async def delegated_images(
    images: tuple[MediaContent, ...], parent: str, resolver: MediaResolver | None
) -> list[MediaContent | TextContent]:
    """Resolve only in the owning room. The worker applies its own vision
    and turn limits. A caption already went in the supervisor's task."""

    async def prepare(media: MediaContent) -> MediaContent | TextContent:
        if not is_reference(media.url):
            return media
        part = await _resolved(media, parent, resolver)
        if isinstance(part, str):
            return TextContent(body=part)
        return media.model_copy(update={"url": part.url})

    return list(await asyncio.gather(*(prepare(m) for m in images[-DEFAULT_MAX_AUTHOR_IMAGES:])))


def _mention(kind: str, media: MediaContent) -> str:
    """The text that takes an image's place, naming it as its author did."""
    name = media.caption or media.filename or media.mime_type
    return f"[{kind}: {quoted(name, _NAME_CHARS)}]"


class RefusedImages:
    """The author images a provider refused, per room: later turns send a
    mention in their place."""

    def __init__(self) -> None:
        self._by_room: OrderedDict[str, frozenset[ImageKey]] = OrderedDict()

    def of(self, room_id: str) -> frozenset[ImageKey]:
        """The images refused in *room_id*."""
        return self._by_room.get(room_id, frozenset())

    def forget(self, room_id: str) -> None:
        """Drop what *room_id*'s provider refused (RFC §10.6.3)."""
        self._by_room.pop(room_id, None)

    def add(self, room_id: str, keys: Iterable[ImageKey]) -> None:
        """Record *keys* as refused in *room_id*."""
        self._by_room[room_id] = self.of(room_id) | frozenset(keys)
        self._by_room.move_to_end(room_id)
        while len(self._by_room) > _MAX_ROOMS:
            self._by_room.popitem(last=False)
