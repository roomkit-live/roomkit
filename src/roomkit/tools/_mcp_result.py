"""How an MCP ``CallToolResult`` is checked, then rendered: as a string, or for the model."""

from __future__ import annotations

import json
import logging
import string
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from roomkit.providers.ai.base import AIImagePart, AITextPart
from roomkit.providers.utils import parse_data_uri
from roomkit.tools._mcp_check_budget import TooCostlyError, check_budget
from roomkit.tools._mcp_check_text import shown
from roomkit.tools._mcp_ecma_regex import InvalidPatternError
from roomkit.tools._mcp_output_schema import _SHOWN, SchemaReading, read_schema, unread_pattern
from roomkit.tools.compose import ToolResult
from roomkit.tools.result import cut_result

logger = logging.getLogger("roomkit.tools.mcp")

# The raster formats every vision vendor accepts. Anything else (an SVG, a
# TIFF) would fail the whole request at the vendor, so it reaches the model as
# a note instead of an image.
_MODEL_IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})

# The characters a note keeps of the media type a server named, and how many.
_MEDIA_TYPE_CHARS = frozenset(string.ascii_letters + string.digits + "/.+-_")
_MEDIA_TYPE_LIMIT = 64

# The bounds of a result the model sees an image of (RFC §21.2): its texts,
# the notes of the images held back among them, within this many characters
# in all; at most this many of its images, within this many bytes of data URL
# in all. Four is an agent's default ``max_author_images``.
_RESULT_TEXT_LIMIT = 100_000
_MODEL_IMAGES_MAX = 4
_MODEL_IMAGE_BYTES_MAX = 5 * 1024 * 1024

_ENGINE_FAILURES = (KeyError, AttributeError, TypeError, ValueError, ArithmeticError)
"""What ``jsonschema`` or ``referencing`` raise applying a schema they cannot
apply to a result, past what its reading foresaw, with ``jsonschema``'s own
``UnknownType``."""
_ENGINE = frozenset({"jsonschema", "referencing", "urllib", "fractions"})
"""What raises them: ``urllib`` joins the identifiers ``referencing`` reads,
``fractions`` divides by a ``multipleOf``."""


def _text_of(content: Any) -> str:
    """One content of a result as text: its words, a text resource's text, or
    a one-line note for what is not text (an image, audio, a blob resource, a
    link to a resource, a kind a later protocol adds), never its printing or
    its base64 (RFC §21.2)."""
    if hasattr(content, "text"):
        return content.text
    kind = getattr(content, "type", None)
    mime = getattr(content, "mime_type", None)
    if kind == "image":
        return _note("image", mime, "image/png").text
    if kind == "audio":
        return _note("audio", mime, "audio").text
    if kind == "resource":
        resource = getattr(content, "resource", None)
        if hasattr(resource, "text"):
            return resource.text
        return _note("resource", getattr(resource, "mime_type", None), "binary").text
    if kind == "resource_link":
        return _note("resource_link", mime).text
    return _note("other", None).text


def _join(texts: list[str]) -> str:
    """One text as itself, several as a JSON array: the string contract."""
    if len(texts) == 1:
        return texts[0]
    return json.dumps(texts)


def _decodes(url: str) -> bool:
    try:
        parse_data_uri(url)
    except ValueError:
        return False
    return True


def _model_part(content: Any) -> AITextPart | AIImagePart:
    """One content of a result as the model reads it.

    An image the vendors accept becomes an image part. Anything else reads
    as in :func:`text_body`: other binary content (an image in another format
    or with a corrupt payload, audio, a blob resource) becomes a one-line
    note, since its base64 would hand the model kilobytes of noise and a bad
    image would fail the request.
    """
    if not hasattr(content, "text") and getattr(content, "type", None) == "image":
        mime = getattr(content, "mime_type", None) or "image/png"
        url = f"data:{mime};base64,{getattr(content, 'data', '')}"
        if mime in _MODEL_IMAGE_TYPES and _decodes(url):
            return AIImagePart(url=url, mime_type=mime)
    return AITextPart(text=_text_of(content))


def _note(kind: str, mime: str | None, unnamed: str = "unknown") -> AITextPart:
    """The note standing for a content the model is not shown, naming its
    kind and its media type, *unnamed* for none. The type is kept to the
    characters a media type has, at most 64, so that the note carries no
    text of the server's, as roomkit-rs keeps it."""
    named = "".join(c for c in mime or "" if c in _MEDIA_TYPE_CHARS)[:_MEDIA_TYPE_LIMIT]
    return AITextPart(text=f"[{kind} content ({named or unnamed}) not shown to the model]")


def _bounded_parts(
    parts: list[AITextPart | AIImagePart], name: str
) -> list[AITextPart | AIImagePart]:
    """*parts* within the bounds of a result the model sees an image of, as
    roomkit-rs bounds them.

    An image past the count or the bytes reads as its note, which counts as
    a text. Each text is kept whole while it fits; the one past the bound is
    cut, with a note saying how long it was when the note fits, and the
    texts after it are left out. The images that fit stay in place. A cut
    or a part left out is logged once, naming the tool.
    """
    left = _RESULT_TEXT_LIMIT
    images = image_bytes = 0
    cut = False
    kept: list[AITextPart | AIImagePart] = []
    for part in parts:
        if isinstance(part, AIImagePart):
            size = len(part.url)
            if images < _MODEL_IMAGES_MAX and image_bytes + size <= _MODEL_IMAGE_BYTES_MAX:
                images += 1
                image_bytes += size
                kept.append(part)
                continue
            part = _note("image", part.mime_type, "image/png")
        if len(part.text) <= left:
            left -= len(part.text)
            kept.append(part)
            continue
        cut = True
        if left > 0:
            kept.append(AITextPart(text=cut_result(part.text, left)))
            left = 0
    if cut:
        logger.warning("MCP tool %s's result is cut to %d characters", name, _RESULT_TEXT_LIMIT)
    return kept


def error_text(result: Any) -> str:
    """The words of a result the server flagged ``isError``."""
    return " ".join(_text_of(c) for c in result.content)


def text_body(result: Any) -> str:
    """A successful result as :meth:`MCPToolProvider.call_tool` returns it."""
    return _join([_text_of(c) for c in result.content])


def handler_result(result: Any, name: str) -> ToolResult:
    """A successful result of the tool *name* as the tool handler returns it.

    Content parts when an image survives, so the model sees it, within the
    bounds of :func:`_bounded_parts`; otherwise one string, the shape
    :func:`text_body` gives, with binary content noted rather than spelled
    out in base64.
    """
    parts = [_model_part(c) for c in result.content]
    if any(isinstance(p, AIImagePart) for p in parts):
        return _bounded_parts(parts, name)
    return _join([p.text for p in parts if isinstance(p, AITextPart)])


def check_structured_content(
    name: str, schema: dict[str, Any], result: Any, reading: SchemaReading | None = None
) -> None:
    """Raise when a tool's result breaks the output schema it was listed with.

    The MCP SDK's own check (``ClientSession.call_tool``), kept here so that a
    call never lists the server's tools to find a schema (RFC §21.2): the same
    ``RuntimeError`` messages, the schema read by the rule roomkit-rs keeps
    too (:mod:`~roomkit.tools._mcp_output_schema`), a ``$ref`` resolved within
    the schema and the dialects' meta-schemas only, never fetched, and a
    check stopped at once past its budget
    (:mod:`~roomkit.tools._mcp_check_budget`). *reading* is the schema as the
    provider read it once; without one it is read here.
    """
    if result.structured_content is None:
        raise RuntimeError(
            f"Tool {name} has an output schema but did not return structured content"
        )
    if reading is None:
        reading = read_schema(name, schema)
    invalid = f"Invalid schema for tool {name}"
    if reading.invalid is not None:
        raise RuntimeError(f"{invalid}: {reading.invalid}")
    error = first_error(result.structured_content, reading, invalid, "result")
    if error is None:
        return
    with _engine_failures_as(invalid):
        text = shown(error, result.structured_content)
    raise RuntimeError(f"Invalid structured content returned by tool {name}: {text}")


def first_error(
    value: Any, reading: SchemaReading, invalid: str, checked: str, *, private: bool = False
) -> Any:
    """The ``jsonschema`` error that tells best how *value* breaks the schema
    of *reading*, or ``None`` when it follows it. A *private* value is in no
    log, nor in the traceback of what is raised.

    Raises:
        RuntimeError: The schema cannot be applied to *value*, within the
            check's budget among others: *invalid*, then why. *checked* names
            what *value* is there.
    """
    from jsonschema.exceptions import best_match
    from referencing.exceptions import Unresolvable

    with check_budget(value, reading.gathers) as budget:
        try:
            with _engine_failures_as(invalid, private=private):
                return best_match(reading.validator.iter_errors(value))
        except TooCostlyError as e:
            raise RuntimeError(
                f"{invalid}: checking this {checked} is too costly"
                f" (more than {budget} validation steps)"
            ) from e
        except Unresolvable as e:
            # A whole document the host does not hold, which this value reaches.
            raise RuntimeError(
                f"{invalid}: a reference names a document not held ({_not_held(e)!r})"
            ) from e
        except InvalidPatternError as e:
            # Where the reading met none: a part no meta-schema checks.
            raise RuntimeError(f"{invalid}: {unread_pattern(e)}") from e
        except RecursionError as e:
            raise RuntimeError(f"{invalid}: {type(e).__name__}") from e


def _not_held(error: Exception) -> str:
    """The URI of the document not held an ``Unresolvable`` names: the one
    its reference resolves to, which ``referencing`` gave the registry's
    retrieval, last in the chain of causes."""
    uri = ""
    cause: BaseException | None = error
    while cause is not None:
        reference = getattr(cause, "ref", None)
        if isinstance(reference, str):
            uri = reference
        cause = cause.__cause__ or cause.__context__
    return uri[:_SHOWN]


@contextmanager
def _engine_failures_as(invalid: str, *, private: bool = False) -> Generator[None]:
    """Fail the call, in the words of *invalid*, where ``jsonschema`` or
    ``referencing`` raise applying a schema to a value, past what its reading
    foresaw, logged with its trace, which may show the value: without it for
    a *private* one. Raised in roomkit's own code, the same exception is
    roomkit's bug: raised as it is."""
    from jsonschema.exceptions import UnknownType

    try:
        yield
    except (UnknownType, *_ENGINE_FAILURES) as error:
        if _raised_in(error) not in _ENGINE:
            raise
        logger.warning("%s: it cannot be applied", invalid, exc_info=None if private else error)
        raise RuntimeError(f"{invalid}: {type(error).__name__}") from (None if private else error)


def _raised_in(error: BaseException) -> str:
    """The package of the Python code that raised *error*."""
    trace = error.__traceback__
    if trace is None:
        return ""
    while trace.tb_next is not None:
        trace = trace.tb_next
    return trace.tb_frame.f_globals.get("__name__", "").partition(".")[0]
