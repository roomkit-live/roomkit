"""What a failed generation keeps of the vendor's answer (RFC §6.7): the wait
its headers ask for, and what its body states of the error."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from email.utils import parsedate_to_datetime
from typing import Any


def asked_wait(headers: Any, *, now: float | None = None) -> float | None:
    """The seconds an answer's *headers* ask to wait before another request
    (RFC §6.7): ``retry-after-ms``, else ``retry-after``, a number of seconds
    or an HTTP date read against *now* (the system's clock by default).
    ``None`` for no such header, and for a wait that is not a finite number
    of zero or more."""
    if not isinstance(headers, Mapping):
        return None
    wait = _number(headers.get("retry-after-ms"))
    if wait is not None:
        wait /= 1000
    else:
        after = headers.get("retry-after")
        wait = _number(after)
        if wait is None:
            wait = _seconds_until(after, time.time() if now is None else now)
    return wait if wait is not None and math.isfinite(wait) and wait >= 0 else None


def _number(text: Any) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _seconds_until(date: Any, now: float) -> float | None:
    """The seconds from *now* to an HTTP *date*, ``None`` for no such date."""
    try:
        return parsedate_to_datetime(date).timestamp() - now
    except (TypeError, ValueError):
        return None


# The most characters of JSON a failure keeps of the vendor's error object:
# it rides the turn's records and the frames of its backend.
VENDOR_ERROR_LIMIT = 16_384


# The members that describe an error in a body with no error object, and the
# most characters of a text among them. Any other member may be the request,
# the prompt, the answer or who asked.
_DESCRIBING = frozenset({"error", "message", "detail", "code", "type", "param"})
_DESCRIBING_LIMIT = 500


def vendor_error_of(body: Any) -> dict[str, Any] | None:
    """What an answer's *body* states of its error (RFC §6.7): the object under
    its ``error`` member, as the vendor wrote it, else the numbers and short
    texts that describe an error, and no other member. ``None`` for a body
    that states neither, and for an error past :data:`VENDOR_ERROR_LIMIT`
    characters of JSON, which is never cut."""
    if not isinstance(body, dict):
        return None
    nested = body.get("error")
    error = nested if isinstance(nested, dict) else _described(body)
    try:
        written = json.dumps(error, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return None
    if len(written) > VENDOR_ERROR_LIMIT:
        return None
    copied: dict[str, Any] | None = json.loads(written)
    return copied


def _described(body: dict[Any, Any]) -> dict[str, Any] | None:
    described = {
        name: value for name, value in body.items() if name in _DESCRIBING and _is_short(value)
    }
    return described or None


def _is_short(value: Any) -> bool:
    if isinstance(value, str):
        return len(value) <= _DESCRIBING_LIMIT
    return isinstance(value, int | float) and not isinstance(value, bool)
