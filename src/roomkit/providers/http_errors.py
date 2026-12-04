"""Shared HTTP error handling for delivery providers.

A provider's refusal declares whether a retry may succeed in its result's
``metadata["retryable"]``, which the delivery's error carries and its retry
policy believes (RFC §5.13, §13.2); one that declares nothing is retried.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from roomkit.models.delivery import ProviderResult
from roomkit.providers.utils import exception_text

# ---------------------------------------------------------------------------
# Provider-specific 400-level parsers
#
# Each returns ``(error_string, metadata_dict)`` extracted from the response
# body, or *None* to fall back to the generic ``"invalid_request"`` default.
# ---------------------------------------------------------------------------

ErrorDetail = tuple[str, dict[str, Any]]
"""``(error_code, metadata)`` extracted from a provider's 400 response."""

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 409, 429, *range(500, 600)})
"""The HTTP statuses a failed request may succeed on when sent again, on
every provider (RFC §6.7): the transient ones the vendors' own SDKs retry, a
timeout, a conflict, a rate limit and any server error, an overload's 529
included. Any other status refuses the request itself, and a retry meets the
same refusal."""


def refused_with_status[R: ProviderResult](
    status: int,
    error: str,
    metadata: dict[str, Any] | None = None,
    *,
    result_cls: type[R],
) -> R:
    """A vendor's refusal of a request it answered with HTTP *status*, as a
    *result_cls*: *error* and *metadata*, declared retryable when *status*
    is transient (:data:`RETRYABLE_STATUS_CODES`), final otherwise."""
    declared = {**(metadata or {}), "retryable": status in RETRYABLE_STATUS_CODES}
    return result_cls(success=False, error=error, metadata=declared)


def parse_twilio_error(body: dict[str, Any]) -> ErrorDetail:
    """Twilio: ``{"code": 21211, "message": "..."}``."""
    code = body.get("code", "invalid_request")
    return f"twilio_{code}", {"message": body.get("message", "")}


def parse_sinch_error(body: dict[str, Any]) -> ErrorDetail:
    """Sinch: ``{"code": "invalid_parameter", "text": "..."}``."""
    code = body.get("code", "invalid_request")
    return f"sinch_{code}", {"message": body.get("text", "")}


def parse_telnyx_error(body: dict[str, Any]) -> ErrorDetail:
    """Telnyx: ``{"errors": [{"code": "...", "detail": "..."}]}``."""
    errors = body.get("errors", [])
    if errors:
        first = errors[0]
        code = first.get("code", "invalid_request")
        return f"telnyx_{code}", {"message": first.get("detail", "")}
    return "invalid_request", {}


def parse_sendgrid_error(body: dict[str, Any]) -> ErrorDetail:
    """SendGrid: ``{"errors": [{"message": "..."}]}``."""
    errors = body.get("errors", [])
    if errors:
        msg = errors[0].get("message", "")
        if msg:
            return msg, {}
    return "invalid_request", {}


def final_refusal[R: ProviderResult](
    error: str,
    metadata: dict[str, Any] | None = None,
    *,
    result_cls: type[R],
) -> R:
    """A refusal a retry would meet again, as a *result_cls* declared not
    retryable: an event that holds nothing the vendor takes
    (``empty_message``), a media it cannot send, or a recipient that is no
    destination."""
    return result_cls(
        success=False, error=error, metadata={**(metadata or {}), "retryable": False}
    )


def partly_sent[R: ProviderResult](failure: R, sent: Sequence[ProviderResult]) -> R:
    """*failure* of a send that goes out as several messages, once the
    messages before it went out with the results *sent*.

    A retry sends the whole event again, so the chat would get those messages
    twice: once one went out, *failure* is declared not retryable, and carries
    what went out as :func:`fully_sent` names it: the first message's id as
    ``provider_message_id`` and every id in ``metadata["sent_message_ids"]``.
    With nothing sent it is returned as is.
    """
    if not sent:
        return failure
    ids = _ids_of(sent)
    metadata = {**failure.metadata, "retryable": False, "sent_message_ids": ids}
    return failure.model_copy(
        update={"provider_message_id": ids[0] if ids else None, "metadata": metadata}
    )


def fully_sent(sent: Sequence[ProviderResult]) -> ProviderResult:
    """The result of a send that went out whole as the messages of *sent*,
    in order: its first message's id as ``provider_message_id``, and every id
    in ``metadata["sent_message_ids"]``, as :func:`partly_sent` names the
    messages a failure leaves sent. A provider that can send an event as
    several messages answers every success so, one message or many."""
    ids = _ids_of(sent)
    return ProviderResult(
        success=True,
        provider_message_id=ids[0] if ids else None,
        metadata={"sent_message_ids": ids},
    )


def _ids_of(sent: Sequence[ProviderResult]) -> list[str]:
    """The ids of the messages of *sent* that have one, in order."""
    return [result.provider_message_id for result in sent if result.provider_message_id]


def handle_http_error(
    exc: Exception,
    httpx_module: Any,
    *,
    parse_400: Callable[[dict[str, Any]], ErrorDetail] | None = None,
    result_cls: type[ProviderResult] = ProviderResult,
) -> ProviderResult:
    """Convert an httpx exception to a *ProviderResult*.

    Provides consistent error categorization across all delivery providers:

    - ``TimeoutException`` → ``"timeout"``
    - ``HTTPStatusError 401`` → ``"auth_error"``
    - ``HTTPStatusError 429`` → ``"rate_limit"``
    - ``HTTPStatusError 400`` → provider-specific via *parse_400* callback,
      falling back to ``"invalid_request"``
    - Other ``HTTPStatusError`` → ``"http_{status_code}"``
    - Other ``HTTPError`` → its words, or its class's name where it has
      none (:func:`~roomkit.providers.utils.exception_text`): httpx's
      ``ReadError`` of a reset says nothing

    A refusal with a status declares whether a retry may succeed
    (:func:`refused_with_status`); a failure without one declares nothing.

    Args:
        exc: The caught httpx exception.
        httpx_module: The package of the client that raised it: ``httpx2``,
            or ``httpx`` for a client still built on it.
        parse_400: Optional callback that receives the JSON-decoded response
            body for a 400 status and returns ``(error_string, metadata_dict)``.
            If *None* or if JSON decoding fails, falls back to
            ``"invalid_request"``.
        result_cls: The result class to instantiate (default ``ProviderResult``).
            Pass a subclass like ``RCSDeliveryResult`` when needed.
    """
    if isinstance(exc, httpx_module.TimeoutException):
        return result_cls(success=False, error="timeout")

    if isinstance(exc, httpx_module.HTTPStatusError):
        status: int = exc.response.status_code
        error, metadata = _status_detail(exc, status, parse_400)
        return refused_with_status(status, error, metadata, result_cls=result_cls)

    return result_cls(success=False, error=exception_text(exc))


def _status_detail(
    exc: Any,
    status: int,
    parse_400: Callable[[dict[str, Any]], ErrorDetail] | None,
) -> ErrorDetail:
    """The error a refusal with *status* reads as, and its metadata."""
    if status == 401:
        return "auth_error", {}
    if status == 429:
        return "rate_limit", {}
    if status == 400:
        return _read_400(exc, parse_400)
    return f"http_{status}", {}


def _read_400(
    exc: Any,
    parse_400: Callable[[dict[str, Any]], ErrorDetail] | None,
) -> ErrorDetail:
    """Extract a structured error from a 400 response: ``invalid_request``
    where the body does not read, or reads as no error a result holds (a
    SendGrid message that is a number)."""
    if parse_400 is not None:
        try:
            error, metadata = parse_400(exc.response.json())
            # Built as the result will be: what it cannot hold falls back.
            ProviderResult(success=False, error=error, metadata=metadata)
        except Exception:  # nosec B110  # best-effort body parsing
            pass
        else:
            return error, metadata
    return "invalid_request", {}
