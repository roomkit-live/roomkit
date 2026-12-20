"""The HTTP helpers the providers share, on httpx and on httpx2 (RMK-2376).

While RoomKit moves from httpx to httpx2, clients on both packages call these
helpers. Each reads the package the caller hands it, so the same helper serves
both until the move is done. The refusal of an httpx transport is tested
through the classes that make it (``test_http.py``, ``test_openai_transport.py``).
"""

from __future__ import annotations

from types import ModuleType
from typing import Any

import httpx
import httpx2
import pytest

from roomkit.models.delivery import ProviderResult
from roomkit.providers.http_errors import handle_http_error
from roomkit.providers.image.base import never_sent

_PACKAGES = pytest.mark.parametrize("http", [httpx, httpx2], ids=["httpx", "httpx2"])


# ---------------------------------------------------------------------------
# handle_http_error: a delivery provider's failure, as a ProviderResult
# ---------------------------------------------------------------------------


def _status_error(http: ModuleType, status: int, body: dict[str, Any]) -> Exception:
    request = http.Request("POST", "https://vendor.example/messages")
    response = http.Response(status, json=body, request=request)
    error: Exception = http.HTTPStatusError(f"{status}", request=request, response=response)
    return error


def _refused(error: str, *, retryable: bool, **metadata: Any) -> ProviderResult:
    return ProviderResult(
        success=False, error=error, metadata={**metadata, "retryable": retryable}
    )


def _vendor_error(body: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    return f"vendor_{body.get('code', 'invalid_request')}", {"message": body.get("message", "")}


_DELIVERY_FAILURES: dict[str, tuple[Any, ProviderResult]] = {
    "timeout": (
        lambda http: http.ReadTimeout("slow"),
        ProviderResult(success=False, error="timeout"),
    ),
    "401": (
        lambda http: _status_error(http, 401, {}),
        _refused("auth_error", retryable=False),
    ),
    "429": (
        lambda http: _status_error(http, 429, {}),
        _refused("rate_limit", retryable=True),
    ),
    "400": (
        lambda http: _status_error(http, 400, {"code": 21211, "message": "bad number"}),
        _refused("vendor_21211", retryable=False, message="bad number"),
    ),
    "400-unread": (
        lambda http: _status_error(http, 400, {}),
        _refused("vendor_invalid_request", retryable=False, message=""),
    ),
    **{
        str(status): (
            lambda http, status=status: _status_error(http, status, {}),
            _refused(f"http_{status}", retryable=retryable),
        )
        for status, retryable in [
            (403, False),
            (404, False),
            (408, True),
            (409, True),
            (413, False),
            (422, False),
            (425, False),
            (500, True),
            (503, True),
        ]
    },
    "transport": (
        lambda http: http.ConnectError("refused"),
        ProviderResult(success=False, error="refused"),
    ),
}


@_PACKAGES
@pytest.mark.parametrize("failure", list(_DELIVERY_FAILURES))
def test_handle_http_error_reads_the_errors_of_the_package_handed(
    http: ModuleType, failure: str
) -> None:
    build, expected = _DELIVERY_FAILURES[failure]

    result = handle_http_error(build(http), http, parse_400=_vendor_error)

    assert result == expected


# ---------------------------------------------------------------------------
# never_sent: whether a paid generation's request never left
# ---------------------------------------------------------------------------

_TRANSPORT_FAILURES: dict[str, tuple[Any, bool]] = {
    "connect-error": (lambda http: http.ConnectError("refused"), True),
    "connect-timeout": (lambda http: http.ConnectTimeout("no route"), True),
    "pool-timeout": (lambda http: http.PoolTimeout("no connection free"), True),
    "read-timeout": (lambda http: http.ReadTimeout("slow"), False),
    "dropped": (lambda http: http.RemoteProtocolError("dropped"), False),
}


def _caused_by(cause: BaseException) -> BaseException:
    """An SDK's own error raised from the HTTP client's, as the openai SDK's is."""
    error = RuntimeError("the SDK's connection error")
    error.__cause__ = cause
    return error


@_PACKAGES
@pytest.mark.parametrize("failure", list(_TRANSPORT_FAILURES))
@pytest.mark.parametrize("chained", [False, True], ids=["raised", "as-cause"])
def test_never_sent_reads_the_errors_of_the_package_handed(
    http: ModuleType, failure: str, chained: bool
) -> None:
    build, unsent = _TRANSPORT_FAILURES[failure]
    error = build(http)

    assert never_sent(_caused_by(error) if chained else error, http) is unsent
