"""The HTTP helpers the providers share, on httpx and on httpx2 (RMK-2376).

While RoomKit moves from httpx to httpx2, clients on both packages call these
helpers. A helper either reads the package the caller hands it, or names the
client it serves, so the same helper serves both until the move is done.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any

import httpx
import httpx2
import pytest

from roomkit.models.delivery import ProviderResult
from roomkit.providers.http_errors import handle_http_error, parse_twilio_error
from roomkit.providers.image.base import never_sent
from roomkit.providers.utils import refuse_httpx_transport

_PACKAGES = pytest.mark.parametrize("http", [httpx, httpx2], ids=["httpx", "httpx2"])


def _never_called(request: Any) -> Any:
    raise AssertionError("a refused transport sends nothing")


def test_an_httpx_transport_is_refused_naming_the_client_it_was_for() -> None:
    with pytest.raises(
        TypeError,
        match=r"httpx transport \(MockTransport\), and WebhookHTTPProvider runs on httpx2: "
        r"build it on httpx2\.AsyncBaseTransport instead",
    ):
        refuse_httpx_transport(httpx.MockTransport(_never_called), "WebhookHTTPProvider")


# ---------------------------------------------------------------------------
# handle_http_error: a delivery provider's failure, as a ProviderResult
# ---------------------------------------------------------------------------


def _status_error(http: ModuleType, status: int, body: dict[str, Any]) -> Exception:
    request = http.Request("POST", "https://vendor.example/messages")
    response = http.Response(status, json=body, request=request)
    error: Exception = http.HTTPStatusError(f"{status}", request=request, response=response)
    return error


_DELIVERY_FAILURES: dict[str, tuple[Any, ProviderResult]] = {
    "timeout": (
        lambda http: http.ReadTimeout("slow"),
        ProviderResult(success=False, error="timeout"),
    ),
    "401": (
        lambda http: _status_error(http, 401, {}),
        ProviderResult(success=False, error="auth_error"),
    ),
    "429": (
        lambda http: _status_error(http, 429, {}),
        ProviderResult(success=False, error="rate_limit"),
    ),
    "400": (
        lambda http: _status_error(http, 400, {"code": 21211, "message": "bad number"}),
        ProviderResult(success=False, error="twilio_21211", metadata={"message": "bad number"}),
    ),
    "500": (
        lambda http: _status_error(http, 500, {}),
        ProviderResult(success=False, error="http_500"),
    ),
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

    result = handle_http_error(build(http), http, parse_400=parse_twilio_error)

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
