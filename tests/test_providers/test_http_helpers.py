"""The HTTP helpers the providers share, on httpx and on httpx2 (RMK-2376).

While RoomKit moves from httpx to httpx2, clients on both packages call these
helpers. A helper either reads the package the caller hands it, or names the
client it serves, so the same helper serves both until the move is done.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from roomkit.providers.utils import refuse_httpx_transport


def _never_called(request: Any) -> Any:
    raise AssertionError("a refused transport sends nothing")


def test_an_httpx_transport_is_refused_naming_the_client_it_was_for() -> None:
    with pytest.raises(
        TypeError,
        match=r"httpx transport \(MockTransport\), and WebhookHTTPProvider runs on httpx2: "
        r"build it on httpx2\.AsyncBaseTransport instead",
    ):
        refuse_httpx_transport(httpx.MockTransport(_never_called), "WebhookHTTPProvider")
