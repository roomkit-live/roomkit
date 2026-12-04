"""A messaging provider's request that gets no answer is a result, never an exception.

The SMS, RCS, email, Messenger, Telegram and webhook providers turn a request
that timed out, or a connection that failed, into the ``ProviderResult`` a
channel reads, and the reads beside a send into ``False`` or ``None``. Each
catches the errors of the package its client runs on, httpx2: an ``except``
left on httpx lets the failure out of the call (RMK-2376).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import httpx2
import pytest

from roomkit.models.delivery import ProviderResult
from tests.conftest import make_event
from tests.messaging_providers import MESSAGING_PROVIDERS, NUMBER

_REFUSED = "[Errno 111] Connection refused"

_FAILURES: dict[str, Callable[[httpx2.Request], Exception]] = {
    "read-timeout": lambda request: httpx2.ReadTimeout("timed out", request=request),
    "connect-error": lambda request: httpx2.ConnectError(_REFUSED, request=request),
}

_RECIPIENTS = {
    "sendgrid": "b@example.com",
    "elasticemail": "b@example.com",
    "messenger": "psid-1",
    "telegram": "12345",
    "webhook-http": "user-1",
}

Call = Callable[[Any], Awaitable[Any]]


def _send(case: str) -> Call:
    return lambda provider: provider.send(make_event(body="hi"), _RECIPIENTS.get(case, NUMBER))


# A send reports a timeout as such, and a failed connection in the failure's
# own words; Telegram by its type alone, as its text holds the bot token.
_SENT = {"read-timeout": "timeout", "connect-error": _REFUSED}
_SENT_TO_TELEGRAM = {"read-timeout": "timeout", "connect-error": "ConnectError"}

# Each call: the provider it is made on, the call, and what it answers on
# each failure (a send's error, another call's return value).
_CALLS: dict[str, tuple[str, Call, dict[str, object]]] = {
    **{
        f"{case}.send": (case, _send(case), _SENT)
        for case in MESSAGING_PROVIDERS
        if case != "telegram"
    },
    "telegram.send": ("telegram", _send("telegram"), _SENT_TO_TELEGRAM),
    "telnyx-rcs.check_capability": (
        "telnyx-rcs",
        lambda provider: provider.check_capability(NUMBER),
        dict.fromkeys(_FAILURES, False),
    ),
    "telegram.get_file": (
        "telegram",
        lambda provider: provider.get_file("file-1"),
        dict.fromkeys(_FAILURES),
    ),
    "telegram.download_file": (
        "telegram",
        lambda provider: provider.download_file("photos/file_1.jpg"),
        dict.fromkeys(_FAILURES),
    ),
}


def _answer(result: Any) -> object:
    """A failed send's error; another call's return value as it is."""
    if isinstance(result, ProviderResult):
        assert result.success is False
        return result.error
    return result


@pytest.mark.parametrize("failure", list(_FAILURES))
@pytest.mark.parametrize("call", list(_CALLS))
async def test_a_request_without_an_answer_is_a_result(call: str, failure: str) -> None:
    case, make_call, answers = _CALLS[call]

    def fail(request: httpx2.Request) -> httpx2.Response:
        raise _FAILURES[failure](request)

    provider = MESSAGING_PROVIDERS[case]()
    await provider._client.aclose()  # noqa: SLF001
    provider._client = httpx2.AsyncClient(transport=httpx2.MockTransport(fail))  # noqa: SLF001
    try:
        result = await make_call(provider)
    finally:
        await provider.close()

    assert _answer(result) == answers[failure]
