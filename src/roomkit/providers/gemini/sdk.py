"""The google-genai client RoomKit's Gemini providers share.

Built here rather than in each provider because its timeouts have to be set
in one specific way for the connect/read split to survive the SDK:

* A per-request ``timeout`` is flattened by google-genai to its largest
  value (``BaseSDK._coerce_timeout_ms`` keeps ``max(connect, read, write,
  pool)`` and hands the client one float again), so the split has to live on
  the httpx2 client itself.
* ``HttpOptions.async_client_args`` is not the place for it either: the SDK
  reuses those args as ``aiohttp.ClientSession.request()`` kwargs whenever
  aiohttp is importable (the ``twilio`` and ``gradium`` extras pull it in),
  and its Files API path then fails with "multiple values for keyword
  argument 'timeout'".
* Handing the SDK its own ``httpx2.AsyncClient`` (``httpx_async_client``) is
  the SDK's own switch for "httpx2, not aiohttp": every call, the Files API
  included, goes through that client with its timeout as the default, and
  httpx2 keeps applying the environment proxies and ``SSL_CERT_FILE`` it
  applies to any client it builds. The SDK builds its sync client on the
  package of that one, httpx2, unless ``GOOGLE_GENAI_HTTP_CLIENT`` names
  another.
* Even then the SDK's classic request path (streamed generation,
  ``models.list``, the Files API) hands the client ``timeout=None`` unless
  ``HttpOptions.timeout`` is set, and httpx2 reads an explicit ``None`` as
  "no timeout at all" rather than "the client's default"; only the
  Interactions API path leaves the default in place. A request hook on the
  client puts the budget back on any request that names none. One that
  names its own (the Files API: one flat value the SDK spreads over the
  connect too) keeps its read budget and takes the client's connect, the
  part of the budget the SDK cannot split.

The SDK does not close a client it was given, so the caller owns both
objects and closes them together.

A Developer API client names its version, :data:`DEVELOPER_API_VERSION`:
google-genai 3.0 made v1 the default, and the Live API, the voices endpoint
and the Decisions API answer 404 there.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from typing import Any, NamedTuple

import httpx2

from roomkit.providers._url_refusal import masking_url_refusal
from roomkit.providers.utils import HTTPTimeouts, http_timeout

logger = logging.getLogger("roomkit.providers.gemini.sdk")

DEVELOPER_API_VERSION = "v1beta"
"""The Gemini Developer API version every client RoomKit builds for it calls."""


class GenaiClient(NamedTuple):
    """A ``genai.Client``, the httpx2 client it runs on, and ``google.genai.types``.

    The caller owns the first two and closes them together with
    :func:`close_genai_client`. ``types`` rides along so a provider needs no
    import of its own once the client exists.
    """

    client: Any
    http: httpx2.AsyncClient
    types: Any


def _restore_client_timeout(
    timeout: httpx2.Timeout,
) -> Callable[[httpx2.Request], Awaitable[None]]:
    """A request hook keeping the client's budget on what the SDK sends.

    A request that names no budget at all (``timeout=None``, the SDK's
    classic path) gets the client's whole budget. One that names its own
    keeps its read budget and has its connect capped at the client's: the
    SDK's per-request value is one float spread over the connect as well,
    where ``connect_timeout`` is the ceiling by definition. A request already
    at or under it (the Interactions path, which leaves the client default in
    place) is not touched.
    """
    budget = timeout.as_dict()
    ceiling = budget["connect"]

    async def restore(request: httpx2.Request) -> None:
        current = request.extensions.get("timeout")
        if current is None or all(value is None for value in current.values()):
            request.extensions["timeout"] = dict(budget)
            return
        connect = current.get("connect")
        if ceiling is not None and (connect is None or connect > ceiling):
            request.extensions["timeout"] = {**current, "connect": ceiling}

    return restore


_ENV_KEY_WARNING = "Both GOOGLE_API_KEY and GEMINI_API_KEY are set."
"""Opening of the warning google-genai logs when both variables are set.

It is emitted from ``get_env_api_key()``, which the SDK calls unconditionally
at client construction and *before* it considers the key it was handed. So it
fires for RoomKit too, and what it then says is not merely noisy but wrong:
the client uses the key the provider passed, not ``GOOGLE_API_KEY``.
"""


class _DropEnvKeyWarning(logging.Filter):
    """Drop exactly that one record, matched on its text."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not record.getMessage().startswith(_ENV_KEY_WARNING)


@contextmanager
def _without_env_key_warning(*, explicit_key: bool) -> Generator[None, None, None]:
    """Silence the SDK's env-key warning around a construction we key ourselves.

    Installed for the duration of the ``genai.Client`` call and removed after,
    rather than left on the logger: an application that builds its own client
    from the environment still has a reason to hear it. Nothing is silenced
    when RoomKit did not supply the key either.
    """
    if not explicit_key:
        yield
        return
    sdk_logger = logging.getLogger("google_genai._api_client")
    log_filter = _DropEnvKeyWarning()
    sdk_logger.addFilter(log_filter)
    try:
        yield
    finally:
        sdk_logger.removeFilter(log_filter)


def build_genai_client(
    timeouts: HTTPTimeouts, *, provider: str, api_key: str, disable_retries: bool = False
) -> GenaiClient:
    """A client for the Gemini Developer API, authenticated by *api_key*.

    ``timeouts.timeout`` is the read/write/pool budget, ``connect_timeout``
    bounds the TCP connect. *provider* names the caller in the ImportError
    raised when google-genai is not installed.
    """
    return _build_client(
        timeouts,
        provider,
        api_version=DEVELOPER_API_VERSION,
        api_key=api_key,
        disable_retries=disable_retries,
    )


def build_vertex_genai_client(
    timeouts: HTTPTimeouts,
    *,
    provider: str,
    project: str,
    location: str,
    credentials: Any | None,
) -> GenaiClient:
    """A client for Gemini on Vertex AI, same budget as :func:`build_genai_client`.

    The identity is *credentials*, or the ADC chain when ``None``; a key on
    the request is not a thing Vertex accepts, which is why this is its own
    entry point rather than a keyword the caller could leave out.
    """
    return _build_client(
        timeouts,
        provider,
        vertexai=True,
        project=project,
        location=location,
        credentials=credentials,
    )


def _build_client(
    timeouts: HTTPTimeouts,
    provider: str,
    *,
    api_version: str | None = None,
    disable_retries: bool = False,
    **client_kwargs: Any,
) -> GenaiClient:
    """Build the pair behind both entry points; *client_kwargs* go to ``genai.Client``.

    *api_version* ``None`` keeps the SDK's default (Vertex AI's ``v1beta1``).
    """
    # Optional: the package root reaches this module (through the video
    # vision providers), so google-genai may not be imported at module
    # level — a base install has to import.
    try:
        from google import genai
    except ImportError as exc:
        raise ImportError(
            f"google-genai is required for {provider}. "
            "Install it with: pip install roomkit[gemini]"
        ) from exc

    timeout = http_timeout(timeouts)
    # ``follow_redirects`` matches the client the SDK would build itself. Built
    # first because the SDK takes it as an argument; should ``genai.Client``
    # then reject the key, a client that never sent a request holds nothing
    # to release. A proxy variable it cannot read is refused here, before
    # ``genai.Client`` builds its sync client from the same variables.
    http = masking_url_refusal(
        lambda: httpx2.AsyncClient(
            timeout=timeout,
            follow_redirects=True,
            event_hooks={"request": [_restore_client_timeout(timeout)]},
        )
    )
    with _without_env_key_warning(explicit_key="api_key" in client_kwargs):
        client = genai.Client(
            **client_kwargs,
            http_options=genai.types.HttpOptions(
                api_version=api_version,
                # The sync client is built by the SDK regardless; same budget.
                # It is built on httpx when GOOGLE_GENAI_HTTP_CLIENT says so,
                # and httpx cannot read httpx2's Timeout: as a tuple, each
                # package reads the budget into its own.
                client_args={
                    "timeout": (timeout.connect, timeout.read, timeout.write, timeout.pool)
                },
                httpx_async_client=http,
                # One attempt, so no retry, on the classic and the Interactions
                # paths alike; an impossible HTTP status keeps any status from
                # being retried, so a paid POST is never sent twice.
                **(
                    {"retry_options": {"attempts": 1, "http_status_codes": [0]}}
                    if disable_retries
                    else {}
                ),
            ),
        )
    return GenaiClient(client, http, genai.types)


async def close_genai_client(client: Any, http: httpx2.AsyncClient | None) -> None:
    """Close a pair from :func:`build_genai_client`; either may be ``None``.

    The SDK's own close is best effort (a transport already gone is not worth
    an exception) and takes two calls, ``aclose`` leaving the sync client the
    SDK builds regardless to ``close``. The httpx2 client it was
    given is closed whatever happens, since the SDK never closes one it did
    not build.
    """
    try:
        if client is not None:
            await client.aio.aclose()
            client.close()
    except Exception:
        logger.debug("genai client close failed", exc_info=True)
    finally:
        if http is not None:
            await http.aclose()
