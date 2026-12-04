"""A fake vendor and a fake proxy on loopback, for the tests of what the
proxy environment variables do to RoomKit's HTTP clients (RMK-2376).

The vendor listens on 127.0.0.2 and the proxy on 127.0.0.1: two addresses,
so a ``NO_PROXY`` range (``127.0.0.0/8``) can exempt the vendor while
``ALL_PROXY`` names the proxy. Each answers every request with the same
canned body and records its request line, so a test reads which of the two a
request reached: the proxy sees the absolute form
(``POST http://127.0.0.2:<port>/v1/...``), the vendor the path alone.

127.0.0.2 is a loopback address on Linux, not on macOS, where it does not
bind: the test is skipped there.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import pytest

VENDOR_HOST = "127.0.0.2"
PROXY_HOST = "127.0.0.1"

# Read in either case: urllib's getproxies(), which httpx, httpx2 and
# websockets read the environment through, takes any ``*_proxy`` variable, the
# lower-case one winning; websockets reads ``ws_proxy``, ``wss_proxy`` and
# ``socks_proxy`` too. A test clears all of them, so the developer's own proxy
# is not in it.
_PROXY_VARIABLES = (
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "ws_proxy",
    "wss_proxy",
    "socks_proxy",
)


@dataclass
class LoopbackServer:
    """A server on loopback: its base URL, and the request line of every
    request that reached it, in order."""

    url: str
    requests: list[str] = field(default_factory=list)


def _content_length(head: str) -> int:
    for line in head.split("\r\n")[1:]:
        name, _, value = line.partition(":")
        if name.strip().lower() == "content-length":
            return int(value.strip())
    return 0


@asynccontextmanager
async def loopback_server(
    host: str, body: bytes, content_type: str = "application/json"
) -> AsyncIterator[LoopbackServer]:
    """A server on *host* that answers every request ``200`` with *body*, of
    *content_type*, then closes the connection."""
    response = (
        b"HTTP/1.1 200 OK\r\nContent-Type: %s\r\n"
        b"Content-Length: %d\r\nConnection: close\r\n\r\n%s"
        % (content_type.encode(), len(body), body)
    )
    requests: list[str] = []

    async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1")
            await reader.readexactly(_content_length(head))
            method, target, _ = head.split(" ", 2)
            requests.append(f"{method} {target}")
            writer.write(response)
            await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    try:
        server = await asyncio.start_server(answer, host, 0)
    except OSError as exc:
        pytest.skip(f"{host} does not bind on this machine: {exc}")
    try:
        port = server.sockets[0].getsockname()[1]
        yield LoopbackServer(f"http://{host}:{port}", requests)
    finally:
        server.close()
        await server.wait_closed()


@asynccontextmanager
async def vendor_and_proxy(
    body: bytes, content_type: str = "application/json"
) -> AsyncIterator[tuple[LoopbackServer, LoopbackServer]]:
    """A fake vendor on 127.0.0.2 and a fake proxy on 127.0.0.1, both
    answering *body*, of *content_type*."""
    async with (
        loopback_server(VENDOR_HOST, body, content_type) as vendor,
        loopback_server(PROXY_HOST, body, content_type) as proxy,
    ):
        yield vendor, proxy


def set_proxy_environment(
    monkeypatch: pytest.MonkeyPatch,
    *,
    all_proxy: str | None = None,
    no_proxy: str | None = None,
) -> None:
    """Clear every proxy variable, in either case, then set ``ALL_PROXY`` and
    ``NO_PROXY`` to those given."""
    for name in _PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    if all_proxy is not None:
        monkeypatch.setenv("ALL_PROXY", all_proxy)
    if no_proxy is not None:
        monkeypatch.setenv("NO_PROXY", no_proxy)
