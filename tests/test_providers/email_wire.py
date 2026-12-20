"""Local mail API for testing the SDK with installed email providers."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from email.parser import BytesParser
from email.policy import default as email_policy
from importlib.util import find_spec
from typing import Any

import httpx2
import pytest

from roomkit.providers.email import EmailProvider
from tests.environment_proxies import set_proxy_environment


class Mailbox:
    """Record real provider requests without sending any mail."""

    def __init__(self, build: Callable[..., EmailProvider]) -> None:
        self._build = build
        self.url = ""
        self.requests: list[httpx2.Request] = []
        self.response: dict[str, Any] | None = None
        self.message_id: str | None = None
        self.status = 200
        self.providers: list[EmailProvider] = []

    def provider(self, **overrides: Any) -> EmailProvider:
        provider = self._build(base_url=self.url, **overrides)
        self.providers.append(provider)
        return provider

    async def receive(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            request, headers = head.split(b"\r\n", 1)
            assert request.startswith(b"POST /send ")
            message = BytesParser(policy=email_policy).parsebytes(headers)
            body = await reader.readexactly(int(message["Content-Length"]))
            self.requests.append(
                httpx2.Request("POST", self.url, headers=message.items(), content=body)
            )
            reply = b"" if self.response is None else json.dumps(self.response).encode()
            identifier = f"X-Message-Id: {self.message_id}\r\n" if self.message_id else ""
            response = (
                f"HTTP/1.1 {self.status} Reply\r\n"
                f"{identifier}Content-Length: {len(reply)}\r\nConnection: close\r\n\r\n"
            )
            writer.write(response.encode() + reply)
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()


@asynccontextmanager
async def email_server(
    monkeypatch: pytest.MonkeyPatch, build: Callable[..., EmailProvider]
) -> AsyncIterator[Mailbox]:
    if find_spec("roomkit_providers") is None:
        pytest.skip("requires the optional roomkit-providers wheel")
    set_proxy_environment(monkeypatch)
    wire = Mailbox(build)
    async with await asyncio.start_server(wire.receive, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        wire.url = f"http://127.0.0.1:{port}/send"
        try:
            yield wire
        finally:
            for provider in wire.providers:
                await provider.close()
