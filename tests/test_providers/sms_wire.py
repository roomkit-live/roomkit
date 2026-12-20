"""Exercise messaging transports against a local vendor on a fresh port per test."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from email.parser import BytesParser
from http import HTTPStatus
from importlib.util import find_spec
from typing import Any

import httpx2
import pytest

requires_sms = pytest.mark.skipif(
    find_spec("roomkit_providers") is None, reason="requires roomkit-providers"
)


class SMSWire:
    """Capture the actual HTTP request and respond as the vendor would."""

    def __init__(self) -> None:
        self.url: str
        self.requests: list[httpx2.Request] = []
        self.handler: Callable[[httpx2.Request], httpx2.Response]
        self.transport: httpx2.AsyncBaseTransport | None = None
        self.providers: list[Any] = []

    def reply(self, data: dict[str, Any] | list[dict[str, Any]], status_code: int = 200) -> None:
        replies = list(data) if isinstance(data, list) else [data]

        def answer(request: httpx2.Request) -> httpx2.Response:
            body = replies.pop(0) if len(replies) > 1 else replies[0]
            return httpx2.Response(status_code, json=body)

        self.handler = answer

    def provider(self, build: Callable[..., Any], config: Any) -> Any:
        provider = build(config.model_copy(update={"api_base_url": self.url}))
        self.providers.append(provider)
        return provider

    def scripted(
        self, build: Callable[..., Any], config: Any, transport: httpx2.AsyncBaseTransport
    ) -> Any:
        """Run a scripted vendor over HTTP, including real timeout and disconnect paths."""
        self.transport = transport
        return self.provider(build, config.model_copy(update={"timeout": 0.5}))

    async def receive(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            method, path, _ = (await reader.readline()).decode().split()
            headers = BytesParser().parsebytes(await reader.readuntil(b"\r\n\r\n"))
            body = await reader.readexactly(int(headers.get("Content-Length", "0")))
            request = httpx2.Request(
                method, self.url + path, headers=headers.items(), content=body
            )
            self.requests.append(request)
            if self.transport is None:
                response = self.handler(request)
            else:
                try:
                    response = await self.transport.handle_async_request(request)
                except httpx2.TimeoutException:
                    await reader.read()
                    return
                except httpx2.TransportError:
                    return
            status = HTTPStatus(response.status_code)
            writer.write(
                f"HTTP/1.1 {status.value} {status.phrase}\r\n"
                "Content-Type: application/json\r\nConnection: close\r\n"
                f"Content-Length: {len(response.content)}\r\n\r\n".encode()
                + response.content
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()


@asynccontextmanager
async def failed_endpoint(failure: str) -> AsyncIterator[str]:
    """Expose the same local transport failures to messaging clients."""

    async def fail(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await reader.readuntil(b"\r\n\r\n")
            if failure == "timeout":
                await reader.read()
        finally:
            writer.close()
            await writer.wait_closed()

    async with await asyncio.start_server(fail, "127.0.0.1", 0) as server:
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        if failure == "refused":
            server.close()
        yield url
