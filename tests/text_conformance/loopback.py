"""Exercise native chat clients against a scripted server on a fresh loopback port."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from email.parser import BytesParser

import httpx
import pytest

from roomkit.providers.ai.base import AIProvider
from tests.environment_proxies import set_proxy_environment


class ChatServer:
    def __init__(self) -> None:
        self.url: str
        self.requests: list[httpx.Request] = []
        self.clients: list[AIProvider] = []
        self.answer: Callable[[httpx.Request], httpx.Response]

    async def receive(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            method, path, _ = (await reader.readline()).decode().split()
            headers = BytesParser().parsebytes(await reader.readuntil(b"\r\n\r\n"))
            body = await reader.readexactly(int(headers.get("Content-Length", "0")))
            request = httpx.Request(method, self.url + path, headers=headers.items(), content=body)
            self.requests.append(request)
            response = self.answer(request)
            kind = response.headers.get("content-type", "application/json")
            writer.write(
                f"HTTP/1.1 {response.status_code} {response.reason_phrase}\r\n"
                f"Content-Type: {kind}\r\nConnection: close\r\n"
                f"Content-Length: {len(response.content)}\r\n\r\n".encode()
                + response.content
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()


@asynccontextmanager
async def chat_server(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[ChatServer]:
    pytest.importorskip("roomkit_providers")
    set_proxy_environment(monkeypatch)
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    endpoint = ChatServer()
    async with await asyncio.start_server(endpoint.receive, "127.0.0.1", 0) as server:
        endpoint.url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        try:
            yield endpoint
        finally:
            for client in endpoint.clients:
                await client.close()
