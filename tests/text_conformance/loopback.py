"""Exercise native chat clients against a scripted server on a fresh loopback port."""

from __future__ import annotations

import asyncio
import ssl
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from email.parser import BytesParser

import httpx
import pytest

from roomkit.providers.ai.base import AIProvider
from tests.environment_proxies import set_proxy_environment
from tests.text_conformance.tls import route


class ChatServer:
    def __init__(self) -> None:
        self.url: str
        self.tls: ssl.SSLContext | None = None
        self.requests: list[httpx.Request] = []
        self.drop: str | None = None
        self.clients: list[AIProvider] = []
        self.answer: Callable[[httpx.Request], httpx.Response]

    async def receive(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            method, path, _ = (await reader.readline()).decode().split()
            headers = BytesParser().parsebytes(await reader.readuntil(b"\r\n\r\n"))
            if method == "CONNECT" and self.tls:
                writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
                await writer.drain()
                await writer.start_tls(self.tls)
                method, path, _ = (await reader.readline()).decode().split()
                headers = BytesParser().parsebytes(await reader.readuntil(b"\r\n\r\n"))
            body = await reader.readexactly(int(headers.get("Content-Length", "0")))
            if self.drop == "refused":
                return
            if self.drop == "dropped":
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    b"Content-Length: 100\r\n\r\n"
                )
                await writer.drain()
                return
            request = httpx.Request(method, self.url + path, headers=headers.items(), content=body)
            if path == "/test-token":
                response = httpx.Response(
                    200, json={"access_token": "local", "expires_in": 3600, "token_type": "Bearer"}
                )
            else:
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
async def chat_server(
    monkeypatch: pytest.MonkeyPatch, vendor: str = ""
) -> AsyncIterator[ChatServer]:
    pytest.importorskip("roomkit_providers")
    set_proxy_environment(monkeypatch)
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    endpoint = ChatServer()
    async with await asyncio.start_server(endpoint.receive, "127.0.0.1", 0) as server:
        endpoint.url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        if vendor in {"gemini", "vertex", "polargrid", "anthropic"}:
            endpoint.tls = route(monkeypatch, endpoint.url)
        try:
            yield endpoint
        finally:
            for client in endpoint.clients:
                await client.close()
