"""Serve the recording API on loopback to test the native RoomKit integration."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import pytest


class Interactions:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.response: bytes = b"{}"
        self.url = ""
        self.received: list[tuple[str, str]] = []

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            request = await reader.readuntil(b"\r\n\r\n")
            line, *headers = request.decode("ascii").splitlines()
            method, path, _ = line.split()
            self.received.append((method, path))
            fields = {k.lower(): v.strip() for h in headers if h for k, v in [h.split(":", 1)]}
            body = await reader.readexactly(int(fields.get("content-length", "0")))
            if method == "POST" and path == "/v1beta/interactions":
                self.calls.append(json.loads(body))
                response = self.response
                status = "200 OK"
            else:
                status = "404 Not Found"
                response = b"{}"
            head = (
                f"HTTP/1.1 {status}\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(response)}\r\nConnection: close\r\n\r\n"
            )
            writer.write(head.encode() + response)
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()


@pytest.fixture(name="gemini_endpoint")
async def serve_gemini_endpoint() -> AsyncIterator[Interactions]:
    endpoint = Interactions()
    async with await asyncio.start_server(endpoint.handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        endpoint.url = f"http://127.0.0.1:{port}/v1beta"
        yield endpoint
