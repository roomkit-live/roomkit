"""Shared fixtures for the provider tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest

from roomkit.providers.gemini import sdk as gemini_sdk
from tests.environment_proxies import set_proxy_environment
from tests.test_providers.sms_wire import SMSWire


@pytest.fixture(autouse=True)
async def _close_genai_http_clients(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    """Close the httpx2 client of every Gemini provider a test builds.

    The chat, image and Vertex providers hand the SDK a real ``httpx2.AsyncClient``
    in ``__init__``, mocked ``google.genai`` or not, and most tests here never
    call ``close()``: that client opens no socket, but it is still a resource
    left to the garbage collector. Recorded at the one place they are built.
    """
    built: list[gemini_sdk.GenaiClient] = []
    build = gemini_sdk._build_client

    def record(*args: Any, **kwargs: Any) -> gemini_sdk.GenaiClient:
        result = build(*args, **kwargs)
        built.append(result)
        return result

    monkeypatch.setattr(gemini_sdk, "_build_client", record)
    yield
    for result in built:
        if not result.http.is_closed:
            await result.http.aclose()


@pytest.fixture
async def sms_wire(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[SMSWire]:
    set_proxy_environment(monkeypatch)
    wire = SMSWire()
    async with await asyncio.start_server(wire.receive, "127.0.0.1", 0) as server:
        wire.url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        try:
            yield wire
        finally:
            for provider in wire.providers:
                await provider.close()
