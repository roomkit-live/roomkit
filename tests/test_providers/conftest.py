"""Shared fixtures for the provider tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from tests.environment_proxies import set_proxy_environment
from tests.test_providers.sms_wire import SMSWire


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
