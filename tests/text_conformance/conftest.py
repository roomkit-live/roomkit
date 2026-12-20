"""Every scenario runs on every driver; most run streamed and through ``generate()``."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from tests.text_conformance.driver import Driver
from tests.text_conformance.loopback import chat_server
from tests.text_conformance.mistral_wire import MistralWire
from tests.text_conformance.ollama_wire import OllamaWire
from tests.text_conformance.registry import drivers

_DRIVERS = drivers()


@pytest.fixture(params=sorted(_DRIVERS))
async def driver(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Driver]:
    """A fresh driver: it records the requests of its own provider."""
    instance = _DRIVERS[request.param]()
    if isinstance(instance, (OllamaWire, MistralWire)):
        async with chat_server(monkeypatch) as endpoint:
            instance.endpoint = endpoint
            yield instance
    else:
        yield instance


@pytest.fixture(params=["stream", "generate"])
def mode(request: pytest.FixtureRequest) -> str:
    return request.param
