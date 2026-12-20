"""Every scenario runs on every driver; most run streamed and through ``generate()``."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from tests.text_conformance.driver import Driver
from tests.text_conformance.http_wire import HttpWire, http_wires
from tests.text_conformance.loopback import chat_server
from tests.text_conformance.mistral_wire import MistralWire
from tests.text_conformance.ollama_wire import OllamaWire
from tests.text_conformance.openai_wire import LlamaCppWire
from tests.text_conformance.registry import drivers

_DRIVERS = drivers()


@pytest.fixture(params=sorted(_DRIVERS))
async def driver(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Driver]:
    """A fresh driver: it records the requests of its own provider."""
    instance = _DRIVERS[request.param]()
    if isinstance(instance, (OllamaWire, MistralWire, LlamaCppWire)):
        async with chat_server(monkeypatch) as endpoint:
            instance.endpoint = endpoint
            if isinstance(instance, LlamaCppWire):
                instance.install_server(request.getfixturevalue("tmp_path"))
            yield instance
    else:
        yield instance


@pytest.fixture(params=["stream", "generate"])
def mode(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture
async def wire(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[HttpWire]:
    if request.param not in {"mistral", "ollama", "llamacpp"}:
        yield next(item for item in http_wires() if item.label == request.param)
        return
    async with chat_server(monkeypatch) as server:
        managed = None
        if request.param == "llamacpp":
            managed = LlamaCppWire()
            managed.endpoint = server
            managed.install_server(request.getfixturevalue("tmp_path"))
        yield next(item for item in http_wires(server, managed) if item.label == request.param)
