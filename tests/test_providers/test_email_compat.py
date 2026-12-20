"""The SDK's email entry points need no native imports until construction."""

from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass
from importlib.util import find_spec
from types import ModuleType
from unittest.mock import AsyncMock, Mock

import pytest

from roomkit.models.delivery import ProviderResult
from roomkit.providers.elasticemail import ElasticEmailConfig, ElasticEmailProvider
from roomkit.providers.elasticemail.config import ElasticEmailConfig as ElasticConfig
from roomkit.providers.elasticemail.email import ElasticEmailProvider as ElasticProvider
from roomkit.providers.email import EmailProvider
from roomkit.providers.sendgrid import SendGridConfig, SendGridProvider
from roomkit.providers.sendgrid.config import SendGridConfig as GridConfig
from roomkit.providers.sendgrid.email import SendGridProvider as GridProvider
from tests.conftest import make_event
from tests.environment_proxies import set_proxy_environment


@dataclass(frozen=True)
class _Vendor:
    name: str
    config: type[ElasticEmailConfig] | type[SendGridConfig]
    provider: type[EmailProvider]

    @property
    def module(self) -> str:
        return f"roomkit_providers.email.{self.name.lower()}"


@pytest.fixture(
    params=[
        _Vendor("ElasticEmail", ElasticEmailConfig, ElasticEmailProvider),
        _Vendor("SendGrid", SendGridConfig, SendGridProvider),
    ],
    ids=lambda vendor: vendor.name,
)
def vendor(request: pytest.FixtureRequest) -> _Vendor:
    return request.param


def test_original_module_paths() -> None:
    assert ElasticConfig is ElasticEmailConfig
    assert ElasticProvider is ElasticEmailProvider
    assert GridConfig is SendGridConfig
    assert GridProvider is SendGridProvider


def test_sdk_only_install_explains_how_to_enable_delivery(
    monkeypatch: pytest.MonkeyPatch, vendor: _Vendor
) -> None:
    monkeypatch.setitem(sys.modules, vendor.module, None)
    monkeypatch.setitem(sys.modules, "roomkit_providers", None)
    config = vendor.config(api_key="private", from_email="sender@example.com")
    with pytest.raises(ImportError, match="pip install 'roomkit-providers>=0") as error:
        vendor.provider(config)
    assert "private" not in str(error.value)


async def test_sdk_provider_delegates_the_request_and_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    vendor: _Vendor,
) -> None:
    native = AsyncMock(spec=EmailProvider)
    native.send.return_value = ProviderResult(success=True, provider_message_id="transaction")
    factory = Mock(return_value=native)
    module = ModuleType(vendor.module)
    monkeypatch.setattr(module, vendor.name, factory, raising=False)
    monkeypatch.setattr(module, vendor.name + "Config", vendor.config, raising=False)
    monkeypatch.setitem(sys.modules, module.__name__, module)

    class CustomConfig(vendor.config):
        unrelated: str = "app-only"

    config = CustomConfig(
        api_key="test",
        from_email="sender@example.com",
        timeout=8,
        connect_timeout=2,
        **({"is_transactional": False} if vendor.name == "ElasticEmail" else {}),
        from_name="Sender",
        base_url="http://127.0.0.1:1/send",
    )
    provider = vendor.provider(config)
    assert isinstance(provider, EmailProvider)
    assert provider.name == vendor.name + "Provider"
    expected = config.model_dump(exclude={"unrelated"})
    factory.assert_called_once_with(vendor.config(**expected))
    telemetry = Mock()
    provider._telemetry = telemetry
    event = make_event(body="Hello")
    try:
        result = await provider.send(event, "to@example.com", "from@example.com", "Subject")
        assert result is native.send.return_value
        native.send.assert_awaited_once_with(
            event, "to@example.com", "from@example.com", "Subject"
        )
        assert native._telemetry is telemetry
    finally:
        await provider.close()
    native.close.assert_awaited_once_with()


@pytest.mark.parametrize("stall", [False, True], ids=["disconnect", "timeout"])
async def test_no_response_is_a_failed_delivery(
    vendor: _Vendor, monkeypatch: pytest.MonkeyPatch, stall: bool
) -> None:
    if find_spec("roomkit_providers") is None:
        pytest.skip("requires the optional roomkit-providers wheel")
    set_proxy_environment(monkeypatch)

    async def no_reply(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await reader.readuntil(b"\r\n\r\n")
            if stall:
                # Wait for the client's deadline to close the connection.
                await reader.read()
        finally:
            writer.close()
            await writer.wait_closed()

    async with await asyncio.start_server(no_reply, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        config = vendor.config(
            api_key="test",
            from_email="sender@example.com",
            base_url=f"http://127.0.0.1:{port}/send",
            timeout=0.04 if stall else 2,
        )
        provider = vendor.provider(config)
        try:
            async with asyncio.timeout(5):
                result = await provider.send(make_event(body="Hello"), to="user@example.com")
        finally:
            await provider.close()
    assert result.success is False
    assert result.error
    if stall:
        assert result.error == "timeout"
