"""The legacy Elastic Email entry point needs no native imports until construction."""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import AsyncMock, Mock

import pytest

from roomkit.models.delivery import ProviderResult
from roomkit.providers.elasticemail import ElasticEmailConfig, ElasticEmailProvider
from roomkit.providers.email import EmailProvider
from tests.conftest import make_event


def test_sdk_only_install_explains_how_to_enable_delivery(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "roomkit_providers.email.elasticemail", None)
    monkeypatch.setitem(sys.modules, "roomkit_providers", None)
    config = ElasticEmailConfig(api_key="private", from_email="sender@example.com")
    with pytest.raises(ImportError, match="pip install 'roomkit-providers>=0") as error:
        ElasticEmailProvider(config)
    assert "private" not in str(error.value)


async def test_legacy_provider_delegates_the_whole_request_and_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from roomkit.providers.elasticemail.config import ElasticEmailConfig as Config
    from roomkit.providers.elasticemail.email import ElasticEmailProvider as Provider

    assert Config is ElasticEmailConfig
    assert Provider is ElasticEmailProvider
    native = AsyncMock(spec=EmailProvider)
    native.send.return_value = ProviderResult(success=True, provider_message_id="transaction")
    factory = Mock(return_value=native)
    module = ModuleType("roomkit_providers.email.elasticemail")
    monkeypatch.setattr(module, "ElasticEmail", factory, raising=False)
    monkeypatch.setattr(module, "ElasticEmailConfig", Config, raising=False)
    monkeypatch.setitem(sys.modules, module.__name__, module)

    class CustomConfig(Config):
        unrelated: str = "app-only"

    config = CustomConfig(
        api_key="test",
        from_email="sender@example.com",
        timeout=8,
        connect_timeout=2,
        is_transactional=False,
        from_name="Sender",
        base_url="http://127.0.0.1:1/send",
    )
    provider = Provider(config)
    assert isinstance(provider, EmailProvider)
    assert provider.name == "ElasticEmailProvider"
    expected = config.model_dump(exclude={"unrelated"})
    factory.assert_called_once_with(Config(**expected))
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
