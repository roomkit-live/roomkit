"""Teams SDK surface with and without the optional native client."""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import AsyncMock, Mock

import pytest

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import ChannelData
from roomkit.providers.teams import (
    BotFrameworkTeamsProvider,
    InMemoryConversationReferenceStore,
    MockTeamsProvider,
    TeamsConfig,
    TeamsProvider,
    parse_teams_webhook,
)
from tests.conftest import make_event
from tests.test_providers.sms_wire import requires_sms as requires_native


def test_optional_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "roomkit_providers", None)
    monkeypatch.setitem(sys.modules, "roomkit_providers.teams.botframework", None)
    assert isinstance(MockTeamsProvider(), TeamsProvider)
    config = TeamsConfig(app_id="bot", app_password="private")
    with pytest.raises(ImportError, match="roomkit-providers>=0.6.0") as error:
        BotFrameworkTeamsProvider(config)
    assert "private" not in str(error.value)
    with pytest.raises(ImportError, match="roomkit-providers"):
        parse_teams_webhook({}, "teams")


async def test_keeps_threads_telemetry_and_application_state_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = ModuleType("roomkit_providers.teams.botframework")
    native = AsyncMock(spec=TeamsProvider)
    native.send.return_value = ProviderResult(success=True, provider_message_id="reply")
    build = Mock(return_value=native)
    monkeypatch.setattr(module, "TeamsConfig", TeamsConfig, raising=False)
    monkeypatch.setattr(module, "BotFrameworkTeams", build, raising=False)
    monkeypatch.setitem(sys.modules, module.__name__, module)

    class CustomConfig(TeamsConfig):
        local: str = "ignored"

    store = InMemoryConversationReferenceStore()
    provider = BotFrameworkTeamsProvider(
        CustomConfig(app_id="bot", app_password="pw"), conversation_store=store
    )
    build.assert_called_once_with(
        TeamsConfig(app_id="bot", app_password="pw"), conversation_store=store
    )
    telemetry = Mock()
    provider._telemetry = telemetry
    event = make_event(body="hello", metadata={"local": object()})
    event.channel_data = ChannelData(thread_id="thread")
    result = await provider.send(event, "chat")
    (sent, recipient), _ = native.send.await_args
    assert result is native.send.return_value and recipient == "chat"
    assert sent.content == event.content and sent.channel_data.thread_id == "thread"
    assert sent.metadata == {} and event.metadata.keys() == {"local"}
    assert native._telemetry is telemetry


@requires_native
async def test_conversation_store_outlives_the_connector() -> None:
    store = InMemoryConversationReferenceStore()
    provider = BotFrameworkTeamsProvider(
        TeamsConfig(app_id="bot", app_password="pw"), conversation_store=store
    )
    assert provider.conversation_store is store
    await provider.save_conversation_reference(
        {
            "type": "message",
            "channelId": "msteams",
            "id": "1",
            "from": {"id": "sender"},
            "recipient": {"id": "bot"},
            "conversation": {"id": "chat"},
            "serviceUrl": "https://example.org/",
        }
    )
    await provider.close()
    assert await store.get("chat") is not None
    with pytest.raises(RuntimeError, match="closed"):
        await provider.send(make_event(), "chat")
