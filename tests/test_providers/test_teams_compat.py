"""Teams SDK surface with and without the optional native client."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from roomkit.models.event import ChannelData
from roomkit.providers.teams import (
    BotFrameworkTeamsProvider,
    InMemoryConversationReferenceStore,
    TeamsConfig,
)
from tests.conftest import make_event
from tests.test_providers.sms_wire import requires_sms as requires_native


@requires_native
async def test_keeps_threads_telemetry_and_application_state_separate() -> None:
    class CustomConfig(TeamsConfig):
        local: str = "ignored"

    store = InMemoryConversationReferenceStore()
    from tests.test_providers.test_teams import _channel_activity, _Wire, teams_wire

    wire = _Wire()
    with pytest.MonkeyPatch.context() as patch, teams_wire(patch, wire.answer):
        provider = BotFrameworkTeamsProvider(
            CustomConfig(app_id="bot", app_password="pw"), conversation_store=store
        )
        try:
            telemetry = Mock()
            provider._telemetry = telemetry
            await provider.save_conversation_reference(_channel_activity())
            event = make_event(body="hello", metadata={"local": object()})
            event.channel_data = ChannelData(thread_id="act-root")
            result = await provider.send(event, "19:general@thread.tacv2")
            assert result.success and result.provider_message_id == "reply-1"
            assert event.metadata.keys() == {"local"}
            assert telemetry.record_metric.called
            assert provider.conversation_store is store
            [(_, path, body)] = wire.connector()
            assert path.endswith("/activities/act-root")
            assert body["text"] == "hello"
        finally:
            await provider.close()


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
