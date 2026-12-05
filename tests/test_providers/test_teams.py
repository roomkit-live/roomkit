"""Tests for the Microsoft Teams provider."""

from __future__ import annotations

import io
import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import parse_qsl, unquote, urlsplit

import jwt
import pytest
import requests
import urllib3
from botbuilder.core import BotAdapter, TurnContext
from botbuilder.core.teams import TeamsInfo
from botbuilder.schema.teams import TeamsChannelAccount, TeamsPagedMembersResult
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from pydantic import SecretStr, ValidationError

from roomkit.channels import TeamsChannel, WebSocketChannel
from roomkit.core.framework import RoomKit
from roomkit.models.enums import EventType
from roomkit.models.event import ChannelData, DeleteContent, EditContent, TextContent
from roomkit.providers.teams import (
    BotFrameworkTeamsProvider,
    InMemoryConversationReferenceStore,
    MockTeamsProvider,
    TeamsConfig,
    TeamsMember,
    is_bot_added,
    parse_teams_activity,
    parse_teams_reactions,
    parse_teams_webhook,
)
from tests.conftest import make_event

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _personal_message_payload(
    text: str = "Hello from Teams",
    sender_id: str = "user-aad-1",
    sender_name: str = "Alice",
    bot_id: str = "bot-aad-1",
    conversation_id: str = "conv-1",
    activity_id: str = "act-1",
    service_url: str = "https://smba.trafficmanager.net/teams/",
    tenant_id: str = "tenant-abc",
    **overrides: Any,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": "message",
        "id": activity_id,
        "text": text,
        "from": {"id": sender_id, "name": sender_name},
        "recipient": {"id": bot_id, "name": "TestBot"},
        "conversation": {"id": conversation_id, "conversationType": "personal"},
        "serviceUrl": service_url,
        "channelData": {"tenant": {"id": tenant_id}},
    }
    payload.update(overrides)
    return payload


def _group_message_payload(
    text: str = "<at>TestBot</at> Hello from group",
    sender_id: str = "user-aad-2",
    sender_name: str = "Bob",
    bot_id: str = "bot-aad-1",
    conversation_id: str = "group-conv-1",
    activity_id: str = "act-2",
    service_url: str = "https://smba.trafficmanager.net/teams/",
    tenant_id: str = "tenant-abc",
    **overrides: Any,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": "message",
        "id": activity_id,
        "text": text,
        "from": {"id": sender_id, "name": sender_name},
        "recipient": {"id": bot_id, "name": "TestBot"},
        "conversation": {
            "id": conversation_id,
            "conversationType": "groupChat",
            "isGroup": True,
        },
        "serviceUrl": service_url,
        "channelData": {"tenant": {"id": tenant_id}},
        "entities": [
            {
                "type": "mention",
                "mentioned": {"id": bot_id, "name": "TestBot"},
                "text": "<at>TestBot</at>",
            }
        ],
    }
    payload.update(overrides)
    return payload


def _conversation_update_payload(
    members_added: list[dict[str, str]] | None = None,
    bot_id: str = "bot-aad-1",
    conversation_id: str = "conv-1",
) -> dict[str, Any]:
    return {
        "type": "conversationUpdate",
        "id": "update-1",
        "conversation": {"id": conversation_id, "conversationType": "personal"},
        "recipient": {"id": bot_id, "name": "TestBot"},
        "from": {"id": "user-aad-1", "name": "Alice"},
        "membersAdded": members_added or [],
        "serviceUrl": "https://smba.trafficmanager.net/teams/",
        "channelData": {"tenant": {"id": "tenant-abc"}},
    }


# ---------------------------------------------------------------------------
# TeamsConfig
# ---------------------------------------------------------------------------


class TestTeamsConfig:
    def test_defaults(self) -> None:
        cfg = TeamsConfig(app_id="my-app", app_password="s3cret")
        assert cfg.tenant_id == "common"
        assert cfg.app_id == "my-app"

    def test_app_password_is_secret(self) -> None:
        cfg = TeamsConfig(app_id="my-app", app_password="s3cret")
        assert isinstance(cfg.app_password, SecretStr)
        assert cfg.app_password.get_secret_value() == "s3cret"
        # Ensure __repr__/str does not leak the secret
        assert "s3cret" not in repr(cfg)

    def test_custom_tenant_id(self) -> None:
        cfg = TeamsConfig(app_id="my-app", app_password="pw", tenant_id="my-tenant")
        assert cfg.tenant_id == "my-tenant"


# ---------------------------------------------------------------------------
# TeamsConfig — Certificate Auth
# ---------------------------------------------------------------------------


class TestTeamsConfigCertificateAuth:
    """Tests for certificate-based authentication config."""

    def test_valid_cert_config(self) -> None:
        cfg = TeamsConfig(
            app_id="my-app",
            certificate_thumbprint="AABBCCDD",
            certificate_private_key="-----BEGIN RSA PRIVATE KEY-----\nfake",
        )
        assert cfg.uses_certificate_auth is True
        assert cfg.certificate_thumbprint == "AABBCCDD"

    def test_cert_config_with_public_cert(self) -> None:
        cfg = TeamsConfig(
            app_id="my-app",
            certificate_thumbprint="AABBCCDD",
            certificate_private_key="-----BEGIN RSA PRIVATE KEY-----\nfake",
            certificate_public="-----BEGIN CERTIFICATE-----\npublic",
        )
        assert cfg.certificate_public == "-----BEGIN CERTIFICATE-----\npublic"

    def test_cert_config_with_custom_tenant(self) -> None:
        cfg = TeamsConfig(
            app_id="my-app",
            certificate_thumbprint="AABBCCDD",
            certificate_private_key="key-data",
            tenant_id="my-tenant",
        )
        assert cfg.tenant_id == "my-tenant"
        assert cfg.uses_certificate_auth is True

    def test_private_key_is_secret(self) -> None:
        cfg = TeamsConfig(
            app_id="my-app",
            certificate_thumbprint="AABBCCDD",
            certificate_private_key="super-secret-key",
        )
        assert isinstance(cfg.certificate_private_key, SecretStr)
        assert cfg.certificate_private_key.get_secret_value() == "super-secret-key"
        assert "super-secret-key" not in repr(cfg)

    def test_password_auth_backward_compat(self) -> None:
        cfg = TeamsConfig(app_id="my-app", app_password="s3cret")
        assert cfg.uses_certificate_auth is False
        assert cfg.app_password is not None
        assert cfg.app_password.get_secret_value() == "s3cret"

    def test_both_password_and_cert_raises(self) -> None:
        with pytest.raises(ValidationError, match="Cannot specify both"):
            TeamsConfig(
                app_id="my-app",
                app_password="pw",
                certificate_thumbprint="AABBCCDD",
                certificate_private_key="key-data",
            )

    def test_neither_password_nor_cert_raises(self) -> None:
        with pytest.raises(ValidationError, match="must be provided"):
            TeamsConfig(app_id="my-app")

    def test_thumbprint_without_key_raises(self) -> None:
        with pytest.raises(ValidationError, match="certificate_private_key"):
            TeamsConfig(app_id="my-app", certificate_thumbprint="AABBCCDD")

    def test_key_without_thumbprint_raises(self) -> None:
        with pytest.raises(ValidationError, match="certificate_thumbprint"):
            TeamsConfig(app_id="my-app", certificate_private_key="key-data")

    def test_certificate_public_without_cert_auth_raises(self) -> None:
        with pytest.raises(ValidationError, match="certificate_public is only valid"):
            TeamsConfig(
                app_id="my-app",
                app_password="pw",
                certificate_public="-----BEGIN CERTIFICATE-----\npublic",
            )


# ---------------------------------------------------------------------------
# parse_teams_activity
# ---------------------------------------------------------------------------


class TestParseTeamsActivity:
    def test_parse_message_activity(self) -> None:
        payload = _personal_message_payload()
        result = parse_teams_activity(payload)

        assert result["activity_type"] == "message"
        assert result["conversation_id"] == "conv-1"
        assert result["conversation_type"] == "personal"
        assert result["conversation_name"] == ""
        assert result["is_group"] is False
        assert result["service_url"] == "https://smba.trafficmanager.net/teams/"
        assert result["tenant_id"] == "tenant-abc"
        assert result["sender_id"] == "user-aad-1"
        assert result["sender_name"] == "Alice"
        assert result["bot_id"] == "bot-aad-1"
        assert result["reply_to_id"] == ""
        assert result["members_added"] == []
        assert result["members_removed"] == []

    def test_parse_activity_with_reply_to_id(self) -> None:
        payload = _personal_message_payload(replyToId="parent-act-99")
        result = parse_teams_activity(payload)
        assert result["reply_to_id"] == "parent-act-99"

    def test_parse_conversation_update(self) -> None:
        payload = _conversation_update_payload(
            members_added=[{"id": "bot-aad-1"}, {"id": "user-aad-1"}],
        )
        result = parse_teams_activity(payload)

        assert result["activity_type"] == "conversationUpdate"
        assert result["members_added"] == ["bot-aad-1", "user-aad-1"]

    def test_parse_group_chat(self) -> None:
        payload = _group_message_payload()
        result = parse_teams_activity(payload)

        assert result["is_group"] is True
        assert result["conversation_type"] == "groupChat"
        assert result["conversation_name"] == ""

    def test_parse_group_chat_with_name(self) -> None:
        """Group chats with a name should include conversation_name."""
        payload = _group_message_payload()
        payload["conversation"]["name"] = "General"
        result = parse_teams_activity(payload)

        assert result["is_group"] is True
        assert result["conversation_name"] == "General"

    def test_parse_channel_type_is_group(self) -> None:
        """conversationType='channel' should also be detected as group."""
        payload = _personal_message_payload()
        payload["conversation"]["conversationType"] = "channel"
        result = parse_teams_activity(payload)

        assert result["is_group"] is True

    def test_parse_empty_payload(self) -> None:
        result = parse_teams_activity({})

        assert result["activity_type"] == ""
        assert result["conversation_id"] == ""
        assert result["conversation_type"] == "personal"
        assert result["is_group"] is False
        assert result["service_url"] == ""
        assert result["tenant_id"] == ""
        assert result["sender_id"] == ""
        assert result["sender_name"] == ""
        assert result["bot_id"] == ""
        assert result["members_added"] == []
        assert result["members_removed"] == []


# ---------------------------------------------------------------------------
# is_bot_added
# ---------------------------------------------------------------------------


class TestIsBotAdded:
    def test_bot_added(self) -> None:
        payload = _conversation_update_payload(
            members_added=[{"id": "bot-aad-1"}],
        )
        assert is_bot_added(payload) is True

    def test_bot_added_among_multiple(self) -> None:
        payload = _conversation_update_payload(
            members_added=[{"id": "user-aad-2"}, {"id": "bot-aad-1"}],
        )
        assert is_bot_added(payload) is True

    def test_bot_not_added(self) -> None:
        payload = _conversation_update_payload(
            members_added=[{"id": "user-aad-2"}],
        )
        assert is_bot_added(payload) is False

    def test_not_conversation_update(self) -> None:
        payload = _personal_message_payload()
        assert is_bot_added(payload) is False

    def test_with_explicit_bot_id(self) -> None:
        payload = _conversation_update_payload(
            members_added=[{"id": "custom-bot-id"}],
        )
        assert is_bot_added(payload, bot_id="custom-bot-id") is True

    def test_with_explicit_bot_id_mismatch(self) -> None:
        payload = _conversation_update_payload(
            members_added=[{"id": "other-id"}],
        )
        assert is_bot_added(payload, bot_id="custom-bot-id") is False

    def test_empty_members_added(self) -> None:
        payload = _conversation_update_payload(members_added=[])
        assert is_bot_added(payload) is False


# ---------------------------------------------------------------------------
# parse_teams_webhook
# ---------------------------------------------------------------------------


class TestParseTeamsWebhook:
    def test_parse_personal_message(self) -> None:
        payload = _personal_message_payload(text="Hi bot!")
        messages = parse_teams_webhook(payload, channel_id="teams-main")

        assert len(messages) == 1
        msg = messages[0]
        assert msg.channel_id == "teams-main"
        assert msg.sender_id == "user-aad-1"
        assert isinstance(msg.content, TextContent)
        assert msg.content.body == "Hi bot!"
        assert msg.external_id == "act-1"
        assert msg.idempotency_key == "act-1"

    def test_parse_group_message_with_mention(self) -> None:
        payload = _group_message_payload(text="<at>TestBot</at> What time is it?")
        messages = parse_teams_webhook(payload, channel_id="teams-main")

        assert len(messages) == 1
        msg = messages[0]
        assert isinstance(msg.content, TextContent)
        # The <at>...</at> mention tag should be stripped
        assert msg.content.body == "What time is it?"

    def test_parse_non_message_ignored(self) -> None:
        payload = _conversation_update_payload(
            members_added=[{"id": "bot-aad-1"}],
        )
        messages = parse_teams_webhook(payload, channel_id="teams-main")
        assert messages == []

    def test_parse_empty_text_ignored(self) -> None:
        payload = _personal_message_payload(text="")
        messages = parse_teams_webhook(payload, channel_id="teams-main")
        assert messages == []

    def test_parse_whitespace_only_text_ignored(self) -> None:
        payload = _personal_message_payload(text="   ")
        messages = parse_teams_webhook(payload, channel_id="teams-main")
        assert messages == []

    def test_metadata_fields(self) -> None:
        payload = _personal_message_payload()
        messages = parse_teams_webhook(payload, channel_id="teams-main")

        assert len(messages) == 1
        meta = messages[0].metadata
        assert meta["sender_name"] == "Alice"
        assert meta["conversation_id"] == "conv-1"
        assert meta["conversation_type"] == "personal"
        assert meta["is_group"] is False
        assert meta["bot_mentioned"] is True
        assert meta["service_url"] == "https://smba.trafficmanager.net/teams/"
        assert meta["tenant_id"] == "tenant-abc"

    def test_bot_mentioned_in_personal(self) -> None:
        """In personal chats the bot is always implicitly addressed."""
        payload = _personal_message_payload()
        # Personal chat without explicit entities -- bot_mentioned is still True
        messages = parse_teams_webhook(payload, channel_id="teams-main")

        assert messages[0].metadata["bot_mentioned"] is True

    def test_bot_mentioned_in_group_with_entity(self) -> None:
        payload = _group_message_payload()
        messages = parse_teams_webhook(payload, channel_id="teams-main")

        assert messages[0].metadata["bot_mentioned"] is True

    def test_bot_not_mentioned_in_group(self) -> None:
        """Group message without a @mention of the bot."""
        payload = _group_message_payload(text="Just chatting")
        # Remove entities so there's no mention
        payload["entities"] = []
        messages = parse_teams_webhook(payload, channel_id="teams-main")

        assert len(messages) == 1
        assert messages[0].metadata["bot_mentioned"] is False

    def test_mention_stripping(self) -> None:
        """<at>BotName</at> tags are removed from group messages."""
        payload = _group_message_payload(text="<at>TestBot</at> do something")
        messages = parse_teams_webhook(payload, channel_id="teams-main")

        assert len(messages) == 1
        assert "<at>" not in messages[0].content.body  # type: ignore[union-attr]
        assert messages[0].content.body == "do something"  # type: ignore[union-attr]

    def test_mention_only_message_in_group_ignored(self) -> None:
        """A group message that is ONLY an @mention (no other text) is ignored."""
        payload = _group_message_payload(text="<at>TestBot</at> ")
        messages = parse_teams_webhook(payload, channel_id="teams-main")
        assert messages == []

    def test_personal_message_preserves_at_tags(self) -> None:
        """In personal chats, <at> tags are not stripped (no group stripping)."""
        payload = _personal_message_payload(text="<at>SomeUser</at> hello")
        messages = parse_teams_webhook(payload, channel_id="teams-main")

        assert len(messages) == 1
        # Personal chats do NOT strip <at> tags
        assert "<at>SomeUser</at>" in messages[0].content.body  # type: ignore[union-attr]

    def test_thread_id_from_reply_to_id(self) -> None:
        """replyToId is mapped to InboundMessage.thread_id."""
        payload = _personal_message_payload(replyToId="parent-act-1")
        messages = parse_teams_webhook(payload, channel_id="teams-main")

        assert len(messages) == 1
        assert messages[0].thread_id == "parent-act-1"
        assert messages[0].metadata["reply_to_id"] == "parent-act-1"

    def test_no_reply_to_id(self) -> None:
        """Without replyToId, thread_id is None."""
        payload = _personal_message_payload()
        messages = parse_teams_webhook(payload, channel_id="teams-main")

        assert len(messages) == 1
        assert messages[0].thread_id is None
        assert messages[0].metadata["reply_to_id"] == ""

    def test_empty_reply_to_id(self) -> None:
        """An empty-string replyToId is treated as no thread."""
        payload = _personal_message_payload(replyToId="")
        messages = parse_teams_webhook(payload, channel_id="teams-main")

        assert len(messages) == 1
        assert messages[0].thread_id is None


# ---------------------------------------------------------------------------
# parse_teams_reactions
# ---------------------------------------------------------------------------


class TestParseTeamsReactions:
    def test_reactions_added(self) -> None:
        payload = {
            "type": "messageReaction",
            "from": {"id": "user-1", "name": "Alice"},
            "replyToId": "target-act-1",
            "reactionsAdded": [{"type": "like"}, {"type": "heart"}],
        }
        results = parse_teams_reactions(payload)

        assert len(results) == 2
        assert results[0]["action"] == "add"
        assert results[0]["emoji"] == "like"
        assert results[0]["sender_id"] == "user-1"
        assert results[0]["sender_name"] == "Alice"
        assert results[0]["target_activity_id"] == "target-act-1"
        assert results[1]["emoji"] == "heart"

    def test_reactions_removed(self) -> None:
        payload = {
            "type": "messageReaction",
            "from": {"id": "user-2", "name": "Bob"},
            "replyToId": "target-act-2",
            "reactionsRemoved": [{"type": "laugh"}],
        }
        results = parse_teams_reactions(payload)

        assert len(results) == 1
        assert results[0]["action"] == "remove"
        assert results[0]["emoji"] == "laugh"
        assert results[0]["sender_id"] == "user-2"

    def test_both_added_and_removed(self) -> None:
        payload = {
            "type": "messageReaction",
            "from": {"id": "user-1", "name": "Alice"},
            "replyToId": "target-act-3",
            "reactionsAdded": [{"type": "like"}],
            "reactionsRemoved": [{"type": "heart"}],
        }
        results = parse_teams_reactions(payload)

        assert len(results) == 2
        assert results[0]["action"] == "add"
        assert results[1]["action"] == "remove"

    def test_non_reaction_activity_returns_empty(self) -> None:
        payload = _personal_message_payload()
        results = parse_teams_reactions(payload)
        assert results == []

    def test_empty_reaction_lists(self) -> None:
        payload = {
            "type": "messageReaction",
            "from": {"id": "user-1", "name": "Alice"},
            "replyToId": "target-act-4",
            "reactionsAdded": [],
            "reactionsRemoved": [],
        }
        results = parse_teams_reactions(payload)
        assert results == []


# ---------------------------------------------------------------------------
# InMemoryConversationReferenceStore
# ---------------------------------------------------------------------------


class TestInMemoryConversationReferenceStore:
    async def test_save_and_get(self) -> None:
        store = InMemoryConversationReferenceStore()
        ref = {"conversation": {"id": "conv-1"}, "serviceUrl": "https://example.com"}
        await store.save("conv-1", ref)

        result = await store.get("conv-1")
        assert result == ref

    async def test_get_missing(self) -> None:
        store = InMemoryConversationReferenceStore()
        result = await store.get("nonexistent")
        assert result is None

    async def test_delete(self) -> None:
        store = InMemoryConversationReferenceStore()
        await store.save("conv-1", {"data": "value"})
        await store.delete("conv-1")

        result = await store.get("conv-1")
        assert result is None

    async def test_delete_missing_is_noop(self) -> None:
        store = InMemoryConversationReferenceStore()
        # Should not raise
        await store.delete("nonexistent")

    async def test_list_all(self) -> None:
        store = InMemoryConversationReferenceStore()
        ref_a = {"conversation": {"id": "a"}}
        ref_b = {"conversation": {"id": "b"}}
        await store.save("a", ref_a)
        await store.save("b", ref_b)

        all_refs = await store.list_all()
        assert len(all_refs) == 2
        assert all_refs["a"] == ref_a
        assert all_refs["b"] == ref_b

    async def test_list_all_empty(self) -> None:
        store = InMemoryConversationReferenceStore()
        all_refs = await store.list_all()
        assert all_refs == {}

    async def test_overwrite(self) -> None:
        store = InMemoryConversationReferenceStore()
        await store.save("conv-1", {"version": 1})
        await store.save("conv-1", {"version": 2})

        result = await store.get("conv-1")
        assert result == {"version": 2}

    async def test_list_all_returns_copy(self) -> None:
        """Mutating the returned dict should not affect the store."""
        store = InMemoryConversationReferenceStore()
        await store.save("conv-1", {"data": "original"})

        all_refs = await store.list_all()
        all_refs["conv-1"] = {"data": "tampered"}

        result = await store.get("conv-1")
        assert result == {"data": "original"}


# ---------------------------------------------------------------------------
# MockTeamsProvider
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Microsoft's wire: Entra's token endpoint and a channel's connector, as
# MSAL and botbuilder's connector reach them, through requests
# ---------------------------------------------------------------------------

LOGIN = "https://login.microsoftonline.com"
SERVICE_URL = "https://smba.trafficmanager.net/amer/"


class _Wire:
    """Answers what botbuilder and MSAL ask, and keeps each request."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, str]] = []
        self.created_id: str | None = "a:new-conversation"

    def send(self, request: Any, **kwargs: Any) -> requests.Response:
        """requests' ``HTTPAdapter.send``, every adapter's."""
        body = request.body.decode() if isinstance(request.body, bytes) else request.body
        self.requests.append((request.method, request.url, body or ""))
        response = requests.Response()
        response.status_code = 200
        response.headers["Content-Type"] = "application/json"
        response.url = request.url
        response.request = request
        response._content = json.dumps(self._answer(request.url)).encode()
        return response

    def _answer(self, url: str) -> dict[str, Any]:
        path = urlsplit(url).path
        if url.startswith(LOGIN) and path.endswith("/openid-configuration"):
            tenant = path.split("/")[1]
            return {
                "token_endpoint": f"{LOGIN}/{tenant}/oauth2/v2.0/token",
                "authorization_endpoint": f"{LOGIN}/{tenant}/oauth2/v2.0/authorize",
                "issuer": f"{LOGIN}/{tenant}/v2.0",
            }
        if url.startswith(LOGIN):
            return {"token_type": "Bearer", "expires_in": 3599, "access_token": "bot-token"}
        if path.endswith("/v3/conversations"):
            return {"id": self.created_id, "activityId": "act-0"}
        return {"id": "reply-1"}

    def connector(self) -> list[tuple[str, str, Any]]:
        """The connector's requests: method, unquoted path, JSON body."""
        return [
            (method, unquote(urlsplit(url).path), json.loads(body) if body else None)
            for method, url, body in self.requests
            if not url.startswith(LOGIN)
        ]

    def token_form(self) -> dict[str, str]:
        """The form of the one token request."""
        [body] = [body for method, url, body in self.requests if url.endswith("/token")]
        return dict(parse_qsl(body))


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> _Wire:
    fake = _Wire()
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", fake.send)
    return fake


# The connector's answer to a delete of an activity it no longer holds
# (Microsoft Teams, status codes from bot conversational APIs).
_GONE = (
    404,
    {"error": {"code": "ActivityNotFoundInConversation", "message": "Conversation not found."}},
)
_FORBIDDEN = (403, {"error": {"code": "NotEnoughPermissions", "message": "Forbidden."}})
_DELETED = (200, {})
_TIMED_OUT = "timed out"


class _PoolWire(_Wire):
    """Answers what botbuilder and MSAL ask as :class:`_Wire` does, below
    urllib3's retries: each ``DELETE`` with the next of :attr:`deletes`, an
    answer or a read that times out, which urllib3 then tries again."""

    def __init__(self) -> None:
        super().__init__()
        self.deletes: list[tuple[int, dict[str, Any]] | str] = []

    def make_request(
        self,
        pool: Any,
        conn: Any,
        method: str,
        url: str,
        body: Any = None,
        headers: Any = None,
        retries: Any = None,
        **kwargs: Any,
    ) -> urllib3.HTTPResponse:
        """urllib3's ``HTTPConnectionPool._make_request``, every pool's."""
        full = f"{pool.scheme}://{pool.host}{url}"
        content = body.decode() if isinstance(body, bytes) else body
        self.requests.append((method, full, content or ""))
        status, answer = 200, self._answer(full)
        if method == "DELETE":
            scripted = self.deletes.pop(0)
            if scripted == _TIMED_OUT:
                raise urllib3.exceptions.ReadTimeoutError(pool, url, "Read timed out.")
            status, answer = scripted
        return urllib3.HTTPResponse(
            body=io.BytesIO(json.dumps(answer).encode()),
            headers={"Content-Type": "application/json"},
            status=status,
            preload_content=kwargs.get("preload_content", True),
            request_method=method,
            request_url=url,
            retries=retries,
        )


@pytest.fixture
def pool_wire(monkeypatch: pytest.MonkeyPatch) -> _PoolWire:
    fake = _PoolWire()
    monkeypatch.setattr(
        urllib3.connectionpool.HTTPConnectionPool,
        "_make_request",
        lambda pool, *args, **kwargs: fake.make_request(pool, *args, **kwargs),
    )
    monkeypatch.setattr(urllib3.util.retry.Retry, "sleep", lambda retry, response=None: None)
    return fake


# ---------------------------------------------------------------------------
# BotFrameworkTeamsProvider.create_personal_conversation,
# create_channel_conversation
# ---------------------------------------------------------------------------


class TestCreateConversation:
    """A proactive conversation, made through botbuilder on Microsoft's
    wire: botbuilder 4.17 asks the reference's channel, and gives the new
    conversation's id to the turn it runs, not to its caller."""

    @pytest.fixture
    def provider(self) -> BotFrameworkTeamsProvider:
        return BotFrameworkTeamsProvider(
            TeamsConfig(app_id="bot-app-id", app_password="pw", tenant_id="default-tenant")
        )

    @pytest.mark.parametrize(
        ("tenant_id", "asked_tenant"),
        [(None, "default-tenant"), ("custom-tenant", "custom-tenant")],
    )
    async def test_a_personal_conversation_is_created_and_kept(
        self,
        provider: BotFrameworkTeamsProvider,
        wire: _Wire,
        tenant_id: str | None,
        asked_tenant: str,
    ) -> None:
        conv_id = await provider.create_personal_conversation(
            SERVICE_URL, "29:user-aad-id", tenant_id=tenant_id
        )

        assert conv_id == "a:new-conversation"
        assert wire.connector() == [
            (
                "POST",
                "/amer/v3/conversations",
                {
                    "isGroup": False,
                    "bot": {"id": "bot-app-id"},
                    "members": [{"id": "29:user-aad-id"}],
                    "tenantID": asked_tenant,
                },
            )
        ]
        ref = await provider.conversation_store.get(conv_id)
        assert ref == {
            "bot": {"id": "bot-app-id"},
            "conversation": {"id": "a:new-conversation", "isGroup": False},
            "channelId": "msteams",
            "serviceUrl": SERVICE_URL,
        }

    async def test_a_channel_conversation_is_created_and_kept(
        self, provider: BotFrameworkTeamsProvider, wire: _Wire
    ) -> None:
        conv_id = await provider.create_channel_conversation(SERVICE_URL, "19:chan@thread.tacv2")

        assert conv_id == "a:new-conversation"
        assert wire.connector() == [
            (
                "POST",
                "/amer/v3/conversations",
                {
                    "isGroup": True,
                    "bot": {"id": "bot-app-id"},
                    "activity": {"type": "message", "text": ""},
                    "channelData": {"channel": {"id": "19:chan@thread.tacv2"}},
                    "tenantID": "default-tenant",
                },
            )
        ]
        ref = await provider.conversation_store.get(conv_id)
        assert ref is not None
        assert ref["conversation"] == {"id": "a:new-conversation", "isGroup": True}

    async def test_a_conversation_the_connector_gives_no_id_raises(
        self, provider: BotFrameworkTeamsProvider, wire: _Wire
    ) -> None:
        wire.created_id = None

        with pytest.raises(RuntimeError, match="Failed to create personal conversation"):
            await provider.create_personal_conversation(SERVICE_URL, "29:user-aad-id")
        with pytest.raises(RuntimeError, match="Failed to create conversation in channel"):
            await provider.create_channel_conversation(SERVICE_URL, "19:chan@thread.tacv2")
        assert await provider.conversation_store.list_all() == {}


# ---------------------------------------------------------------------------
# MockTeamsProvider
# ---------------------------------------------------------------------------


class TestMockTeamsProvider:
    async def test_send_records(self) -> None:
        provider = MockTeamsProvider()
        event = make_event(body="Test message")

        await provider.send(event, to="conv-1")

        assert len(provider.sent) == 1
        assert provider.sent[0]["event"] is event
        assert provider.sent[0]["to"] == "conv-1"

    async def test_send_returns_success(self) -> None:
        provider = MockTeamsProvider()
        event = make_event(body="Another message")

        result = await provider.send(event, to="conv-2")

        assert result.success is True
        assert result.provider_message_id is not None
        assert len(result.provider_message_id) > 0

    async def test_send_multiple(self) -> None:
        provider = MockTeamsProvider()
        e1 = make_event(body="first")
        e2 = make_event(body="second")

        await provider.send(e1, to="conv-1")
        await provider.send(e2, to="conv-2")

        assert len(provider.sent) == 2
        assert provider.sent[0]["to"] == "conv-1"
        assert provider.sent[1]["to"] == "conv-2"

    async def test_provider_name(self) -> None:
        provider = MockTeamsProvider()
        assert provider.name == "MockTeamsProvider"


class TestTeamsOutboundDelivery:
    async def test_a_long_text_reaches_teams_within_its_utf16_budget(self) -> None:
        """Teams measures a message in UTF-16, 80 KB recommended: a text the
        kit cuts to the channel's max_length (code points, RFC §6.6) fits it,
        whatever its characters. Each emoji here is four bytes of UTF-16."""
        provider = MockTeamsProvider()
        kit = RoomKit()
        kit.register_channel(WebSocketChannel("app"))
        kit.register_channel(TeamsChannel("teams-main", provider=provider))
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "app")
        await kit.attach_channel("r1", "teams-main", metadata={"teams_conversation_id": "conv-1"})

        content = TextContent(body="\N{GRINNING FACE}" * 20_001)
        await kit.send_event("r1", "app", content, participant_id="u1")
        await kit.close()

        body = provider.sent[0]["event"].content.body
        assert len(body) == 20_000 and body.endswith("...")
        assert len(body.encode("utf-16-le")) <= 80_000


# ---------------------------------------------------------------------------
# BotFrameworkTeamsProvider.send — threading
# ---------------------------------------------------------------------------


class TestBotFrameworkSend:
    """send() on botbuilder and Microsoft's wire: the stored reference's
    conversation receives the message, with the bot's token."""

    @pytest.fixture
    def provider(self) -> BotFrameworkTeamsProvider:
        return BotFrameworkTeamsProvider(TeamsConfig(app_id="bot-app-id", app_password="pw"))

    async def test_a_reply_in_a_thread_answers_the_thread_first_message(
        self, provider: BotFrameworkTeamsProvider, wire: _Wire
    ) -> None:
        await provider.save_conversation_reference(_channel_activity())
        event = make_event(body="threaded reply", channel_data=ChannelData(thread_id="act-root"))

        result = await provider.send(event, to="19:general@thread.tacv2")

        assert (result.success, result.provider_message_id) == (True, "reply-1")
        [(method, path, body)] = wire.connector()
        assert (method, path) == (
            "POST",
            "/emea/v3/conversations/19:general@thread.tacv2/activities/act-root",
        )
        assert (body["replyToId"], body["text"]) == ("act-root", "threaded reply")

    async def test_a_message_without_a_thread_goes_to_the_conversation(
        self, provider: BotFrameworkTeamsProvider, wire: _Wire
    ) -> None:
        await provider.save_conversation_reference(_channel_activity())

        result = await provider.send(make_event(body="hello"), to="19:general@thread.tacv2")

        assert result.success is True
        [(method, path, body)] = wire.connector()
        # botbuilder answers the turn it continues the conversation on, a
        # random id no message of the conversation has.
        continuation = str(uuid.UUID(body["replyToId"]))
        assert (method, path) == (
            "POST",
            f"/emea/v3/conversations/19:general@thread.tacv2/activities/{continuation}",
        )
        assert (body["text"], body["conversation"]["id"]) == ("hello", "19:general@thread.tacv2")

    @pytest.mark.parametrize(
        ("body", "to", "error", "metadata"),
        [
            ("", "19:general@thread.tacv2", "empty_message", {}),
            (
                "hello",
                "19:unknown@thread.tacv2",
                "no_conversation_reference",
                {"conversation_id": "19:unknown@thread.tacv2"},
            ),
        ],
        ids=["no-text", "no-reference"],
    )
    async def test_a_send_no_retry_can_mend_is_refused_final_before_any_request(
        self,
        provider: BotFrameworkTeamsProvider,
        wire: _Wire,
        body: str,
        to: str,
        error: str,
        metadata: dict[str, Any],
    ) -> None:
        """A retry would hold the same nothing, or meet the same unknown
        conversation (RMK-2402)."""
        await provider.save_conversation_reference(_channel_activity())

        result = await provider.send(make_event(body=body), to=to)

        assert (result.success, result.error, result.metadata) == (
            False,
            error,
            {**metadata, "retryable": False},
        )
        assert wire.connector() == []

    @pytest.mark.parametrize("certificate_public", [False, True])
    async def test_certificate_auth_asks_its_token_with_the_public_certificate_given(
        self, wire: _Wire, certificate: tuple[str, str, str], certificate_public: bool
    ) -> None:
        private_key, public, thumbprint = certificate
        provider = BotFrameworkTeamsProvider(
            TeamsConfig(
                app_id="bot-app-id",
                certificate_thumbprint=thumbprint,
                certificate_private_key=private_key,
                certificate_public=public if certificate_public else None,
            )
        )
        await provider.save_conversation_reference(_channel_activity())

        result = await provider.send(make_event(body="hello"), to="19:general@thread.tacv2")

        assert result.success is True
        header = jwt.get_unverified_header(wire.token_form()["client_assertion"])
        body = public.split("-----BEGIN CERTIFICATE-----")[1].split("-----END CERTIFICATE-----")[0]
        assert header.get("x5c") == ([body.strip()] if certificate_public else None)


class TestBotFrameworkChanges:
    """An edit or a delete of an activity the bot sent, by the id Teams gave
    it, through botbuilder on Microsoft's wire (RFC §6.6, Appendix A.6)."""

    CONVERSATION = "19:general@thread.tacv2"
    ACTIVITIES = f"/emea/v3/conversations/{CONVERSATION}/activities"

    @pytest.fixture
    def provider(self) -> BotFrameworkTeamsProvider:
        return BotFrameworkTeamsProvider(TeamsConfig(app_id="bot-app-id", app_password="pw"))

    async def test_a_message_is_updated_then_deleted_by_its_activity_id_through_the_kit(
        self, provider: BotFrameworkTeamsProvider, wire: _Wire
    ) -> None:
        """As an integrator changes a message: the channel declares the
        changes its provider makes, the message's delivery keeps the
        activity's id, and the edit and the delete name it."""
        await provider.save_conversation_reference(_channel_activity())
        channel = TeamsChannel("teams", provider=provider)
        kit = RoomKit()
        kit.register_channel(WebSocketChannel("app"))
        kit.register_channel(channel)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "app")
        await kit.attach_channel(
            "r1", "teams", metadata={channel.recipient_key: self.CONVERSATION}
        )

        hello = await kit.send_event("r1", "app", TextContent(body="Hello"), participant_id="u1")
        edit = EditContent(target_event_id=hello.id, new_content=TextContent(body="Hello, fixed"))
        await kit.send_event("r1", "app", edit, event_type=EventType.EDIT, participant_id="u1")
        delete = DeleteContent(target_event_id=hello.id)
        await kit.send_event("r1", "app", delete, event_type=EventType.DELETE, participant_id="u1")
        stored = await kit.store.get_event(hello.id)
        await kit.close()

        assert stored is not None
        assert stored.delivery_results["teams"]["provider_message_id"] == "reply-1"
        [sent, updated, deleted] = wire.connector()
        assert sent[0] == "POST"
        assert (updated[0], updated[1]) == ("PUT", f"{self.ACTIVITIES}/reply-1")
        assert (updated[2]["id"], updated[2]["text"]) == ("reply-1", "Hello, fixed")
        assert (deleted[0], deleted[1]) == ("DELETE", f"{self.ACTIVITIES}/reply-1")

    async def test_a_delete_removes_every_activity_it_names(
        self, provider: BotFrameworkTeamsProvider, wire: _Wire
    ) -> None:
        await provider.save_conversation_reference(_channel_activity())
        delete = DeleteContent(target_event_id="e1", target_provider_message_ids=["a-1", "a-2"])

        result = await provider.send(
            make_event().model_copy(update={"content": delete}), to=self.CONVERSATION
        )

        assert (result.success, result.provider_message_id) == (True, "a-1")
        assert [(method, path) for method, path, _ in wire.connector()] == [
            ("DELETE", f"{self.ACTIVITIES}/a-1"),
            ("DELETE", f"{self.ACTIVITIES}/a-2"),
        ]

    def _delete(self, *ids: str) -> Any:
        delete = DeleteContent(target_event_id="e1", target_provider_message_ids=list(ids))
        return make_event().model_copy(update={"content": delete})

    def _deletes(self, wire: _Wire) -> list[str]:
        return [path for method, path, _ in wire.connector() if method == "DELETE"]

    @pytest.mark.parametrize(
        ("deletes", "ids", "asked"),
        [
            ([_TIMED_OUT, _GONE], ["a-1"], ["a-1", "a-1"]),
            ([_DELETED, _TIMED_OUT, _GONE], ["a-1", "a-2"], ["a-1", "a-2", "a-2"]),
        ],
        ids=["its-only-activity", "its-second-activity"],
    )
    async def test_a_delete_urllib3_tried_again_after_a_timeout_meets_the_activity_gone(
        self,
        provider: BotFrameworkTeamsProvider,
        pool_wire: _PoolWire,
        deletes: list[Any],
        ids: list[str],
        asked: list[str],
    ) -> None:
        """HITL 27ccc950: botbuilder's client tries a DELETE again after a
        read that timed out, which may have deleted the activity: Teams'
        ActivityNotFoundInConversation is then its success."""
        await provider.save_conversation_reference(_channel_activity())
        pool_wire.deletes = deletes

        result = await provider.send(self._delete(*ids), to=self.CONVERSATION)

        assert (result.success, result.provider_message_id, result.error) == (True, "a-1", None)
        assert self._deletes(pool_wire) == [f"{self.ACTIVITIES}/{activity}" for activity in asked]

    async def test_a_delete_retried_after_every_try_timed_out_meets_the_activity_gone(
        self, provider: BotFrameworkTeamsProvider, pool_wire: _PoolWire
    ) -> None:
        """The delivery's retry of a delete whose every try timed out: Teams'
        ActivityNotFoundInConversation for its first activity is its
        success."""
        await provider.save_conversation_reference(_channel_activity())
        pool_wire.deletes = [_TIMED_OUT] * 4 + [_GONE]
        event = self._delete("a-1")

        first = await provider.send(event, to=self.CONVERSATION)
        retried = await provider.send(event, to=self.CONVERSATION)

        assert first.success is False and "timed out" in (first.error or "")
        assert first.metadata.get("retryable") is not False
        assert (retried.success, retried.provider_message_id) == (True, "a-1")

    async def test_a_retry_reads_its_first_activity_alone_as_already_deleted(
        self, provider: BotFrameworkTeamsProvider, pool_wire: _PoolWire
    ) -> None:
        """Only the first activity's delete can have been made by a try that
        timed out on it: a later activity gone is the refusal it says, final
        once the first counts as deleted."""
        await provider.save_conversation_reference(_channel_activity())
        pool_wire.deletes = [_TIMED_OUT] * 4 + [_GONE, _GONE]
        event = self._delete("a-1", "a-2")

        await provider.send(event, to=self.CONVERSATION)
        retried = await provider.send(event, to=self.CONVERSATION)

        assert (retried.success, retried.error, retried.metadata) == (
            False,
            "(ActivityNotFoundInConversation) Conversation not found.",
            {"retryable": False},
        )

    async def test_a_timeout_in_one_conversation_makes_no_retry_in_another(
        self, provider: BotFrameworkTeamsProvider, pool_wire: _PoolWire
    ) -> None:
        """One provider deletes the same event's activity in two
        conversations: the first's delete times out on every try, and the
        other's first try, which retries nothing, meets the activity gone:
        it is the refusal it says. The first's retry still reads it as
        deleted."""
        other = "19:other@thread.tacv2"
        await provider.save_conversation_reference(_channel_activity())
        elsewhere = _channel_activity()
        elsewhere["conversation"] = {"id": other, "conversationType": "channel"}
        await provider.save_conversation_reference(elsewhere)
        pool_wire.deletes = [_TIMED_OUT] * 4 + [_GONE, _GONE]
        event = self._delete("a-1")

        await provider.send(event, to=self.CONVERSATION)
        in_the_other = await provider.send(event, to=other)
        retried = await provider.send(event, to=self.CONVERSATION)

        assert (in_the_other.success, in_the_other.error) == (
            False,
            "(ActivityNotFoundInConversation) Conversation not found.",
        )
        assert (retried.success, retried.provider_message_id) == (True, "a-1")

    @pytest.mark.parametrize(
        "before",
        [[], [_FORBIDDEN], [_TIMED_OUT, _GONE]],
        ids=["no-try-before", "a-refusal-before", "a-delete-already-made"],
    )
    async def test_the_activity_gone_without_a_timeout_before_is_a_refusal(
        self,
        provider: BotFrameworkTeamsProvider,
        pool_wire: _PoolWire,
        before: list[Any],
    ) -> None:
        """Only after a try that timed out is the activity's absence a delete
        already made: otherwise it is the refusal it says."""
        await provider.save_conversation_reference(_channel_activity())
        pool_wire.deletes = [*before, _GONE]
        event = self._delete("a-1")

        if before:
            await provider.send(event, to=self.CONVERSATION)
        result = await provider.send(event, to=self.CONVERSATION)

        assert (result.success, result.error) == (
            False,
            "(ActivityNotFoundInConversation) Conversation not found.",
        )

    async def test_a_delete_whose_try_timed_out_is_made_once_through_the_kit(
        self, provider: BotFrameworkTeamsProvider, pool_wire: _PoolWire
    ) -> None:
        """End to end: the delete's read times out, botbuilder's client tries
        it again, Teams answers the activity is gone, and the delete's
        delivery succeeds: nothing is recorded as failed."""
        await provider.save_conversation_reference(_channel_activity())
        channel = TeamsChannel("teams", provider=provider)
        kit = RoomKit()
        kit.register_channel(WebSocketChannel("app"))
        kit.register_channel(channel)
        await kit.create_room(room_id="r1")
        await kit.attach_channel("r1", "app")
        await kit.attach_channel(
            "r1", "teams", metadata={channel.recipient_key: self.CONVERSATION}
        )
        pool_wire.deletes = [_TIMED_OUT, _GONE]

        hello = await kit.send_event("r1", "app", TextContent(body="Hello"), participant_id="u1")
        delete = DeleteContent(target_event_id=hello.id)
        deleted = await kit.send_event(
            "r1", "app", delete, event_type=EventType.DELETE, participant_id="u1"
        )
        stored = await kit.store.get_event(deleted.id)
        await kit.close()

        assert self._deletes(pool_wire) == [f"{self.ACTIVITIES}/reply-1"] * 2
        assert stored is not None and stored.delivery_results == {}

    async def test_a_delete_failing_once_one_activity_is_gone_is_final(
        self,
        provider: BotFrameworkTeamsProvider,
        wire: _Wire,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A retry would delete the first activity again."""
        await provider.save_conversation_reference(_channel_activity())
        deleted: list[str] = []

        async def delete_activity(self: TurnContext, activity_id: str) -> None:
            if deleted:
                raise RuntimeError("Not found")
            deleted.append(activity_id)

        monkeypatch.setattr(TurnContext, "delete_activity", delete_activity)
        delete = DeleteContent(target_event_id="e1", target_provider_message_ids=["a-1", "a-2"])

        result = await provider.send(
            make_event().model_copy(update={"content": delete}), to=self.CONVERSATION
        )

        assert (result.success, result.error, result.metadata) == (
            False,
            "Not found",
            {"retryable": False},
        )
        assert deleted == ["a-1"]

    @pytest.mark.parametrize(
        "change",
        [
            EditContent(target_event_id="e1", new_content=TextContent(body="Hi")),
            EditContent(
                target_event_id="e1",
                new_content=TextContent(body="Hi"),
                target_provider_message_ids=["a-1", "a-2"],
            ),
            DeleteContent(target_event_id="e1"),
        ],
        ids=["edit-of-no-id", "edit-of-two", "delete-of-no-id"],
    )
    async def test_a_change_it_cannot_make_is_refused_final_before_any_request(
        self,
        provider: BotFrameworkTeamsProvider,
        wire: _Wire,
        change: EditContent | DeleteContent,
    ) -> None:
        await provider.save_conversation_reference(_channel_activity())

        result = await provider.send(
            make_event().model_copy(update={"content": change}), to=self.CONVERSATION
        )

        assert (result.success, result.error, result.metadata) == (
            False,
            "unsupported_change",
            {"retryable": False},
        )
        assert wire.connector() == []


@pytest.fixture(scope="module")
def certificate() -> tuple[str, str, str]:
    """A bot's certificate: its private key and its public certificate, PEM,
    and its SHA-1 thumbprint."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "bot")])
    now = datetime.now(UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now)
        .not_valid_after(now + timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    private_key = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    public = cert.public_bytes(serialization.Encoding.PEM).decode()
    return private_key, public, cert.fingerprint(hashes.SHA1()).hex().upper()  # nosec B303


# ---------------------------------------------------------------------------
# BotFrameworkTeamsProvider.get_member / list_members — the roster
# ---------------------------------------------------------------------------

CHANNEL_SERVICE_URL = "https://smba.trafficmanager.net/emea/"
# Whom a roster call on _channel_activity() asks: the connector's service
# URL and app id, the team botbuilder reads, the conversation.
WHOM = (CHANNEL_SERVICE_URL, "bot-app-id", "19:team@thread.tacv2", "19:general@thread.tacv2")


def _channel_activity() -> dict[str, Any]:
    """A message in a team's channel, as the request body holds it."""
    return _group_message_payload(
        conversation={"id": "19:general@thread.tacv2", "conversationType": "channel"},
        serviceUrl=CHANNEL_SERVICE_URL,
        channelData={"team": {"id": "19:team@thread.tacv2"}, "tenant": {"id": "tenant-abc"}},
    )


def _account(n: int) -> TeamsChannelAccount:
    return TeamsChannelAccount(
        id=f"29:user-{n}", name=f"User {n}", aad_object_id=f"aad-{n}", user_role="guest"
    )


def _page(continuation: str | None, *numbers: int) -> TeamsPagedMembersResult:
    return TeamsPagedMembersResult(
        continuation_token=continuation, members=[_account(n) for n in numbers]
    )


class TestBotFrameworkRoster:
    """The roster methods take the activity the bot received, and build the
    botbuilder turn TeamsInfo reads from it. They took botbuilder's
    TurnContext, which the caller had only inside process_inbound."""

    @pytest.fixture
    def provider(self) -> BotFrameworkTeamsProvider:
        return BotFrameworkTeamsProvider(TeamsConfig(app_id="bot-app-id", app_password="pw"))

    @staticmethod
    def _asks(turn: TurnContext) -> tuple[str, str, str, str]:
        """What a roster call asks, and of whom: the connector's service
        URL and app id, the team botbuilder reads, the conversation."""
        connector = turn.turn_state[BotAdapter.BOT_CONNECTOR_CLIENT_KEY]
        return (
            connector.config.base_url,
            connector.config.credentials.microsoft_app_id,
            TeamsInfo.get_team_id(turn),
            turn.activity.conversation.id,
        )

    async def test_get_member_asks_the_activity_service_url_with_the_bot_credentials(
        self, provider: BotFrameworkTeamsProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asked: list[tuple[tuple[str, str, str, str], str]] = []

        async def get_member(turn: TurnContext, member_id: str) -> TeamsChannelAccount:
            asked.append((self._asks(turn), member_id))
            return _account(1)

        monkeypatch.setattr(TeamsInfo, "get_member", get_member)

        member = await provider.get_member(_channel_activity(), "29:user-1")

        assert member == TeamsMember(
            teams_user_id="29:user-1",
            aad_object_id="aad-1",
            name="User 1",
            email=None,
            user_principal_name=None,
            # Teams' userRole, not the Bot Framework's role of an account.
            role="guest",
        )
        assert asked == [(WHOM, "29:user-1")]

    async def test_get_member_is_none_when_the_roster_call_fails(
        self, provider: BotFrameworkTeamsProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def get_member(turn: TurnContext, member_id: str) -> TeamsChannelAccount:
            raise ConnectionError("roster unreachable")

        monkeypatch.setattr(TeamsInfo, "get_member", get_member)

        assert await provider.get_member(_channel_activity(), "29:user-1") is None

    async def test_list_members_reads_the_pages_up_to_max_count(
        self, provider: BotFrameworkTeamsProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pages = {
            None: _page("p2", 1, 2),
            "p2": _page("p3", 3, 4),
            "p3": _page(None, 5),
        }
        asked: list[tuple[tuple[str, str, str, str], str | None]] = []

        async def get_paged_members(
            turn: TurnContext, continuation_token: str | None = None
        ) -> TeamsPagedMembersResult:
            asked.append((self._asks(turn), continuation_token))
            return pages[continuation_token]

        monkeypatch.setattr(TeamsInfo, "get_paged_members", get_paged_members)

        every = await provider.list_members(_channel_activity())
        first_three = await provider.list_members(_channel_activity(), max_count=3)

        assert [m.teams_user_id for m in every] == [f"29:user-{n}" for n in range(1, 6)]
        assert [m.teams_user_id for m in first_three] == ["29:user-1", "29:user-2", "29:user-3"]
        assert asked == [(WHOM, None), (WHOM, "p2"), (WHOM, "p3"), (WHOM, None), (WHOM, "p2")]

    async def test_list_members_keeps_the_pages_read_before_a_failure(
        self, provider: BotFrameworkTeamsProvider, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def get_paged_members(
            turn: TurnContext, continuation_token: str | None = None
        ) -> TeamsPagedMembersResult:
            if continuation_token:
                raise ConnectionError("roster unreachable")
            return _page("p2", 1)

        monkeypatch.setattr(TeamsInfo, "get_paged_members", get_paged_members)

        members = await provider.list_members(_channel_activity())

        assert [m.teams_user_id for m in members] == ["29:user-1"]
