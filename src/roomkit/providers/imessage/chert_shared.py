"""Chert trial and Shared one-to-one iMessage via the project API."""

from __future__ import annotations

import re
from uuid import UUID

import httpx2
from pydantic import BaseModel, Field, SecretStr, field_validator

from roomkit.models.delivery import InboundMessage, ProviderResult
from roomkit.models.event import RoomEvent, TextContent
from roomkit.providers._url_refusal import masking_url_refusal
from roomkit.providers.imessage.base import IMessageProvider
from roomkit.providers.imessage.chert import _failure, _key, _object, _post, _string
from roomkit.providers.utils import KEEP_SECRETS_OUT_OF_ERRORS, http_timeout

_MESSAGES = "https://app.chert.dev/api/v1/shared-messages"


class ChertSharedConfig(BaseModel):
    """Bind one project line to a roster of verified phones keyed by opaque contact IDs.

    Include every phone on the line. The API does not distinguish two numbers
    with the same final four digits. A suffix is never proof of identity.
    """

    model_config = KEEP_SECRETS_OUT_OF_ERRORS
    project_id: UUID
    line_id: UUID
    api_key: SecretStr
    contacts: dict[str, SecretStr] = Field(min_length=1, repr=False)
    timeout: float = Field(default=30, gt=0)
    connect_timeout: float = Field(default=5, gt=0)

    @field_validator("api_key")
    @classmethod
    def _project_key(cls, value: SecretStr) -> SecretStr:
        if not re.fullmatch(r"ftk_[!-~]+", value.get_secret_value()):
            raise ValueError("Expected a Chert project API key")
        return value

    @field_validator("contacts")
    @classmethod
    def _unique(cls, contacts: dict[str, SecretStr]) -> dict[str, SecretStr]:
        suffixes = set()
        for name, phone in contacts.items():
            value = phone.get_secret_value()
            if not name.strip() or not re.fullmatch(r"\+[1-9][0-9]{6,14}", value):
                raise ValueError("Expected a contact ID and a verified E.164 number")
            if value[-4:] in suffixes:
                raise ValueError("Ambiguous masked phone numbers")
            suffixes.add(value[-4:])
        return contacts


class ChertSharedIMessageProvider(IMessageProvider):
    """One-to-one text for a known roster on a trial or Shared line."""

    def __init__(self, config: ChertSharedConfig) -> None:
        self._config = config.model_copy(deep=True)
        self._contacts = {
            number.get_secret_value()[-4:]: alias for alias, number in config.contacts.items()
        }
        self._client = masking_url_refusal(
            lambda: httpx2.AsyncClient(timeout=http_timeout(config))
        )

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": "Bearer " + self._config.api_key.get_secret_value(),
            "X-Chert-Project-Id": str(self._config.project_id),
        }

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        """Send only to a configured verified contact on this line."""
        recipient = self._config.contacts.get(to)
        if not recipient:
            return _failure("unknown_contact")
        if not isinstance(event.content, TextContent) or not event.content.body.strip():
            return _failure("text_required")
        if len(event.content.body) > 4000:
            return _failure("text_too_long")
        body = {
            "line_id": str(self._config.line_id),
            "recipient": recipient.get_secret_value(),
            "text": event.content.body,
        }
        headers = {
            **self._headers(),
            "Idempotency-Key": _key(event, f"{self._config.line_id}/{to}"),
        }
        return await _post(self._client, _MESSAGES, body, headers)

    async def inbox(self, *, channel_id: str) -> list[InboundMessage]:
        """Read the newest 50 project messages, returning matching inbound texts oldest first.

        No cursor is available. Process the stable message IDs through RoomKit's
        idempotent inbound pipeline. Ignore historical IDs when starting a new bot.
        """
        response = await self._client.get(_MESSAGES, headers=self._headers())
        response.raise_for_status()
        items = _object(_object(response.json()).get("data")).get("items")
        if not isinstance(items, list):
            raise ValueError("Invalid Chert Shared inbox")
        messages = []
        for entry in reversed(items):
            item = _object(entry)
            if item.get("direction") != "inbound" or item.get("line_id") != str(
                self._config.line_id
            ):
                continue
            message_id = _string(item.get("id"))
            text = _string(item.get("text"))
            mask = re.search(r"(?<![0-9])([0-9]{4})$", _string(item.get("masked_recipient")))
            alias = self._contacts.get(mask[1]) if mask else None
            if not alias or not message_id or not text:
                continue
            messages.append(
                InboundMessage(
                    channel_id=channel_id,
                    sender_id=alias,
                    content=TextContent(body=text),
                    external_id=message_id,
                    provider_message_id=message_id,
                    idempotency_key=message_id,
                    metadata={"chat_id": alias},
                    raw_payload=item,
                )
            )
        return messages

    async def close(self) -> None:
        await self._client.aclose()
