"""Inbound HTTP webhook parser."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from roomkit.models.delivery import InboundMessage
from roomkit.providers._native_delivery import delivery_module


def parse_http_webhook(
    payload: dict[str, Any],
    channel_id: str,
) -> InboundMessage:
    """Convert a simple JSON body into an InboundMessage.

    Expected payload shape::

        {
            "sender_id": "user-123",
            "body": "Hello!",
            "external_id": "msg-456",   // optional
            "metadata": {}              // optional
        }
    """
    # Leave opaque JSON out of the 0.2.0 wheel's numeric conversion.
    # Indexing sender_id also keeps the SDK's KeyError when it is missing.
    envelope = {"sender_id": payload["sender_id"]}
    for key in ("body", "external_id"):
        if key in payload:
            envelope[key] = payload[key]
    provider = delivery_module("http", "webhook", "HTTP webhook parsing")
    parsed = provider.parse_http_webhook(envelope, channel_id)
    return InboundMessage(
        channel_id=parsed.channel_id,
        sender_id=parsed.sender_id,
        content=parsed.content,
        external_id=parsed.external_id,
        provider_message_id=parsed.provider_message_id,
        idempotency_key=parsed.idempotency_key,
        metadata=deepcopy(payload.get("metadata", {})),
        raw_payload=deepcopy(payload),
    )
