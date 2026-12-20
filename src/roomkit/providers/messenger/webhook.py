"""Compatibility entry point for Facebook Messenger webhooks."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from roomkit.models.delivery import InboundMessage
from roomkit.providers._native_delivery import delivery_module


def parse_messenger_webhook(
    payload: dict[str, Any],
    channel_id: str,
) -> list[InboundMessage]:
    """Read a verified batch in order, skipping receipts and other non-text events.

    Verify the raw body with FacebookMessengerProvider.verify_signature first.
    """
    module = delivery_module("messenger", "facebook", "Facebook Messenger")
    messages = module.parse_messenger_webhook(payload, channel_id)
    # The published 0.2.0 reader rounds integers beyond the native JSON range.
    # Pair each validated text event with its original by order, even without a mid.
    originals = (
        event
        for entry in payload.get("entry", [])
        for event in entry.get("messaging", [])
        if isinstance(event.get("message"), dict) and "text" in event["message"]
    )
    return [
        message.model_copy(
            update={
                "raw_payload": deepcopy(original),
                "metadata": {
                    **message.metadata,
                    "timestamp": deepcopy(original.get("timestamp", 0)),
                    "recipient_id": deepcopy(original.get("recipient", {}).get("id", "")),
                },
            }
        )
        for message, original in zip(messages, originals, strict=True)
    ]
