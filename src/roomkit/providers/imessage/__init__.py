"""Providers for chat-addressed iMessage delivery."""

from __future__ import annotations

from roomkit.providers.imessage.base import IMessageProvider
from roomkit.providers.imessage.mock import MockIMessageProvider

__all__ = [
    "IMessageProvider",
    "MockIMessageProvider",
]
