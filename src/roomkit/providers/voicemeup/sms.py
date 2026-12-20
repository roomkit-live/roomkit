"""Compatibility entry points for VoiceMeUp SMS."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from roomkit.models.delivery import InboundMessage
from roomkit.providers.sms._native import NativeSMSProvider
from roomkit.providers.voicemeup.config import VoiceMeUpConfig

# roomkit-providers 0.2.0 logs the sender or the full split-MMS correlation
# key on this logger. Remove that argument before any handler can see it.
_LEGACY_LOG_MESSAGES = {
    "%s MMS: buffered first part for %s": "%s MMS: buffered first part",
    "%s MMS: merged text + media for %s": "%s MMS: merged text + media",
    "%s MMS timeout: invoking callback for %s": "%s MMS timeout: invoking callback",
    "%s MMS timeout: discarding orphaned text from %s "
    "(set on_timeout via configure_mms to handle this)": (
        "%s MMS timeout: discarding orphaned text "
        "(set on_timeout via configure_mms to handle this)"
    ),
}


def _protect_legacy_mms_logs(record: logging.LogRecord) -> bool:
    if (
        isinstance(record.msg, str)
        and isinstance(record.args, tuple)
        and (safe := _LEGACY_LOG_MESSAGES.get(record.msg))
    ):
        record.msg = safe
        record.args = record.args[:1]
    return True


class VoiceMeUpSMSProvider(NativeSMSProvider):
    """Send SMS and MMS through the optional roomkit-providers package.

    Settings are read at construction. Rebuild after a key rotation.
    """

    def __init__(self, config: VoiceMeUpConfig) -> None:
        self._build("VoiceMeUp", VoiceMeUpConfig, config)
        logging.getLogger(__name__).addFilter(_protect_legacy_mms_logs)

    def configure_mms(
        self,
        *,
        timeout_seconds: float = 5.0,
        on_timeout: Callable[[InboundMessage], Awaitable[None] | None] | None = None,
    ) -> None:
        """Configure the wait and callback for a split MMS missing its second part."""
        self._delegate.configure_mms(timeout_seconds=timeout_seconds, on_timeout=on_timeout)

    def parse_inbound(self, payload: dict[str, Any], channel_id: str) -> InboundMessage | None:
        """Read one webhook, returning None while waiting for the remaining MMS part."""
        return self._delegate.parse_inbound(payload, channel_id)
