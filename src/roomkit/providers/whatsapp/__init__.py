"""WhatsApp provider abstractions and mock implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit.providers.whatsapp.base import WhatsAppProvider
from roomkit.providers.whatsapp.mock import MockWhatsAppProvider

if TYPE_CHECKING:
    from roomkit_providers.whatsapp.personal import WhatsAppPersonalProvider
else:
    __getattr__ = lazy_exports(
        __name__, {"WhatsAppPersonalProvider": "roomkit_providers.whatsapp.personal"}
    )

__all__ = [
    "MockWhatsAppProvider",
    "WhatsAppPersonalProvider",
    "WhatsAppProvider",
]
