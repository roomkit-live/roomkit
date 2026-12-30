"""SMS providers."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.sms.base import SMSProvider
from roomkit.providers.sms.meta import WebhookMeta
from roomkit.providers.sms.mock import MockSMSProvider
from roomkit.providers.sms.phone import is_valid_phone, normalize_phone

if TYPE_CHECKING:
    from roomkit_providers.sms.compat import extract_sms_meta
else:
    __getattr__ = lazy_exports(__name__, {"extract_sms_meta": "roomkit.providers.sms._compat"})

__all__ = [
    "MockSMSProvider",
    "SMSProvider",
    "WebhookMeta",
    "extract_sms_meta",
    "is_valid_phone",
    "normalize_phone",
]

_deprecate_provider_exports(
    globals(), {"extract_sms_meta": "roomkit_providers.sms.extract_sms_meta"}
)
