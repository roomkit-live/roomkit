"""SMS providers."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.sms.base import SMSProvider
from roomkit.providers.sms.meta import WebhookMeta, extract_sms_meta
from roomkit.providers.sms.mock import MockSMSProvider
from roomkit.providers.sms.phone import is_valid_phone, normalize_phone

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
