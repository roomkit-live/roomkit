"""Sinch provider."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.sinch.config import SinchConfig
from roomkit.providers.sinch.sms import SinchSMSProvider, parse_sinch_webhook

__all__ = ["SinchConfig", "SinchSMSProvider", "parse_sinch_webhook"]

_deprecate_provider_exports(
    globals(),
    {
        "SinchConfig": "roomkit_providers.sms.sinch.SinchConfig",
        "SinchSMSProvider": "roomkit_providers.sms.sinch.SinchSMS",
        "parse_sinch_webhook": "roomkit_providers.sms.sinch.parse_sinch_webhook",
    },
)
