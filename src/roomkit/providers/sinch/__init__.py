"""Sinch provider."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.sinch.config import SinchConfig
    from roomkit.providers.sinch.sms import SinchSMSProvider, parse_sinch_webhook
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "SinchConfig": "roomkit.providers.sinch.config",
            "SinchSMSProvider": "roomkit.providers.sinch.sms",
            "parse_sinch_webhook": "roomkit.providers.sinch.sms",
        },
    )

__all__ = ["SinchConfig", "SinchSMSProvider", "parse_sinch_webhook"]

_deprecate_provider_exports(
    globals(),
    {
        "SinchConfig": "roomkit_providers.sms.sinch.SinchConfig",
        "SinchSMSProvider": "roomkit_providers.sms.sinch.SinchSMS",
        "parse_sinch_webhook": "roomkit_providers.sms.sinch.parse_sinch_webhook",
    },
)
