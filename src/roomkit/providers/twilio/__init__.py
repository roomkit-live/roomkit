"""Twilio provider."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.twilio.config import TwilioConfig
    from roomkit.providers.twilio.rcs import (
        TwilioRCSConfig,
        TwilioRCSProvider,
        parse_twilio_rcs_webhook,
    )
    from roomkit.providers.twilio.sms import TwilioSMSProvider, parse_twilio_webhook
    from roomkit.providers.twilio.whatsapp import (
        TwilioWhatsAppProvider,
        parse_twilio_whatsapp_webhook,
    )
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "TwilioConfig": "roomkit.providers.twilio.config",
            "TwilioRCSConfig": "roomkit.providers.twilio.rcs",
            "TwilioRCSProvider": "roomkit.providers.twilio.rcs",
            "TwilioSMSProvider": "roomkit.providers.twilio.sms",
            "TwilioWhatsAppProvider": "roomkit.providers.twilio.whatsapp",
            "parse_twilio_rcs_webhook": "roomkit.providers.twilio.rcs",
            "parse_twilio_webhook": "roomkit.providers.twilio.sms",
            "parse_twilio_whatsapp_webhook": "roomkit.providers.twilio.whatsapp",
        },
    )

__all__ = [
    "TwilioConfig",
    "TwilioSMSProvider",
    "parse_twilio_webhook",
    "TwilioRCSConfig",
    "TwilioRCSProvider",
    "parse_twilio_rcs_webhook",
    "TwilioWhatsAppProvider",
    "parse_twilio_whatsapp_webhook",
]

_deprecate_provider_exports(
    globals(),
    {
        "TwilioConfig": "roomkit_providers.sms.twilio.TwilioConfig",
        "TwilioRCSConfig": "roomkit_providers.rcs.twilio.TwilioRCSConfig",
        "TwilioRCSProvider": "roomkit_providers.rcs.twilio.TwilioRCS",
        "TwilioSMSProvider": "roomkit_providers.sms.twilio.TwilioSMS",
        "TwilioWhatsAppProvider": "roomkit_providers.whatsapp.twilio.TwilioWhatsApp",
        "parse_twilio_rcs_webhook": "roomkit_providers.rcs.twilio.parse_twilio_rcs_webhook",
        "parse_twilio_webhook": "roomkit_providers.sms.twilio.parse_twilio_webhook",
        "parse_twilio_whatsapp_webhook": (
            "roomkit_providers.whatsapp.twilio.parse_twilio_whatsapp_webhook"
        ),
    },
)
