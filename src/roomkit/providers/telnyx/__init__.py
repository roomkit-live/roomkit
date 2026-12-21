"""Telnyx provider."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.telnyx.config import TelnyxConfig
from roomkit.providers.telnyx.rcs import (
    TelnyxRCSConfig,
    TelnyxRCSProvider,
    parse_telnyx_rcs_webhook,
)
from roomkit.providers.telnyx.sms import (
    TelnyxSMSProvider,
    parse_telnyx_webhook,
)

__all__ = [
    "TelnyxConfig",
    "TelnyxRCSConfig",
    "TelnyxRCSProvider",
    "TelnyxSMSProvider",
    "parse_telnyx_rcs_webhook",
    "parse_telnyx_webhook",
]

_deprecate_provider_exports(
    globals(),
    {
        "TelnyxConfig": "roomkit_providers.sms.telnyx.TelnyxConfig",
        "TelnyxRCSConfig": "roomkit_providers.rcs.telnyx.TelnyxRCSConfig",
        "TelnyxRCSProvider": "roomkit_providers.rcs.telnyx.TelnyxRCS",
        "TelnyxSMSProvider": "roomkit_providers.sms.telnyx.TelnyxSMS",
        "parse_telnyx_rcs_webhook": "roomkit_providers.rcs.telnyx.parse_telnyx_rcs_webhook",
        "parse_telnyx_webhook": "roomkit_providers.sms.telnyx.parse_telnyx_webhook",
    },
)
