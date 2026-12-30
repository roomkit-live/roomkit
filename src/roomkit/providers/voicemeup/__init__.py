"""VoiceMeUp provider."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.voicemeup.config import VoiceMeUpConfig
    from roomkit.providers.voicemeup.sms import VoiceMeUpSMSProvider
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "VoiceMeUpConfig": "roomkit.providers.voicemeup.config",
            "VoiceMeUpSMSProvider": "roomkit.providers.voicemeup.sms",
        },
    )

__all__ = [
    "VoiceMeUpConfig",
    "VoiceMeUpSMSProvider",
]

_deprecate_provider_exports(
    globals(),
    {
        "VoiceMeUpConfig": "roomkit_providers.sms.voicemeup.VoiceMeUpConfig",
        "VoiceMeUpSMSProvider": "roomkit_providers.sms.voicemeup.VoiceMeUpSMS",
    },
)
