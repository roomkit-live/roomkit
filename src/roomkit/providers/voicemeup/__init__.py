"""VoiceMeUp provider."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.voicemeup.config import VoiceMeUpConfig
from roomkit.providers.voicemeup.sms import VoiceMeUpSMSProvider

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
