"""Preserve the original timestamp offsets on old import paths."""

from roomkit._provider_migration import require_vendor_package

with require_vendor_package():
    from roomkit_providers.sms.compat import extract_sinch_meta as extract_sinch_meta
    from roomkit_providers.sms.compat import extract_sms_meta as extract_sms_meta
    from roomkit_providers.sms.compat import extract_telnyx_meta as extract_telnyx_meta
    from roomkit_providers.sms.compat import extract_twilio_meta as extract_twilio_meta
    from roomkit_providers.sms.compat import extract_voicemeup_meta as extract_voicemeup_meta
