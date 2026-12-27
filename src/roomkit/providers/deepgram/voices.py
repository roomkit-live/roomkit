"""Compatibility imports for the original DeepgramAgent client."""

from roomkit._provider_migration import require_realtime_client as _require_realtime_client

with _require_realtime_client("0.22.0"):
    from roomkit_providers.realtime._compat.deepgram.voices import VOICES

__all__ = ["VOICES"]
