"""Compatibility imports for the original realtime constructor."""

from roomkit._provider_migration import require_realtime_client as _require_realtime_client

with _require_realtime_client():
    from roomkit_providers.realtime._compat.openai.realtime_base import (
        OpenAIRealtimeBase,
    )

__all__ = ["OpenAIRealtimeBase"]
