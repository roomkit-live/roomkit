"""Compatibility imports for the original realtime constructor."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_realtime_client as _require_realtime_client

with _require_realtime_client():
    from roomkit_providers.realtime._compat.openai.live import (
        HostedReasoning,
        IntegratorReasoning,
        OpenAILiveProvider,
    )

__all__ = ["OpenAILiveProvider", "HostedReasoning", "IntegratorReasoning"]

_deprecate_provider_exports(
    globals(),
    {
        "OpenAILiveProvider": "roomkit_providers.realtime.openai_live.OpenAILiveProvider",
        "HostedReasoning": "roomkit_providers.realtime.openai_live.HostedReasoning",
        "IntegratorReasoning": "roomkit_providers.realtime.openai_live.IntegratorReasoning",
    },
)
