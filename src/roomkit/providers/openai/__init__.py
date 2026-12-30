"""OpenAI provider."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.openai.ai import OpenAIAIProvider
    from roomkit.providers.openai.config import OpenAIConfig, OpenAIImageConfig
    from roomkit.providers.openai.image import OpenAIImageProvider
    from roomkit.providers.openai.live import OpenAILiveProvider
    from roomkit.providers.openai.live_config import HostedReasoning, IntegratorReasoning
    from roomkit.providers.openai.live_policy import LiveDelegationPolicy
    from roomkit.providers.openai.realtime import OpenAIRealtimeProvider
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "HostedReasoning": "roomkit.providers.openai.live_config",
            "IntegratorReasoning": "roomkit.providers.openai.live_config",
            "LiveDelegationPolicy": "roomkit.providers.openai.live_policy",
            "OpenAIAIProvider": "roomkit.providers.openai.ai",
            "OpenAIConfig": "roomkit.providers.openai.config",
            "OpenAIImageConfig": "roomkit.providers.openai.config",
            "OpenAIImageProvider": "roomkit.providers.openai.image",
            "OpenAILiveProvider": "roomkit.providers.openai.live",
            "OpenAIRealtimeProvider": "roomkit.providers.openai.realtime",
        },
    )


__all__ = [
    "HostedReasoning",
    "IntegratorReasoning",
    "LiveDelegationPolicy",
    "OpenAIAIProvider",
    "OpenAIConfig",
    "OpenAIImageConfig",
    "OpenAIImageProvider",
    "OpenAILiveProvider",
    "OpenAIRealtimeProvider",
]

_deprecate_provider_exports(
    globals(),
    {
        "OpenAILiveProvider": "roomkit_providers.realtime.openai_live.OpenAILiveProvider",
        "HostedReasoning": "roomkit_providers.realtime.openai_live.HostedReasoning",
        "IntegratorReasoning": "roomkit_providers.realtime.openai_live.IntegratorReasoning",
        "LiveDelegationPolicy": "roomkit_providers.realtime.openai_live.LiveDelegationPolicy",
        "OpenAIRealtimeProvider": "roomkit_providers.realtime.openai.OpenAIRealtimeProvider",
        "OpenAIAIProvider": "roomkit_providers.llm.openai.OpenAI",
        "OpenAIConfig": "roomkit_providers.llm.openai.OpenAIConfig",
        "OpenAIImageConfig": "roomkit_providers.image.openai.OpenAIImageConfig",
        "OpenAIImageProvider": "roomkit_providers.image.openai.OpenAIImage",
    },
)
