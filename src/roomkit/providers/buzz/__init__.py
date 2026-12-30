"""Buzz (Nostr relay) provider."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.buzz.base import BuzzRelayProvider
from roomkit.providers.buzz.mock import MockBuzzProvider

if TYPE_CHECKING:
    from roomkit_providers.buzz.relay import Buzz as BuzzProvider

    from roomkit.providers.buzz.agent import BuzzAgent, BuzzAgentStopCause
    from roomkit.providers.buzz.config import BuzzConfig
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "BuzzAgent": "roomkit.providers.buzz.agent",
            "BuzzAgentStopCause": "roomkit.providers.buzz.agent",
            "BuzzConfig": "roomkit.providers.buzz.config",
            "BuzzProvider": "roomkit_providers.buzz.relay:Buzz",
        },
    )

__all__ = [
    "BuzzAgent",
    "BuzzAgentStopCause",
    "BuzzConfig",
    "BuzzProvider",
    "BuzzRelayProvider",
    "MockBuzzProvider",
]

_deprecate_provider_exports(
    globals(),
    {
        "BuzzAgent": "roomkit_providers.buzz.agent.BuzzAgent",
        "BuzzAgentStopCause": "roomkit_providers.buzz.agent.BuzzAgentStopCause",
        "BuzzConfig": "roomkit_providers.buzz.relay.BuzzConfig",
        "BuzzProvider": "roomkit_providers.buzz.relay.Buzz",
    },
)
