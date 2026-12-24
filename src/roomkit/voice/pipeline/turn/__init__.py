"""Turn detection providers."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.voice.pipeline.turn.base import (
    TurnContext,
    TurnDecision,
    TurnDetector,
    TurnEntry,
)
from roomkit.voice.pipeline.turn.mock import MockTurnDetector

if TYPE_CHECKING:
    from roomkit.voice.pipeline.turn.smart_turn import SmartTurnConfig, SmartTurnDetector
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "SmartTurnConfig": "roomkit.voice.pipeline.turn.smart_turn",
            "SmartTurnDetector": "roomkit.voice.pipeline.turn.smart_turn",
        },
    )

__all__ = [
    "MockTurnDetector",
    "SmartTurnConfig",
    "SmartTurnDetector",
    "TurnContext",
    "TurnDecision",
    "TurnDetector",
    "TurnEntry",
]

_deprecate_provider_exports(
    globals(),
    {
        "SmartTurnConfig": "roomkit_providers.pipeline.turn.SmartTurnConfig",
        "SmartTurnDetector": "roomkit_providers.pipeline.turn.SmartTurnDetector",
    },
)
