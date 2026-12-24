"""Compatibility imports for the smart turn turn stage."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.pipeline.turn.smart_turn import SmartTurnConfig, SmartTurnDetector
except ImportError as exc:
    if exc.name not in {
        "roomkit_providers",
        "roomkit_providers.pipeline",
        "roomkit_providers.pipeline.turn",
        "roomkit_providers.pipeline.turn.smart_turn",
    }:
        raise
    raise ImportError(
        "This stage requires roomkit-providers>=0.14.0. "
        "Run python -m pip install --upgrade 'roomkit-providers>=0.14.0'."
    ) from exc

__all__ = ["SmartTurnConfig", "SmartTurnDetector"]

_deprecate_provider_exports(
    globals(),
    {
        "SmartTurnConfig": "roomkit_providers.pipeline.turn.SmartTurnConfig",
        "SmartTurnDetector": "roomkit_providers.pipeline.turn.SmartTurnDetector",
    },
)
