"""Compatibility import for the optional OpenTelemetryProvider integration."""

from __future__ import annotations

try:
    from roomkit_providers.telemetry import OpenTelemetryProvider
except ModuleNotFoundError as exc:
    if exc.name not in {"roomkit_providers", "roomkit_providers.telemetry"}:
        raise
    raise ImportError(
        "OpenTelemetryProvider requires roomkit-providers>=0.7.0. "
        "Install 'roomkit[opentelemetry]' to upgrade."
    ) from exc

__all__ = ["OpenTelemetryProvider"]
