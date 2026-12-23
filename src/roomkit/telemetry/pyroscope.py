"""Compatibility import for the optional PyroscopeProfiler integration."""

from __future__ import annotations

try:
    from roomkit_providers.telemetry import PyroscopeProfiler
except ModuleNotFoundError as exc:
    if exc.name not in {"roomkit_providers", "roomkit_providers.telemetry"}:
        raise
    raise ImportError(
        "PyroscopeProfiler requires roomkit-providers>=0.7.0. "
        "Install 'roomkit[pyroscope]' to upgrade."
    ) from exc

__all__ = ["PyroscopeProfiler"]
