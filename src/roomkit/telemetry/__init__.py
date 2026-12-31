"""Telemetry provider system for RoomKit."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.telemetry.base import Attr, Span, SpanKind, TelemetryProvider
from roomkit.telemetry.config import TelemetryConfig
from roomkit.telemetry.console import ConsoleTelemetryProvider
from roomkit.telemetry.context import get_current_span, get_current_telemetry_ctx
from roomkit.telemetry.mock import MockTelemetryProvider
from roomkit.telemetry.noop import NoopTelemetryProvider
from roomkit.telemetry.redaction import log_content, redact

if TYPE_CHECKING:
    from roomkit.telemetry.opentelemetry import OpenTelemetryProvider
    from roomkit.telemetry.pyroscope import PyroscopeProfiler
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "OpenTelemetryProvider": "roomkit.telemetry.opentelemetry",
            "PyroscopeProfiler": "roomkit.telemetry.pyroscope",
        },
    )

__all__ = [
    "Attr",
    "ConsoleTelemetryProvider",
    "MockTelemetryProvider",
    "NoopTelemetryProvider",
    "OpenTelemetryProvider",
    "PyroscopeProfiler",
    "Span",
    "SpanKind",
    "TelemetryConfig",
    "TelemetryProvider",
    "get_current_span",
    "get_current_telemetry_ctx",
    "log_content",
    "redact",
]

_deprecate_provider_exports(
    globals(),
    {
        "OpenTelemetryProvider": "roomkit_providers.telemetry.OpenTelemetryProvider",
        "PyroscopeProfiler": "roomkit_providers.telemetry.PyroscopeProfiler",
    },
)
