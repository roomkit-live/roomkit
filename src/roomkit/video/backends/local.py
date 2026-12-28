"""Compatibility import for LocalVideoBackend."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_video_provider as _require_video_provider

with _require_video_provider("local-video", minimum="0.25.0"):
    from roomkit_providers.video import LocalVideoBackend

__all__ = ["LocalVideoBackend"]

_deprecate_provider_exports(
    globals(), {"LocalVideoBackend": "roomkit_providers.video.LocalVideoBackend"}
)
