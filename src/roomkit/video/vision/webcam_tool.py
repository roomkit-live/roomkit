"""Compatibility imports for Python vision tools in roomkit-tools."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.video.vision import _migration

with _migration.require_vision_tools():
    from roomkit_tools.roomkit.vision import (
        DescribeWebcamTool,
        ListWebcamsTool,
        WebcamInfo,
        capture_webcam_frame,
        list_webcams,
        save_frame,
    )

__all__ = [
    "DescribeWebcamTool",
    "ListWebcamsTool",
    "WebcamInfo",
    "capture_webcam_frame",
    "list_webcams",
    "save_frame",
]

_deprecate_provider_exports(globals(), {name: _migration.REPLACEMENTS[name] for name in __all__})
