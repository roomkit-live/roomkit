"""Compatibility imports for Python vision tools in roomkit-tools."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.video.vision import _migration

with _migration.require_vision_tools():
    from roomkit_tools.roomkit.vision import (
        DescribeScreenTool,
        capture_screen_frame,
    )

__all__ = ["DescribeScreenTool", "capture_screen_frame"]

_deprecate_provider_exports(globals(), {name: _migration.REPLACEMENTS[name] for name in __all__})
