"""Compatibility imports for Python vision tools in roomkit-tools."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.video.vision import _migration

with _migration.require_vision_tools():
    from roomkit_tools.roomkit.vision import ScreenInputTools

__all__ = ["ScreenInputTools"]

_deprecate_provider_exports(globals(), {name: _migration.REPLACEMENTS[name] for name in __all__})
