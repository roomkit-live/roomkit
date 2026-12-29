"""RoomKit discussion controls and deprecated terminal provider imports."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit._provider_migration import require_console_provider
from roomkit.console._discussion import DiscussionConsole
from roomkit.console._discussion_view import AgentCard

_PROVIDER_NAMES = ("Choice", "RoomKitConsole", "terminal_input", "terminal_select")

if TYPE_CHECKING:
    from roomkit_providers.console import Choice, RoomKitConsole, terminal_input, terminal_select
else:

    def __getattr__(name: str) -> object:
        if name not in _PROVIDER_NAMES:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        with require_console_provider():
            from roomkit_providers import console

            return getattr(console, name)


_deprecate_provider_exports(
    globals(), {name: f"roomkit_providers.console.{name}" for name in _PROVIDER_NAMES}
)


__all__ = [
    "AgentCard",
    "Choice",
    "DiscussionConsole",
    "RoomKitConsole",
    "terminal_input",
    "terminal_select",
]
