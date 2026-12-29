"""Apply CLI routing and command policy to submissions from the interactive shell."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from roomkit_providers.console._shell import QueuedCommand, run_shell

from roomkit.channels.cli import (
    AddressFactory,
    CLIChannel,
    CommandHandler,
    StatusFactory,
    VisibilityFactory,
    _terminal_text,
    match_command,
    resolve_address,
    resolve_visibility,
)
from roomkit.models.delivery import InboundMessage
from roomkit.models.enums import Visibility
from roomkit.models.event import EventContent, TextContent

if TYPE_CHECKING:
    from roomkit_providers.console._activity import ActivityTracker
    from roomkit_providers.console._chat import ConsoleBannerData

    from roomkit.core.framework import RoomKit

logger = logging.getLogger("roomkit.console.shell")


async def run_console_shell(
    channel: CLIChannel,
    kit: RoomKit,
    room_id: str,
    *,
    sender_id: str,
    banner: ConsoleBannerData,
    content_factory: Callable[[str], EventContent | None] | None = None,
    commands: Mapping[str, CommandHandler] | None = None,
    addressed_to: AddressFactory | None = None,
    visibility: VisibilityFactory | None = None,
    status_extra: StatusFactory | None = None,
    input: Any = None,
    output: Any = None,
) -> None:
    """Connect a pinned terminal to the selected room for the lifetime of this loop."""

    def prepare(line: str) -> InboundMessage | QueuedCommand | None:
        match = match_command(commands, line)
        try:
            scope = resolve_visibility(visibility, line)
        except ValueError as exc:
            # Command arguments can contain credentials.
            detail = "invalid visibility" if match else _terminal_text(str(exc))
            logger.warning("Line not sent, its visibility is invalid: %s", detail)
            return None
        if match is not None:
            return QueuedCommand(*match)
        content = content_factory(line) if content_factory else TextContent(body=line)
        if content is None:
            return None
        return InboundMessage(
            channel_id=channel.channel_id,
            sender_id=sender_id,
            content=content,
            addressed_to=resolve_address(addressed_to, line),
            visibility=scope or Visibility.ALL,
            response_visibility=scope,
        )

    def mounted(tracker: ActivityTracker, width: int | None) -> None:
        channel._pinned_shell_active = True
        channel._shell_width = width
        channel._activity = tracker

    try:
        await run_shell(
            kit,
            room_id,
            prompt=channel._prompt,
            use_color=channel._use_color,
            banner=banner,
            prepare=prepare,
            mounted=mounted,
            status_extra=status_extra,
            input=input,
            output=output,
        )
    finally:
        channel._pinned_shell_active = False
        channel._activity = None
        channel._shell_width = None
