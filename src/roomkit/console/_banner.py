"""Resolve the selected room's bindings and discussion handles for the shell."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit_providers.console._chat import BannerChannel, BannerModel, ConsoleBannerData

from roomkit._text import identifier
from roomkit._version import __version__
from roomkit.channels._discussion_turn import discussion_handles
from roomkit.models.enums import ChannelCategory

if TYPE_CHECKING:
    from roomkit.core.framework import RoomKit


async def collect_banner_data(kit: RoomKit, room_id: str) -> ConsoleBannerData:
    """Gather banner facts from the framework — no rendering.

    Model detection is duck-typed: any intelligence-bound channel exposing a
    ``provider`` with a ``model_name`` contributes a model line. Channels
    whose provider lacks one (e.g. ACP agents) still appear in the channel
    list.
    """
    data = ConsoleBannerData(version=__version__, room_id=room_id)
    room = await kit.store.get_room(room_id)
    handles = discussion_handles(room.metadata if room is not None else None)
    bindings = await kit.list_bindings(room_id)
    for binding in bindings:
        raw = handles.get(binding.channel_id)
        handle = identifier(raw, "agent") if raw else None
        data.channels.append(
            BannerChannel(
                channel_id=binding.channel_id,
                channel_type=str(binding.channel_type.value),
                category=str(binding.category.value),
                handle=handle,
            )
        )
        if binding.category != ChannelCategory.INTELLIGENCE:
            continue
        channel = kit.channels.get(binding.channel_id)
        if channel is None:
            continue
        try:
            provider = getattr(channel, "provider", None)
            model = getattr(provider, "model_name", None)
            label = getattr(channel, "provider_name", None)
            if label is None and provider is not None:
                label = type(provider).__name__
        except Exception:  # a provider property is free to raise — banner must not
            provider, model, label = None, None, None
        if model is not None or label is not None:
            data.models.append(
                BannerModel(
                    channel_id=binding.channel_id, model=model, provider=label, handle=handle
                )
            )
    return data
