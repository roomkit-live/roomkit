"""Channel implementations and transport-channel factories."""

from __future__ import annotations

from typing import Any

from roomkit.channels._ai_router import AIRouter as AIRouter
from roomkit.channels._ai_router import FallbackRouter as FallbackRouter
from roomkit.channels._ai_router import RouteReason as RouteReason
from roomkit.channels._ai_router import RouteRequest as RouteRequest
from roomkit.channels._note_blocks import add_turn_note as add_turn_note
from roomkit.channels._tool_search_constants import TOOL_FIND_TOOLS as TOOL_FIND_TOOLS
from roomkit.channels._tool_search_constants import TOOL_LIST_TOOLS as TOOL_LIST_TOOLS
from roomkit.channels._tool_search_constants import (
    TOOL_SEARCH_INFRA_TOOL_NAMES as TOOL_SEARCH_INFRA_TOOL_NAMES,
)
from roomkit.channels._turn_notes import TURN_NOTES_HEADER as TURN_NOTES_HEADER
from roomkit.channels._turn_notes import split_turn_notes as split_turn_notes
from roomkit.channels.acp import ACPChannel as ACPChannel
from roomkit.channels.addressing import Addressing as Addressing
from roomkit.channels.addressing import ChannelAddressing as ChannelAddressing
from roomkit.channels.addressing import addressing_of as addressing_of
from roomkit.channels.ai import AIChannel as AIChannel
from roomkit.channels.cli import CLIChannel as CLIChannel
from roomkit.channels.declared import DeclaredChannel as DeclaredChannel
from roomkit.channels.host import HostChannel as HostChannel
from roomkit.channels.realtime_voice import RealtimeVoiceChannel as RealtimeVoiceChannel
from roomkit.channels.skill_script_tool import RunSkillScriptTool as RunSkillScriptTool
from roomkit.channels.transport import TransportChannel
from roomkit.channels.voice import VoiceChannel as VoiceChannel
from roomkit.channels.websocket import (
    SendFn,
    StreamChunk,
    StreamEnd,
    StreamError,
    StreamMessage,
    StreamSendFn,
    StreamStart,
    WebSocketChannel,
)
from roomkit.models.channel import ChannelCapabilities
from roomkit.models.enums import ChannelMediaType, ChannelType

__all__ = [
    "ACPChannel",
    "AIChannel",
    "AIRouter",
    "Addressing",
    "BuzzChannel",
    "CLIChannel",
    "ChannelAddressing",
    "DeclaredChannel",
    "DiscordChannel",
    "EmailChannel",
    "FallbackRouter",
    "HTTPChannel",
    "HostChannel",
    "IMessageChannel",
    "MessengerChannel",
    "RCSChannel",
    "RealtimeVoiceChannel",
    "RouteReason",
    "RouteRequest",
    "RunSkillScriptTool",
    "SMSChannel",
    "SendFn",
    "StreamChunk",
    "StreamEnd",
    "StreamError",
    "StreamMessage",
    "StreamSendFn",
    "StreamStart",
    "TOOL_FIND_TOOLS",
    "TOOL_LIST_TOOLS",
    "TOOL_SEARCH_INFRA_TOOL_NAMES",
    "TURN_NOTES_HEADER",
    "TeamsChannel",
    "TelegramChannel",
    "TransportChannel",
    "VoiceChannel",
    "WebSocketChannel",
    "WhatsAppChannel",
    "WhatsAppPersonalChannel",
    "add_turn_note",
    "addressing_of",
    "split_turn_notes",
]

# ---------------------------------------------------------------------------
# Capability constants
# ---------------------------------------------------------------------------

# A channel declares supports_edit or supports_delete only when its provider
# sends that change to the platform. None of these constants does: an edit or
# a delete reaches the platform as its text form, a new message (RFC §6.6,
# Appendix A). Telegram, Teams and WhatsApp Personal declare both when their
# provider changes a message by the platform's id (_with_provider_changes).

SMS_CAPABILITIES = ChannelCapabilities(
    media_types=[ChannelMediaType.TEXT, ChannelMediaType.MEDIA],
    max_length=1600,
    supports_read_receipts=True,
    supports_media=True,
    # RFC Appendix A.1: another file is sent as its text form (§6.6).
    supported_media_types=["image/jpeg", "image/png", "image/gif"],
)

EMAIL_CAPABILITIES = ChannelCapabilities(
    media_types=[
        ChannelMediaType.TEXT,
        ChannelMediaType.RICH,
        ChannelMediaType.MEDIA,
    ],
    supports_threading=True,
    supports_rich_text=True,
    supports_media=True,
)

WHATSAPP_CAPABILITIES = ChannelCapabilities(
    media_types=[
        ChannelMediaType.TEXT,
        ChannelMediaType.RICH,
        ChannelMediaType.MEDIA,
        ChannelMediaType.LOCATION,
        ChannelMediaType.TEMPLATE,
    ],
    max_length=4096,
    # WhatsApp Business Platform: a text body of 4096 characters at most, a
    # media's caption of 1024 (RFC §5.8).
    caption_max_length=1024,
    supports_read_receipts=True,
    supports_reactions=True,
    supports_templates=True,
    supports_rich_text=True,
    supports_buttons=True,
    max_buttons=3,
    supports_quick_replies=True,
    supports_media=True,
)

WHATSAPP_PERSONAL_CAPABILITIES = ChannelCapabilities(
    media_types=[
        ChannelMediaType.TEXT,
        ChannelMediaType.RICH,
        ChannelMediaType.MEDIA,
        ChannelMediaType.AUDIO,
        ChannelMediaType.VIDEO,
        ChannelMediaType.LOCATION,
    ],
    max_length=4096,
    supports_read_receipts=True,
    supports_reactions=True,
    supports_media=True,
    supports_audio=True,
    supported_audio_formats=["audio/ogg", "audio/mp4"],
    supports_video=True,
    supported_video_formats=["video/mp4"],
    supports_typing=True,
)

MESSENGER_CAPABILITIES = ChannelCapabilities(
    media_types=[
        ChannelMediaType.TEXT,
        ChannelMediaType.RICH,
        ChannelMediaType.MEDIA,
        ChannelMediaType.TEMPLATE,
    ],
    max_length=2000,
    supports_read_receipts=True,
    supports_buttons=True,
    max_buttons=3,
    supports_quick_replies=True,
    supports_media=True,
)

TELEGRAM_CAPABILITIES = ChannelCapabilities(
    media_types=[
        ChannelMediaType.TEXT,
        ChannelMediaType.RICH,
        ChannelMediaType.MEDIA,
        ChannelMediaType.AUDIO,
        ChannelMediaType.VIDEO,
        ChannelMediaType.LOCATION,
    ],
    max_length=4096,
    # Bot API: a text of 1-4096 characters, a caption of 0-1024 (RFC §5.8).
    caption_max_length=1024,
    # The provider sends a message's buttons as an inline keyboard (RFC §6.3).
    supports_buttons=True,
    # The provider renders a message's formatting in the platform's own, and
    # shows the platform's typing status (RFC Appendix A.13).
    supports_rich_text=True,
    supports_typing=True,
    supports_reactions=True,
    supports_media=True,
)

TEAMS_CAPABILITIES = ChannelCapabilities(
    media_types=[
        ChannelMediaType.TEXT,
        ChannelMediaType.RICH,
    ],
    # Teams measures a message in UTF-16 and refuses one past its budget
    # (80 KB recommended, 413 MessageSizeTooBig), while max_length counts code
    # points (RFC §6.6): at four bytes a code point at most, any text cut to
    # 20,000 fits.
    max_length=20000,
    supports_threading=True,
    supports_reactions=True,
    supports_read_receipts=True,
    supports_rich_text=True,
)

DISCORD_CAPABILITIES = ChannelCapabilities(
    media_types=[
        ChannelMediaType.TEXT,
        ChannelMediaType.RICH,
        ChannelMediaType.MEDIA,
    ],
    max_length=2000,
    supports_threading=True,
    supports_reactions=True,
    supports_rich_text=True,
    supports_media=True,
)

BUZZ_CAPABILITIES = ChannelCapabilities(
    media_types=[ChannelMediaType.TEXT],
    # The relay takes 65,536 bytes of UTF-8 and max_length counts code points
    # (RFC §5.8): at four bytes a code point at most, any text cut to 16,384 fits.
    max_length=16384,
    supports_threading=True,
    supports_reactions=True,
)

HTTP_CAPABILITIES = ChannelCapabilities(
    media_types=[ChannelMediaType.TEXT, ChannelMediaType.RICH],
)

RCS_CAPABILITIES = ChannelCapabilities(
    media_types=[
        ChannelMediaType.TEXT,
        ChannelMediaType.RICH,
        ChannelMediaType.MEDIA,
    ],
    max_length=8000,  # RCS supports longer messages
    supports_read_receipts=True,
    supports_typing=True,
    supports_rich_text=True,
    supports_buttons=True,
    supports_quick_replies=True,
    supports_cards=True,
    supports_media=True,
)

# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------


def _with_provider_changes(
    capabilities: ChannelCapabilities, provider: Any
) -> ChannelCapabilities:
    """*capabilities*, declaring edits and deletes by the platform's id when
    *provider* says it changes a message so (RFC §6.6, Appendix A.4, A.6,
    A.13): a change then reaches it natively with the ids its delivery of
    the message kept, and as its text form without them."""
    if getattr(provider, "changes_by_provider_message_id", False) is not True:
        return capabilities
    return capabilities.model_copy(
        update={
            "supports_edit": True,
            "supports_delete": True,
            "changes_by_provider_message_id": True,
        }
    )


def SMSChannel(
    channel_id: str,
    *,
    provider: Any = None,
    from_number: str | None = None,
    default_country_code: str | None = None,
) -> TransportChannel:
    """Create an SMS transport channel.

    Numbers are compared and stored in E.164; *default_country_code*
    (``"1"``, ``"+44"``) places a national number a provider sends without it.
    """
    return TransportChannel(
        channel_id,
        ChannelType.SMS,
        provider=provider,
        capabilities=SMS_CAPABILITIES,
        country_code=default_country_code,
        defaults={"from_": from_number},
    )


def EmailChannel(
    channel_id: str,
    *,
    provider: Any = None,
    from_address: str | None = None,
) -> TransportChannel:
    """Create an Email transport channel.

    Addresses are compared and stored lower-case, without a display name
    (``Alice <Alice@X.com>`` is ``alice@x.com``).
    """
    return TransportChannel(
        channel_id,
        ChannelType.EMAIL,
        provider=provider,
        capabilities=EMAIL_CAPABILITIES,
        defaults={"from_": from_address, "subject": None},
    )


def WhatsAppChannel(
    channel_id: str,
    *,
    provider: Any = None,
    default_country_code: str | None = None,
) -> TransportChannel:
    """Create a WhatsApp transport channel.

    Numbers are compared and stored in E.164 (see :func:`SMSChannel`).
    """
    return TransportChannel(
        channel_id,
        ChannelType.WHATSAPP,
        provider=provider,
        capabilities=WHATSAPP_CAPABILITIES,
        country_code=default_country_code,
    )


def _personal_capabilities(provider: Any) -> ChannelCapabilities:
    """Use the linked device's text and button capabilities for legacy callers."""
    fallback = _with_provider_changes(WHATSAPP_PERSONAL_CAPABILITIES, provider)
    if not hasattr(type(provider), "channel"):
        return fallback
    try:
        from roomkit.providers.whatsapp import WhatsAppPersonalProvider
    except ModuleNotFoundError as exc:
        if exc.name != "roomkit_providers":
            raise
        return fallback
    if isinstance(provider, WhatsAppPersonalProvider):
        return provider.channel().capabilities()
    return fallback


def WhatsAppPersonalChannel(
    channel_id: str,
    *,
    provider: Any = None,
    default_country_code: str | None = None,
) -> TransportChannel:
    """Create a WhatsApp Personal transport channel.

    Numbers are compared and stored in E.164 (see :func:`SMSChannel`). A
    private chat is its sender's conversation; a group is the group's,
    answered in the group (its JID under ``phone_number``). It takes edits
    and deletes natively, by WhatsApp's ids, when *provider* changes a
    message so (``changes_by_provider_message_id``, RFC §6.6).
    """
    return TransportChannel(
        channel_id,
        ChannelType.WHATSAPP_PERSONAL,
        provider=provider,
        capabilities=_personal_capabilities(provider),
        country_code=default_country_code,
    )


def IMessageChannel(
    channel_id: str,
    *,
    provider: Any = None,
) -> TransportChannel:
    """Create a text transport that replies to the originating iMessage chat.

    Set inbound metadata ``chat_id`` to the provider's conversation ID.
    The author stays in ``sender_id``. To attach an existing conversation,
    set ``imessage_chat_id`` on its channel binding (RFC Appendix A.19).
    """
    return TransportChannel(
        channel_id,
        ChannelType.IMESSAGE,
        provider=provider,
        addressing=ChannelAddressing(
            Addressing.CHAT, recipient_key="imessage_chat_id", chat_key="chat_id"
        ),
    )


def MessengerChannel(
    channel_id: str,
    *,
    provider: Any = None,
) -> TransportChannel:
    """Create a Facebook Messenger transport channel."""
    return TransportChannel(
        channel_id,
        ChannelType.MESSENGER,
        provider=provider,
        capabilities=MESSENGER_CAPABILITIES,
    )


def TelegramChannel(
    channel_id: str,
    *,
    provider: Any = None,
) -> TransportChannel:
    """Create a Telegram Bot transport channel.

    It takes edits and deletes natively, by Telegram's ids, when *provider*
    changes a message so (``changes_by_provider_message_id``, RFC §6.6).
    """
    return TransportChannel(
        channel_id,
        ChannelType.TELEGRAM,
        provider=provider,
        capabilities=_with_provider_changes(TELEGRAM_CAPABILITIES, provider),
    )


def TeamsChannel(
    channel_id: str,
    *,
    provider: Any = None,
) -> TransportChannel:
    """Create a Microsoft Teams transport channel.

    It takes edits and deletes natively, by Teams' activity ids, when
    *provider* changes a message so (``changes_by_provider_message_id``,
    RFC §6.6).
    """
    return TransportChannel(
        channel_id,
        ChannelType.TEAMS,
        provider=provider,
        capabilities=_with_provider_changes(TEAMS_CAPABILITIES, provider),
    )


def DiscordChannel(
    channel_id: str,
    *,
    provider: Any = None,
) -> TransportChannel:
    """Create a Discord bot transport channel.

    The recipient key ``discord_channel_id`` resolves to the target Discord
    channel snowflake at delivery time.
    """
    return TransportChannel(
        channel_id,
        ChannelType.DISCORD,
        provider=provider,
        capabilities=DISCORD_CAPABILITIES,
        addressing=ChannelAddressing(
            Addressing.CHAT, recipient_key="discord_channel_id", chat_key="channel_id"
        ),
    )


def BuzzChannel(
    channel_id: str,
    *,
    provider: Any = None,
) -> TransportChannel:
    """Create a Buzz (Nostr relay) transport channel.

    The recipient key ``buzz_channel_id`` resolves to the target Buzz channel
    UUID at delivery time.
    """
    return TransportChannel(
        channel_id,
        ChannelType.BUZZ,
        provider=provider,
        capabilities=BUZZ_CAPABILITIES,
        addressing=ChannelAddressing(
            Addressing.CHAT, recipient_key="buzz_channel_id", chat_key="buzz_channel_id"
        ),
    )


def HTTPChannel(
    channel_id: str,
    *,
    provider: Any = None,
) -> TransportChannel:
    """Create an HTTP webhook transport channel."""
    return TransportChannel(
        channel_id,
        ChannelType.WEBHOOK,
        provider=provider,
        capabilities=HTTP_CAPABILITIES,
        # A recipient the provider forwards, if the binding names one, which
        # names no conversation: the provider posts to its configured URL,
        # and a room opened for an inbound message replies there.
        addressing=ChannelAddressing(Addressing.AS_WRITTEN, recipient_key="recipient_id"),
        requires_recipient=False,
    )


def RCSChannel(
    channel_id: str,
    *,
    provider: Any = None,
    fallback: bool = True,
    default_country_code: str | None = None,
) -> TransportChannel:
    """Create an RCS (Rich Communication Services) transport channel.

    Args:
        channel_id: Unique identifier for this channel.
        provider: RCS provider instance (e.g., TwilioRCSProvider).
        fallback: If True (default), allow SMS fallback when RCS unavailable.
        default_country_code: Places a national number (E.164, see
            :func:`SMSChannel`).

    Returns:
        A TransportChannel configured for RCS messaging.
    """
    return TransportChannel(
        channel_id,
        ChannelType.RCS,
        provider=provider,
        capabilities=RCS_CAPABILITIES,
        country_code=default_country_code,
        defaults={"fallback": fallback},
    )
