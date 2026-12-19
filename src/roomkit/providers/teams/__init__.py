"""Microsoft Teams provider."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit.providers.teams.base import TeamsProvider
from roomkit.providers.teams.conversation_store import (
    ConversationReferenceStore,
    InMemoryConversationReferenceStore,
)
from roomkit.providers.teams.mock import MockTeamsProvider
from roomkit.providers.teams.models import TeamsMember

if TYPE_CHECKING:
    from roomkit.providers.teams.bot_framework import BotFrameworkTeamsProvider
    from roomkit.providers.teams.config import TeamsConfig
    from roomkit.providers.teams.webhook import (
        is_bot_added,
        parse_teams_activity,
        parse_teams_reactions,
        parse_teams_webhook,
    )
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "BotFrameworkTeamsProvider": "roomkit.providers.teams.bot_framework",
            "TeamsConfig": "roomkit.providers.teams.config",
            "is_bot_added": "roomkit.providers.teams.webhook",
            "parse_teams_activity": "roomkit.providers.teams.webhook",
            "parse_teams_reactions": "roomkit.providers.teams.webhook",
            "parse_teams_webhook": "roomkit.providers.teams.webhook",
        },
    )

__all__ = [
    "BotFrameworkTeamsProvider",
    "ConversationReferenceStore",
    "InMemoryConversationReferenceStore",
    "MockTeamsProvider",
    "TeamsConfig",
    "TeamsMember",
    "TeamsProvider",
    "is_bot_added",
    "parse_teams_activity",
    "parse_teams_reactions",
    "parse_teams_webhook",
]
