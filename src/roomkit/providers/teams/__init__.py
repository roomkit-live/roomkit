"""Microsoft Teams provider."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.teams.base import TeamsProvider
from roomkit.providers.teams.mock import MockTeamsProvider

if TYPE_CHECKING:
    from roomkit.providers.teams.bot_framework import BotFrameworkTeamsProvider
    from roomkit.providers.teams.config import TeamsConfig
    from roomkit.providers.teams.conversation_store import (
        ConversationReferenceStore,
        InMemoryConversationReferenceStore,
    )
    from roomkit.providers.teams.models import TeamsMember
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
            "ConversationReferenceStore": "roomkit.providers.teams.conversation_store",
            "InMemoryConversationReferenceStore": "roomkit.providers.teams.conversation_store",
            "TeamsMember": "roomkit.providers.teams.models",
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

_deprecate_provider_exports(
    globals(),
    {
        "BotFrameworkTeamsProvider": "roomkit_providers.teams.botframework.BotFrameworkTeams",
        "ConversationReferenceStore": "roomkit_providers.teams.ConversationReferenceStore",
        "InMemoryConversationReferenceStore": (
            "roomkit_providers.teams.InMemoryConversationReferenceStore"
        ),
        "TeamsMember": "roomkit_providers.teams.TeamsMember",
        "TeamsConfig": "roomkit_providers.teams.botframework.TeamsConfig",
        "is_bot_added": "roomkit_providers.teams.botframework.is_bot_added",
        "parse_teams_activity": "roomkit_providers.teams.botframework.parse_teams_activity",
        "parse_teams_reactions": "roomkit_providers.teams.botframework.parse_teams_reactions",
        "parse_teams_webhook": "roomkit_providers.teams.botframework.parse_teams_webhook",
    },
)
