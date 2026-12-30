"""Compatibility constructor for the native Teams connector."""

from roomkit._provider_migration import require_vendor_package
from roomkit.providers._native_config import provider_config
from roomkit.providers.teams.config import TeamsConfig
from roomkit.providers.teams.conversation_store import ConversationReferenceStore

with require_vendor_package():
    from roomkit_providers.teams.botframework import BotFrameworkTeams


class BotFrameworkTeamsProvider(BotFrameworkTeams):
    """Keep accepting applications' extended SDK settings."""

    def __init__(
        self,
        config: TeamsConfig,
        *,
        conversation_store: ConversationReferenceStore | None = None,
    ) -> None:
        super().__init__(
            provider_config(TeamsConfig, config), conversation_store=conversation_store
        )
