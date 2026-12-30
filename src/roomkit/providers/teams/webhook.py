"""Compatibility exports for roomkit-providers."""

from roomkit._provider_migration import require_vendor_package

with require_vendor_package():
    from roomkit_providers.teams.botframework import is_bot_added as is_bot_added
    from roomkit_providers.teams.botframework import parse_teams_activity as parse_teams_activity
    from roomkit_providers.teams.botframework import parse_teams_reactions as parse_teams_reactions
    from roomkit_providers.teams.botframework import parse_teams_webhook as parse_teams_webhook
