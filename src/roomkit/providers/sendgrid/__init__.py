"""SendGrid provider."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.sendgrid.config import SendGridConfig
from roomkit.providers.sendgrid.email import SendGridProvider

__all__ = ["SendGridConfig", "SendGridProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "SendGridConfig": "roomkit_providers.email.sendgrid.SendGridConfig",
        "SendGridProvider": "roomkit_providers.email.sendgrid.SendGrid",
    },
)
