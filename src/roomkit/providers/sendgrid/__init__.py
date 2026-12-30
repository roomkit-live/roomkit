"""SendGrid provider."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.sendgrid.config import SendGridConfig
    from roomkit.providers.sendgrid.email import SendGridProvider
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "SendGridConfig": "roomkit.providers.sendgrid.config",
            "SendGridProvider": "roomkit.providers.sendgrid.email",
        },
    )

__all__ = ["SendGridConfig", "SendGridProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "SendGridConfig": "roomkit_providers.email.sendgrid.SendGridConfig",
        "SendGridProvider": "roomkit_providers.email.sendgrid.SendGrid",
    },
)
