"""Elastic Email provider."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.elasticemail.config import ElasticEmailConfig
    from roomkit.providers.elasticemail.email import ElasticEmailProvider
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "ElasticEmailConfig": "roomkit.providers.elasticemail.config",
            "ElasticEmailProvider": "roomkit.providers.elasticemail.email",
        },
    )

__all__ = ["ElasticEmailConfig", "ElasticEmailProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "ElasticEmailConfig": "roomkit_providers.email.elasticemail.ElasticEmailConfig",
        "ElasticEmailProvider": "roomkit_providers.email.elasticemail.ElasticEmail",
    },
)
