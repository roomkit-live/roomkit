"""Elastic Email provider."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers.elasticemail.config import ElasticEmailConfig
from roomkit.providers.elasticemail.email import ElasticEmailProvider

__all__ = ["ElasticEmailConfig", "ElasticEmailProvider"]

_deprecate_provider_exports(
    globals(),
    {
        "ElasticEmailConfig": "roomkit_providers.email.elasticemail.ElasticEmailConfig",
        "ElasticEmailProvider": "roomkit_providers.email.elasticemail.ElasticEmail",
    },
)
