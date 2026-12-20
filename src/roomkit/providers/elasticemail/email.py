"""Compatibility entry point for the Elastic Email provider."""

from __future__ import annotations

from roomkit.providers._native_delivery import delivery_module
from roomkit.providers.elasticemail.config import ElasticEmailConfig
from roomkit.providers.email._native import NativeEmailProvider


class ElasticEmailProvider(NativeEmailProvider):
    """Send email through the optional ``roomkit-providers`` package.

    New applications can use ``roomkit_providers.email.elasticemail.ElasticEmail``
    directly. Settings are read at construction. Rebuild after a key rotation.
    """

    def __init__(self, config: ElasticEmailConfig) -> None:
        module = delivery_module("email", "elasticemail", "Elastic Email")
        # The binding requires an exact configuration type. Keep only the
        # declared fields when the application supplies a subclass.
        fields = {name: getattr(config, name) for name in ElasticEmailConfig.model_fields}
        self._delegate = module.ElasticEmail(module.ElasticEmailConfig(**fields))
