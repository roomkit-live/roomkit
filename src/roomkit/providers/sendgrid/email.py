"""Compatibility entry point for the SendGrid provider."""

from __future__ import annotations

from roomkit.providers._native_delivery import delivery_module
from roomkit.providers.email._native import NativeEmailProvider
from roomkit.providers.sendgrid.config import SendGridConfig


class SendGridProvider(NativeEmailProvider):
    """Send email through the optional ``roomkit-providers`` package.

    New applications can use ``roomkit_providers.email.sendgrid.SendGrid``
    directly. Settings are read at construction. Rebuild after a key rotation.
    """

    def __init__(self, config: SendGridConfig) -> None:
        module = delivery_module("email", "sendgrid", "SendGrid")
        # The binding requires an exact configuration type. Keep only the
        # declared fields when the application supplies a subclass.
        fields = {name: getattr(config, name) for name in SendGridConfig.model_fields}
        self._delegate = module.SendGrid(module.SendGridConfig(**fields))
