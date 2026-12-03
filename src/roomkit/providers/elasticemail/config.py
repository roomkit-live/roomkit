"""Elastic Email provider configuration."""

from __future__ import annotations

from pydantic import BaseModel, SecretStr, field_validator

from roomkit.providers.url_safety import validate_api_base_url
from roomkit.providers.utils import KEEP_SECRETS_OUT_OF_ERRORS


class ElasticEmailConfig(BaseModel):
    """Elastic Email provider configuration."""

    model_config = KEEP_SECRETS_OUT_OF_ERRORS

    api_key: SecretStr
    from_email: str
    from_name: str | None = None
    is_transactional: bool = True
    base_url: str = "https://api.elasticemail.com/v2/email/send"
    timeout: float = 30.0
    connect_timeout: float = 5.0
    """TCP connect timeout in seconds, separate from the request ``timeout``."""

    @field_validator("base_url")
    @classmethod
    def _enforce_https(cls, v: str) -> str:
        # The API key rides in the request body: HTTPS, or this machine only.
        return validate_api_base_url(v)
