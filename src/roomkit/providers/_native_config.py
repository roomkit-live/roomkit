"""Compatibility for applications that subclass a provider's settings."""

from pydantic import BaseModel


def provider_config[C: BaseModel](config_type: type[C], config: C) -> C:
    """Keep callable credentials and exclude application-only fields from the binding."""
    if type(config) is config_type:
        return config
    return config_type.model_validate(
        {key: getattr(config, key) for key in config_type.model_fields}
    )
