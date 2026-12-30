"""Legacy model list from ``roomkit_providers.llm.openrouter.OpenRouter``."""

from __future__ import annotations

from roomkit.providers._catalogue import expose_models as _expose_models
from roomkit.providers.ai.base import ModelInfo

MODELS: list[ModelInfo]


_expose_models(globals(), "roomkit_providers.llm.openrouter.OpenRouter")
