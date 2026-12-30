"""Legacy model list from ``roomkit_providers.llm.gemini.Gemini``."""

from __future__ import annotations

from roomkit.providers._catalogue import expose_models as _expose_models
from roomkit.providers.ai.base import ModelInfo

MODELS: list[ModelInfo]
TAKES_LEVELS = "thinking_level"
TAKES_MINIMAL = "thinking_level_minimal"
TAKES_XHIGH = "thinking_level_xhigh"
CANNOT_STOP = "thinking_required"


_expose_models(globals(), "roomkit_providers.llm.gemini.Gemini")
