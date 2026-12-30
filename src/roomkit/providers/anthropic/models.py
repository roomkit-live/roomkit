"""Legacy model list from ``roomkit_providers.llm.anthropic.Anthropic``."""

from __future__ import annotations

from roomkit.providers._catalogue import expose_models as _expose_models
from roomkit.providers.ai.base import ModelInfo

MODELS: list[ModelInfo]
EFFORT_REFUSED = "effort_refused"
EFFORT_NO_XHIGH = "effort_no_xhigh"
EFFORT_UP_TO_HIGH = "effort_up_to_high"
THINKING_OFF_DISABLED = "thinking_off_disabled"
THINKING_OFF_BETWEEN_TOOLS = "thinking_off_between_tools"
THINKING_OFF_EFFORT_HIGH = "thinking_off_effort_high"
CANNOT_STOP = "reasoning_floor_low"
THINKING_BOUND = "thinking_bound"


_expose_models(globals(), "roomkit_providers.llm.anthropic.Anthropic")
