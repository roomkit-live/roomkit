"""Qwen provider — Alibaba Model Studio's OpenAI-compatible chat API.

Distinct from the Qwen *voice* providers, which are separate packages talking
to local weights rather than to Model Studio: ``roomkit.voice.tts.qwen3`` and
``roomkit.voice.stt.qwen3``.
"""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.qwen.ai import QwenAIProvider
    from roomkit.providers.qwen.config import QwenConfig
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "QwenAIProvider": "roomkit.providers.qwen.ai",
            "QwenConfig": "roomkit.providers.qwen.config",
        },
    )

__all__ = ["QwenAIProvider", "QwenConfig"]

_deprecate_provider_exports(
    globals(),
    {
        "QwenAIProvider": "roomkit_providers.llm.qwen.Qwen",
        "QwenConfig": "roomkit_providers.llm.qwen.QwenConfig",
    },
)
