"""VLLM chat through roomkit-providers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.vllm.ai import _VLLMProvider as _VLLMProvider
    from roomkit.providers.vllm.ai import create_vllm_provider
    from roomkit.providers.vllm.config import VLLMConfig
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "VLLMConfig": "roomkit.providers.vllm.config",
            "_VLLMProvider": "roomkit.providers.vllm.ai",
            "create_vllm_provider": "roomkit.providers.vllm.ai",
        },
    )

__all__ = ["VLLMConfig", "create_vllm_provider"]

_deprecate_provider_exports(
    globals(),
    {
        "VLLMConfig": "roomkit_providers.llm.vllm.VLLMConfig",
        "create_vllm_provider": "roomkit_providers.llm.vllm.VLLM",
    },
)
