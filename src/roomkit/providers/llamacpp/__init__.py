"""llama.cpp provider — a local GGUF model RoomKit runs itself.

``pip install roomkit[llamacpp]``, then::

    from roomkit.providers.llamacpp import LlamaCppAIProvider, LlamaCppConfig

    ai = LlamaCppAIProvider(LlamaCppConfig(model="unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M"))

No server to install or start: the provider downloads the pinned llama.cpp
build for this machine and the model, runs ``llama-server`` on a local port,
and stops it on :meth:`~LlamaCppAIProvider.close`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

if TYPE_CHECKING:
    from roomkit.providers.llamacpp.ai import LlamaCppAIProvider
    from roomkit.providers.llamacpp.config import LlamaCppConfig
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "LlamaCppAIProvider": "roomkit.providers.llamacpp.ai",
            "LlamaCppConfig": "roomkit.providers.llamacpp.config",
        },
    )

__all__ = ["LlamaCppAIProvider", "LlamaCppConfig"]

_deprecate_provider_exports(
    globals(),
    {
        "LlamaCppAIProvider": "roomkit_providers.llm.llamacpp.LlamaCpp",
        "LlamaCppConfig": "roomkit_providers.llm.llamacpp.LlamaCppConfig",
    },
)
