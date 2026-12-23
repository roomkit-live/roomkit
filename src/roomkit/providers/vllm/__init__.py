"""VLLM chat through roomkit-providers."""

from __future__ import annotations

import httpx2

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.providers._native_chat import NativeChatProvider
from roomkit.providers.ai.base import ModelInfo
from roomkit.providers.openai.ai import OpenAIAIProvider
from roomkit.providers.vllm.config import VLLMConfig

# The public name moves behind __getattr__ during migration.
_VLLMConfig = VLLMConfig

__all__ = ["VLLMConfig", "create_vllm_provider"]


class _VLLMProvider(OpenAIAIProvider):
    """Use the native VLLM chat client with the SDK configuration."""

    _vendor = "vllm"

    def __init__(
        self, config: _VLLMConfig, *, transport: httpx2.AsyncBaseTransport | None = None
    ) -> None:
        NativeChatProvider.__init__(
            self, config, _VLLMConfig, self._vendor, "VLLM", transport=transport
        )
        self._official = False

    @property
    def name(self) -> str:
        return "vllm"

    @classmethod
    def available_models(cls) -> list[ModelInfo]:
        """Empty: a local server's models are not knowable offline.

        Inheriting OpenAI's list would describe someone else's hosted models,
        and hand out one of their context windows for any id that happened to
        collide. Empty makes :attr:`context_window` ``None``, which is the
        honest answer for a model roomkit has never heard of. Call
        :meth:`list_models` for the real set — it queries ``/v1/models`` on the
        server, which does know.
        """
        return []


def create_vllm_provider(
    config: _VLLMConfig, *, transport: httpx2.AsyncBaseTransport | None = None
) -> OpenAIAIProvider:
    """Create an OpenAI-compatible AI provider pointed at a local vLLM server.

    The returned provider is an :class:`OpenAIAIProvider` subclass: identical
    on the wire, but reporting model metadata for *your* server rather than
    OpenAI's hosted catalog. The native binding also accepts a custom transport.

    Note:
        ``available_models()`` is empty by design — nothing offline can know
        what a local server loaded. Use
        :meth:`~OpenAIAIProvider.list_models`, which queries the server's
        ``/v1/models`` endpoint.

    Args:
        config: vLLM connection settings.
        transport: Carries every request, as for :class:`OpenAIAIProvider`.

    Returns:
        A provider configured for the local vLLM server.
    """
    return _VLLMProvider(config, transport=transport)


_deprecate_provider_exports(
    globals(),
    {
        "VLLMConfig": "roomkit_providers.llm.vllm.VLLMConfig",
        "create_vllm_provider": "roomkit_providers.llm.vllm.VLLM",
    },
)
