"""Compatibility exports for roomkit-providers."""

from typing import Literal

from roomkit._provider_migration import require_vendor_package

with require_vendor_package():
    from roomkit_providers.llm.ollama import OllamaConfig as OllamaConfig

ThinkEffort = Literal["low", "medium", "high"]
