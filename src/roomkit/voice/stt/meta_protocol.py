"""Compatibility import for the native speech recognition error."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.voice.stt.meta import MetaSTTError

__all__ = ["MetaSTTError"]

_deprecate_provider_exports(globals(), {"MetaSTTError": "roomkit_providers.stt.STTError"})
