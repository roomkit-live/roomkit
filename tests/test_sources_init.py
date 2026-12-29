"""Tests for lazy imports in sources/__init__.py."""

from __future__ import annotations

import pytest

import roomkit.sources as sources_mod


class TestLazyImports:
    def test_websocket_source(self) -> None:
        from roomkit_providers.sources.websocket import WebSocketSource

        result = sources_mod.WebSocketSource
        assert result is WebSocketSource

    def test_sse_source(self) -> None:
        from roomkit_providers.sources.sse import SSESource

        result = sources_mod.SSESource
        assert result is SSESource

    def test_whatsapp_personal_source(self) -> None:
        from roomkit_providers.whatsapp.personal import WhatsAppPersonalSourceProvider

        result = sources_mod.WhatsAppPersonalSourceProvider
        assert result is WhatsAppPersonalSourceProvider

    def test_unknown_attribute_raises(self) -> None:
        with pytest.raises(AttributeError, match="has no attribute"):
            _ = sources_mod.NonExistentThing  # type: ignore[attr-defined]

    def test_getattr_via_getattr_builtin(self) -> None:
        """Verify __getattr__ works via the builtin getattr()."""
        cls = sources_mod.WebSocketSource
        assert cls.__name__ == "WebSocketSource"
