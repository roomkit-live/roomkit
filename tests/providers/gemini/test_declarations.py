"""Tool declarations the Gemini SDK builds, or refuses by name (RMK-281)."""

from __future__ import annotations

from typing import Any

import pytest

types = pytest.importorskip("google.genai", reason="google-genai not installed").types

from roomkit_providers.realtime._compat.gemini.realtime_config import (  # noqa: E402
    build_live_config,
)
from roomkit_providers.realtime._compat.gemini.schema import function_declaration  # noqa: E402

from roomkit.channels.ai import AIChannel  # noqa: E402
from roomkit.providers.ai.base import AIContext, AIMessage, AITool, ProviderError  # noqa: E402
from roomkit.providers.gemini.ai import GeminiAIProvider  # noqa: E402
from roomkit.providers.gemini.config import GeminiConfig  # noqa: E402


@pytest.mark.parametrize(
    "prop",
    [
        {"type": "integer", "enum": [1, 2, 3]},
        {"type": "number", "enum": [0.5, 1.5]},
        {"type": "boolean", "enum": [True]},
        {"enum": ["a", 1, None]},
        {"type": ["string", "null"], "enum": ["low", None]},
        {"type": "array", "items": {"enum": [1, 2]}},
        {"type": "array", "items": [{"type": "number"}, {"type": "number"}]},
    ],
)
def test_a_schema_the_sdk_refused_is_declarable(prop: dict[str, Any]) -> None:
    schema = {"type": "object", "properties": {"p": prop}}

    declaration = function_declaration(types, name="t", description="d", parameters=schema)

    assert declaration.name == "t"


# The cleaner lets a wrongly typed keyword through; the SDK refuses it.
_UNDECLARABLE = {"type": "object", "properties": {"rate": {"type": "integer", "minimum": "low"}}}


class TestADeclarationGeminiRefuses:
    def test_the_helper_names_the_tool(self) -> None:
        with pytest.raises(ProviderError, match="'set_rate'") as raised:
            function_declaration(types, name="set_rate", description="d", parameters=_UNDECLARABLE)

        assert raised.value.provider == "gemini"
        assert raised.value.retryable is False
        assert raised.value.before_request is True
        assert "minimum" in str(raised.value)

    def test_a_tool_named_like_an_overflow_is_not_one(self) -> None:
        """The refusal is structural: no compaction for a tool's name."""
        with pytest.raises(ProviderError) as raised:
            function_declaration(
                types, name="set_context_length", description="d", parameters=_UNDECLARABLE
            )

        assert raised.value.context_overflow is False
        assert AIChannel._is_context_overflow(raised.value) is False

    async def test_a_text_turn_raises_it(self) -> None:
        context = AIContext(
            messages=[AIMessage(role="user", content="Hi")],
            tools=[AITool(name="set_rate", description="d", parameters=_UNDECLARABLE)],
        )

        import httpx

        from tests.text_conformance.loopback import chat_server

        with pytest.MonkeyPatch.context() as patch:
            async with chat_server(patch, "gemini") as server:
                server.answer = lambda _: httpx.Response(400, json={})
                provider = GeminiAIProvider(GeminiConfig(api_key="test-api-key"))
                server.clients.append(provider)
                with pytest.raises(ProviderError, match="set_rate") as caught:
                    await provider.generate(context)
                assert caught.value.before_request
                assert server.requests == []

    def test_a_live_config_raises_it(self) -> None:
        tool = {"name": "set_rate", "description": "d", "parameters": _UNDECLARABLE}

        with pytest.raises(ProviderError, match="'set_rate'"):
            build_live_config("gemini-3.8-live", tools=[tool])
