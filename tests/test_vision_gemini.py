"""Tests for GeminiVisionProvider."""

from __future__ import annotations

from typing import Any

import httpx2
import pytest

from roomkit.providers.ai.base import ProviderError
from roomkit.providers.ai.response_schema import ResponseSchemaError
from roomkit.video.video_frame import VideoFrame
from roomkit.video.vision.gemini import GeminiVisionConfig, GeminiVisionProvider


class TestGeminiVisionProvider:
    def test_custom_model_name(self) -> None:
        config = GeminiVisionConfig(api_key="test", model="gemini-2.5-flash")
        provider = GeminiVisionProvider(config)
        assert provider.name == "gemini-vision:gemini-2.5-flash"

    async def test_analyze_frame(self) -> None:
        provider, sent = _vision(
            [_answer("A person at a desk with a monitor")], model="gemini-3.1-flash-lite"
        )
        result = await provider.analyze_frame(_frame())
        assert result.description == "A person at a desk with a monitor"
        assert result.metadata["model"] == "gemini-3.1-flash-lite"
        assert result.metadata["usage"] == {
            "prompt_tokens": 80,
            "completion_tokens": 15,
            "thinking_tokens": None,
        }
        assert len(sent) == 1
        image = sent[0]["contents"][0]["parts"][1]["inlineData"]
        assert image["mimeType"] == "image/jpeg"
        assert image["data"].startswith("/9j/")

    async def test_automatic_function_calling_is_off(self) -> None:
        provider, sent = _vision([_answer()])
        await provider.analyze_frame(_frame())
        assert "tools" not in sent[0]

    async def test_analyze_frame_empty_response(self) -> None:
        provider, _ = _vision([_answer("")])
        assert (await provider.analyze_frame(_frame())).description == ""

    async def test_close(self) -> None:
        provider, _ = _vision([_answer()])
        await provider.analyze_frame(_frame())
        await provider.close()
        assert provider._client is None

    async def test_close_no_client(self) -> None:
        await GeminiVisionProvider().close()


def _frame() -> VideoFrame:
    return VideoFrame(data=b"\x00" * (64 * 48 * 3), codec="raw_rgb24", width=64, height=48)


def _vision(
    answers: list[Any], **config: Any
) -> tuple[GeminiVisionProvider, list[dict[str, Any]]]:
    import json

    sent = []

    async def handle(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        answer = answers.pop(0)
        if isinstance(answer, int):
            return httpx2.Response(answer, json={"error": {"message": "test failure"}})
        return httpx2.Response(200, json=answer)

    provider = GeminiVisionProvider(GeminiVisionConfig(api_key="test-key", **config))
    provider._transport = httpx2.MockTransport(handle)
    return provider, sent


def _answer(text: str = "A desk") -> dict[str, Any]:
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 80, "candidatesTokenCount": 15},
    }


def _sent_thinking(sent: list[dict[str, Any]]) -> list[bool]:
    return ["thinkingConfig" in call["generationConfig"] for call in sent]


class TestThinkingOffWhereTheModelTakesIt:
    """No one setting minimises reasoning on every model (measured 2026-09-27):
    ``thinking_budget=0`` is sent, and dropped for a model that answers it 400."""

    async def test_the_budget_is_sent_to_a_model_that_takes_it(self) -> None:
        provider, sent = _vision([_answer()])

        await provider.analyze_frame(_frame())

        assert sent[0]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
        assert _sent_thinking(sent) == [True]

    async def test_a_model_that_refuses_it_is_asked_again_without_it(self) -> None:
        provider, sent = _vision(
            [400, _answer("Blue"), _answer("Red")], model="gemini-3.5-flash-lite"
        )

        first = await provider.analyze_frame(_frame())
        second = await provider.analyze_frame(_frame())

        assert (first.description, second.description) == ("Blue", "Red")
        # Refused once, then never sent again.
        assert _sent_thinking(sent) == [True, False, False]

    async def test_a_failing_retry_raises_its_own_error_and_forgets_nothing(self) -> None:
        provider, sent = _vision([400, 413, _answer()])

        with pytest.raises(ProviderError) as caught:
            await provider.analyze_frame(_frame())
        assert caught.value.status_code == 413

        await provider.analyze_frame(_frame())
        # The retry failed for its own reason: the budget is tried again.
        assert _sent_thinking(sent) == [True, False, True]

    async def test_the_callers_own_thinking_config_is_never_dropped(self) -> None:
        own = {"thinkingBudget": 50}
        provider, sent = _vision([400], extra_config={"thinking_config": own})

        with pytest.raises(ProviderError):
            await provider.analyze_frame(_frame())

        assert len(sent) == 1
        assert sent[0]["generationConfig"]["thinkingConfig"] == own

    async def test_another_error_is_not_retried(self) -> None:
        provider, sent = _vision([429])

        with pytest.raises(ProviderError):
            await provider.analyze_frame(_frame())

        assert len(sent) == 1


_BUTTON: dict[str, object] = {
    "type": "object",
    "properties": {"found": {"type": "boolean"}, "label": {"type": "string"}},
    "required": ["found", "label"],
    "additionalProperties": False,
}


class TestResponseSchema:
    """RFC §6.7 for vision: the description answers the schema, or the call raises."""

    async def test_the_schema_rides_controlled_generation(self) -> None:
        provider, sent = _vision([_answer('{"found": true, "label": "OK"}')])

        result = await provider.analyze_frame(_frame(), response_schema=_BUTTON)

        assert result.description == '{"found": true, "label": "OK"}'
        config = sent[0]["generationConfig"]
        assert config["responseMimeType"] == "application/json"
        assert config["responseJsonSchema"] == _BUTTON

    async def test_prose_raises_invalid_json(self) -> None:
        provider, _types = _vision([_answer("There is an OK button.")])

        with pytest.raises(ResponseSchemaError) as exc:
            await provider.analyze_frame(_frame(), response_schema=_BUTTON)

        assert exc.value.reason == "invalid_json"

    async def test_a_max_tokens_stop_raises_truncated(self) -> None:
        cut = _answer('{"found": tr')
        cut["candidates"][0]["finishReason"] = "MAX_TOKENS"
        provider, _types = _vision([cut])

        with pytest.raises(ResponseSchemaError) as exc:
            await provider.analyze_frame(_frame(), response_schema=_BUTTON)

        assert exc.value.reason == "truncated"

    async def test_a_safety_stop_raises_refusal(self) -> None:
        withheld = _answer("")
        withheld["candidates"][0]["finishReason"] = "SAFETY"
        provider, _types = _vision([withheld])

        with pytest.raises(ResponseSchemaError) as exc:
            await provider.analyze_frame(_frame(), response_schema=_BUTTON)

        assert exc.value.reason == "refusal"

    async def test_a_blocked_prompt_raises_refusal(self) -> None:
        blocked = _answer("")
        blocked["candidates"] = []
        blocked["promptFeedback"] = {"blockReason": "PROHIBITED_CONTENT"}
        provider, _types = _vision([blocked])

        with pytest.raises(ResponseSchemaError) as exc:
            await provider.analyze_frame(_frame(), response_schema=_BUTTON)

        assert exc.value.reason == "refusal"

    async def test_a_document_split_across_parts_comes_back_whole(self) -> None:
        split = _answer("")
        split["candidates"][0]["content"]["parts"] = [
            {"text": "Looking for the button.", "thought": True},
            {"text": '{"found": true, '},
            {"text": '"label": "OK"}'},
        ]
        provider, _types = _vision([split])

        result = await provider.analyze_frame(_frame(), response_schema=_BUTTON)

        assert result.description == '{"found": true, "label": "OK"}'

    async def test_no_schema_sends_no_constraint(self) -> None:
        provider, sent = _vision([_answer()])

        await provider.analyze_frame(_frame())

        assert "responseJsonSchema" not in sent[0]["generationConfig"]
