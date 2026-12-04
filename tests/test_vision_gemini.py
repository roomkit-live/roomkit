"""Tests for GeminiVisionProvider."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import httpx2
import pytest

from roomkit.providers.ai.response_schema import ResponseSchemaError
from roomkit.video.video_frame import VideoFrame
from roomkit.video.vision.gemini import GeminiVisionConfig, GeminiVisionProvider


class TestGeminiVisionProvider:
    def test_custom_model_name(self) -> None:
        config = GeminiVisionConfig(api_key="test", model="gemini-2.5-flash")
        provider = GeminiVisionProvider(config)
        assert provider.name == "gemini-vision:gemini-2.5-flash"

    async def test_analyze_frame(self) -> None:
        """Test analyze_frame with a mocked Gemini client."""
        config = GeminiVisionConfig(api_key="test-key", model="gemini-3.1-flash-lite")
        provider = GeminiVisionProvider(config)

        # Mock response
        mock_response = MagicMock()
        mock_response.text = "A person at a desk with a monitor"
        mock_response.usage_metadata.prompt_token_count = 80
        mock_response.usage_metadata.candidates_token_count = 15

        # Mock client
        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)
        provider._client = mock_client

        # Mock types for Part.from_bytes
        mock_types = MagicMock()
        provider._types = mock_types

        frame = VideoFrame(
            data=b"\x00" * (64 * 48 * 3),
            codec="raw_rgb24",
            width=64,
            height=48,
        )

        result = await provider.analyze_frame(frame)

        assert result.description == "A person at a desk with a monitor"
        assert result.metadata["model"] == "gemini-3.1-flash-lite"
        assert result.metadata["usage"]["prompt_tokens"] == 80
        assert result.metadata["usage"]["completion_tokens"] == 15

        mock_client.aio.models.generate_content.assert_called_once()

    async def test_automatic_function_calling_is_off(self) -> None:
        """No tools here; left on, the SDK logs a warning on every frame."""
        provider = GeminiVisionProvider(GeminiVisionConfig(api_key="test-key"))
        mock_response = MagicMock()
        mock_response.text = "A desk"
        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)
        provider._client = mock_client
        mock_types = MagicMock()
        provider._types = mock_types

        await provider.analyze_frame(
            VideoFrame(data=b"\x00" * (64 * 48 * 3), codec="raw_rgb24", width=64, height=48)
        )

        mock_types.AutomaticFunctionCallingConfig.assert_called_once_with(disable=True)
        sent = mock_types.GenerateContentConfig.call_args.kwargs
        assert sent["automatic_function_calling"] is (
            mock_types.AutomaticFunctionCallingConfig.return_value
        )

    async def test_analyze_frame_empty_response(self) -> None:
        provider = GeminiVisionProvider(GeminiVisionConfig(api_key="test"))

        mock_response = MagicMock()
        mock_response.text = None
        mock_response.usage_metadata = None

        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)
        provider._client = mock_client
        provider._types = MagicMock()

        frame = VideoFrame(data=b"\x00" * (64 * 48 * 3), codec="raw_rgb24", width=64, height=48)
        result = await provider.analyze_frame(frame)
        assert result.description == ""

    async def test_close(self) -> None:
        provider = GeminiVisionProvider(GeminiVisionConfig(api_key="test"))
        client = MagicMock()
        client.aio.aclose = AsyncMock()
        http = httpx2.AsyncClient()
        provider._client = client
        provider._http = http
        provider._types = MagicMock()

        await provider.close()
        client.aio.aclose.assert_awaited_once()
        assert http.is_closed  # the SDK never closes a client it was given
        assert provider._client is None
        assert provider._http is None
        assert provider._types is None

    async def test_close_no_client(self) -> None:
        provider = GeminiVisionProvider(GeminiVisionConfig(api_key="test"))
        await provider.close()  # no-op


class _ApiError(Exception):
    """What google-genai raises: the HTTP status on ``code``."""

    def __init__(self, code: int) -> None:
        super().__init__(f"{code} error")
        self.code = code


def _frame() -> VideoFrame:
    return VideoFrame(data=b"\x00" * (64 * 48 * 3), codec="raw_rgb24", width=64, height=48)


def _vision(answers: list[object], **config: object) -> tuple[GeminiVisionProvider, MagicMock]:
    """A provider whose client plays *answers* in turn: a response, or an
    exception to raise. Returns it with its mocked ``types``."""
    provider = GeminiVisionProvider(
        GeminiVisionConfig(api_key="test-key", **config)  # type: ignore[arg-type]
    )
    client = MagicMock()
    client.aio.models.generate_content = AsyncMock(side_effect=answers)
    provider._client = client
    provider._types = MagicMock()
    return provider, provider._types


def _answer(text: str = "A desk") -> MagicMock:
    response = MagicMock()
    response.text = text
    response.prompt_feedback = None
    return response


def _sent_thinking(types: MagicMock) -> list[bool]:
    """Per call, whether its config carried a thinking config."""
    return [
        "thinking_config" in call.kwargs for call in types.GenerateContentConfig.call_args_list
    ]


class TestThinkingOffWhereTheModelTakesIt:
    """No one setting minimises reasoning on every model (measured 2026-09-27):
    ``thinking_budget=0`` is sent, and dropped for a model that answers it 400."""

    async def test_the_budget_is_sent_to_a_model_that_takes_it(self) -> None:
        provider, types = _vision([_answer()])

        await provider.analyze_frame(_frame())

        types.ThinkingConfig.assert_called_once_with(thinking_budget=0)
        assert _sent_thinking(types) == [True]

    async def test_a_model_that_refuses_it_is_asked_again_without_it(self) -> None:
        provider, types = _vision(
            [_ApiError(400), _answer("Blue"), _answer("Red")], model="gemini-3.5-flash-lite"
        )

        first = await provider.analyze_frame(_frame())
        second = await provider.analyze_frame(_frame())

        assert (first.description, second.description) == ("Blue", "Red")
        # Refused once, then never sent again.
        assert _sent_thinking(types) == [True, False, False]

    async def test_a_failing_retry_raises_its_own_error_and_forgets_nothing(self) -> None:
        provider, types = _vision([_ApiError(400), _ApiError(413), _answer()])

        with pytest.raises(_ApiError) as caught:
            await provider.analyze_frame(_frame())
        assert caught.value.code == 413

        await provider.analyze_frame(_frame())
        # The retry failed for its own reason: the budget is tried again.
        assert _sent_thinking(types) == [True, False, True]

    async def test_the_callers_own_thinking_config_is_never_dropped(self) -> None:
        own = object()
        provider, types = _vision([_ApiError(400)], extra_config={"thinking_config": own})

        with pytest.raises(_ApiError):
            await provider.analyze_frame(_frame())

        assert types.GenerateContentConfig.call_count == 1
        assert types.GenerateContentConfig.call_args.kwargs["thinking_config"] is own

    async def test_another_error_is_not_retried(self) -> None:
        provider, types = _vision([_ApiError(429)])

        with pytest.raises(_ApiError):
            await provider.analyze_frame(_frame())

        assert types.GenerateContentConfig.call_count == 1


_BUTTON: dict[str, object] = {
    "type": "object",
    "properties": {"found": {"type": "boolean"}, "label": {"type": "string"}},
    "required": ["found", "label"],
    "additionalProperties": False,
}


class TestResponseSchema:
    """RFC §6.7 for vision: the description answers the schema, or the call raises."""

    async def test_the_schema_rides_controlled_generation(self) -> None:
        provider, types = _vision([_answer('{"found": true, "label": "OK"}')])

        result = await provider.analyze_frame(_frame(), response_schema=_BUTTON)

        assert result.description == '{"found": true, "label": "OK"}'
        config = types.GenerateContentConfig.call_args.kwargs
        assert config["response_mime_type"] == "application/json"
        assert config["response_json_schema"] == _BUTTON

    async def test_prose_raises_invalid_json(self) -> None:
        provider, _types = _vision([_answer("There is an OK button.")])

        with pytest.raises(ResponseSchemaError) as exc:
            await provider.analyze_frame(_frame(), response_schema=_BUTTON)

        assert exc.value.reason == "invalid_json"

    async def test_a_max_tokens_stop_raises_truncated(self) -> None:
        cut = _answer('{"found": tr')
        cut.candidates.__getitem__.return_value.finish_reason = "MAX_TOKENS"
        provider, _types = _vision([cut])

        with pytest.raises(ResponseSchemaError) as exc:
            await provider.analyze_frame(_frame(), response_schema=_BUTTON)

        assert exc.value.reason == "truncated"

    async def test_a_safety_stop_raises_refusal(self) -> None:
        withheld = _answer("")
        withheld.candidates.__getitem__.return_value.finish_reason = "SAFETY"
        provider, _types = _vision([withheld])

        with pytest.raises(ResponseSchemaError) as exc:
            await provider.analyze_frame(_frame(), response_schema=_BUTTON)

        assert exc.value.reason == "refusal"

    async def test_a_blocked_prompt_raises_refusal(self) -> None:
        blocked = _answer("")
        blocked.candidates = []
        blocked.prompt_feedback = MagicMock(block_reason="PROHIBITED_CONTENT")
        provider, _types = _vision([blocked])

        with pytest.raises(ResponseSchemaError) as exc:
            await provider.analyze_frame(_frame(), response_schema=_BUTTON)

        assert exc.value.reason == "refusal"

    async def test_a_document_split_across_parts_comes_back_whole(self) -> None:
        split = _answer("")
        split.candidates[0].content.parts = [
            MagicMock(text="Looking for the button.", thought=True),
            MagicMock(text='{"found": true, ', thought=None),
            MagicMock(text='"label": "OK"}', thought=None),
        ]
        split.candidates[0].finish_reason = "STOP"
        provider, _types = _vision([split])

        result = await provider.analyze_frame(_frame(), response_schema=_BUTTON)

        assert result.description == '{"found": true, "label": "OK"}'

    async def test_no_schema_sends_no_constraint(self) -> None:
        provider, types = _vision([_answer()])

        await provider.analyze_frame(_frame())

        assert "response_json_schema" not in types.GenerateContentConfig.call_args.kwargs
