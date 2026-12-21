"""Tests for OpenAIVisionProvider."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import httpx2
import pytest

from roomkit.providers.ai.response_schema import ResponseSchemaError
from roomkit.video.video_frame import VideoFrame
from roomkit.video.vision.encode import frame_to_jpeg
from roomkit.video.vision.openai import (
    OpenAIVisionConfig,
    OpenAIVisionProvider,
)
from tests.test_providers.image_wire import ImageWire


class TestOpenAIVisionProvider:
    def test_name(self) -> None:
        provider = OpenAIVisionProvider(OpenAIVisionConfig(model="gpt-4o"))
        assert provider.name == "openai-vision:gpt-4o"

    async def test_analyze_frame(self) -> None:
        provider, wire = _openai_vision(
            "A person sitting at a desk with a laptop", model="test-model"
        )
        result = await provider.analyze_frame(_frame())

        assert result.description == "A person sitting at a desk with a laptop"
        assert result.metadata["model"] == "test-model"
        assert result.metadata["usage"]["prompt_tokens"] == 100
        assert len(wire.requests) == 1
        call_kwargs = wire.body
        assert call_kwargs["model"] == "test-model"
        messages = call_kwargs["messages"]
        assert len(messages) == 1
        content = messages[0]["content"]
        assert content[0]["type"] == "text"
        assert content[1]["type"] == "image_url"
        assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    @pytest.mark.parametrize(
        ("content", "description"),
        [
            ("<think>a desk, maybe</think>A person at a desk", "A person at a desk"),
            ("<think>still weighing whether it is a desk", ""),
        ],
        ids=["closed", "cut-before-its-close"],
    )
    async def test_a_think_block_is_no_part_of_the_description(
        self, content: str, description: str
    ) -> None:
        """Reasoning that leaks into the answer is taken out, a block the output
        cap cut before its close included, as on the chat providers (RMK-484)."""
        provider, _ = _openai_vision(content)
        result = await provider.analyze_frame(_frame())
        assert result.description == description

    async def test_analyze_frame_empty_response(self) -> None:
        provider, _ = _openai_vision(None)
        result = await provider.analyze_frame(_frame())
        assert result.description == ""

    @pytest.mark.parametrize(
        ("model", "base_url", "cap", "temperature"),
        [
            ("gpt-6.2-sol", "https://api.openai.com/v1", "max_completion_tokens", None),
            ("o3", "https://api.openai.com/v1", "max_completion_tokens", None),
            ("gpt-4.1-mini", "https://api.openai.com/v1", "max_completion_tokens", 0.3),
            ("gpt-4o", "https://api.openai.com/v1", "max_tokens", 0.3),
            ("gpt-6.2-sol", "http://localhost:11434/v1", "max_tokens", 0.3),
        ],
        ids=["gpt-6", "o-series", "gpt-4.1", "gpt-4o", "another-server"],
    )
    async def test_the_cap_and_temperature_go_as_openai_takes_them(
        self, model: str, base_url: str, cap: str, temperature: float | None
    ) -> None:
        """OpenAI's endpoint refuses ``max_tokens`` from GPT-4.1 and the
        o-series, and any temperature but the default from GPT-5, as
        ``OpenAIConfig`` profiles them; another server gets both as set."""
        provider, wire = _openai_vision("A desk", model=model, base_url=base_url)
        await provider.analyze_frame(_frame())
        kwargs = wire.body
        other = "max_tokens" if cap == "max_completion_tokens" else "max_completion_tokens"
        assert kwargs[cap] == 100
        assert other not in kwargs
        assert kwargs.get("temperature") == temperature

    async def test_close(self) -> None:
        provider, wire = _openai_vision("A desk")
        await provider.analyze_frame(_frame())
        await provider.close()
        assert provider._client is None
        assert len(wire.requests) == 1

    async def test_close_no_client(self) -> None:
        await OpenAIVisionProvider().close()


class TestFrameToJpegBase64:
    @pytest.fixture
    def rgb_frame(self) -> VideoFrame:
        return VideoFrame(
            data=b"\xff\x00\x00" * (32 * 24),  # red pixels
            codec="raw_rgb24",
            width=32,
            height=24,
        )

    def test_encoded_codec_passthrough(self) -> None:
        """Encoded frames are returned as-is."""
        raw_data = b"\x00\x00\x00\x01\x67"  # Fake h264 NAL
        frame = VideoFrame(data=raw_data, codec="h264", width=640, height=480)
        result = frame_to_jpeg(frame)
        assert result == raw_data

    def test_rgb_with_cv2(self, rgb_frame: VideoFrame) -> None:
        """RGB frame encoded to JPEG via OpenCV."""
        pytest.importorskip("cv2", reason="opencv not installed")
        jpeg_bytes = frame_to_jpeg(rgb_frame)
        # JPEG starts with FFD8
        assert jpeg_bytes[:2] == b"\xff\xd8"

    def test_rgb_with_pillow_fallback(self, rgb_frame: VideoFrame) -> None:
        """RGB frame encoded via Pillow when cv2 not available."""
        pytest.importorskip("PIL", reason="Pillow not installed")
        with patch.dict("sys.modules", {"cv2": None, "numpy": None}):
            jpeg_bytes = frame_to_jpeg(rgb_frame)
            assert jpeg_bytes[:2] == b"\xff\xd8"


_BUTTON: dict[str, object] = {
    "type": "object",
    "properties": {"found": {"type": "boolean"}, "label": {"type": "string"}},
    "required": ["found", "label"],
    "additionalProperties": False,
}


def _openai_vision(
    content: str | None, *, finish: str = "stop", refusal: str | None = None, **config: Any
) -> tuple[OpenAIVisionProvider, ImageWire]:
    wire = ImageWire()
    wire.reply = {
        "choices": [
            {"message": {"content": content, "refusal": refusal}, "finish_reason": finish}
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 25},
    }
    config.setdefault("model", "gpt-4o")
    provider = OpenAIVisionProvider(
        OpenAIVisionConfig(**config), transport=httpx2.MockTransport(wire.receive)
    )
    return provider, wire


def _frame() -> VideoFrame:
    return VideoFrame(data=b"\x00" * (64 * 48 * 3), codec="raw_rgb24", width=64, height=48)


class TestResponseSchema:
    """RFC §6.7 for vision: the description answers the schema, or the call raises."""

    async def test_the_schema_rides_a_strict_json_schema_format(self) -> None:
        provider, wire = _openai_vision('{"found": false, "label": ""}')

        result = await provider.analyze_frame(_frame(), response_schema=_BUTTON)

        assert result.description == '{"found": false, "label": ""}'
        kwargs = wire.body
        assert kwargs["response_format"]["json_schema"] == {
            "name": "response",
            "schema": _BUTTON,
            "strict": True,
        }

    async def test_a_length_stop_raises_truncated(self) -> None:
        provider, wire = _openai_vision('{"found": fa', finish="length")

        with pytest.raises(ResponseSchemaError) as exc:
            await provider.analyze_frame(_frame(), response_schema=_BUTTON)

        assert exc.value.reason == "truncated"

    async def test_a_refusal_raises_refusal(self) -> None:
        provider, wire = _openai_vision("", refusal="I can't help with that.")

        with pytest.raises(ResponseSchemaError) as exc:
            await provider.analyze_frame(_frame(), response_schema=_BUTTON)

        assert exc.value.reason == "refusal"

    async def test_a_content_filter_stop_raises_refusal(self) -> None:
        provider, wire = _openai_vision("", finish="content_filter")

        with pytest.raises(ResponseSchemaError) as exc:
            await provider.analyze_frame(_frame(), response_schema=_BUTTON)

        assert exc.value.reason == "refusal"

    async def test_a_server_declared_without_support_refuses_before_the_call(self) -> None:
        provider, wire = _openai_vision("{}", supports_response_schema=False)

        assert provider.supports_response_schema is False
        with pytest.raises(ResponseSchemaError) as exc:
            await provider.analyze_frame(_frame(), response_schema=_BUTTON)

        assert exc.value.reason == "unsupported"
        assert not wire.requests
