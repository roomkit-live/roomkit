"""OpenAI-compatible vision provider for video frame analysis.

Works with any OpenAI-compatible API that supports vision:

- **OpenAI** — GPT-6.2 Sol, GPT-6 Luna
- **Ollama** — qwen3.5, qwen3-vl, llava, llama3.2-vision
- **vLLM** — Qwen2.5-VL, InternVL, etc.

Usage::

    # OpenAI
    provider = OpenAIVisionProvider(api_key="sk-...", model="gpt-6.2-sol")

    # Ollama (local)
    provider = OpenAIVisionProvider(
        base_url="http://localhost:11434/v1",
        model="qwen3.5",
    )

    # vLLM (local)
    provider = OpenAIVisionProvider(
        base_url="http://localhost:8000/v1",
        model="Qwen/Qwen3-VL-8B-Instruct",
    )

    result = await provider.analyze_frame(frame)
    print(result.description)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from roomkit.providers._url_refusal import masking_url_refusal
from roomkit.providers.ai.openai_dialect import (
    chat_finish_reason,
    choice_refusal,
    extract_think_tags,
    json_schema_format,
)
from roomkit.providers.ai.response_schema import check_schema_answer, check_schema_request
from roomkit.providers.openai.config import refuses_custom_temperature, refuses_max_tokens
from roomkit.providers.utils import (
    import_openai,
    openai_http_client,
    openai_timeout,
    refuse_httpx_transport,
)
from roomkit.video.video_frame import VideoFrame
from roomkit.video.vision.base import DEFAULT_VISION_PROMPT, VisionProvider, VisionResult
from roomkit.video.vision.encode import frame_to_jpeg_base64

if TYPE_CHECKING:
    import httpx2

logger = logging.getLogger("roomkit.video.vision.openai")


@dataclass
class OpenAIVisionConfig:
    """Configuration for OpenAIVisionProvider.

    Attributes:
        api_key: API key. Use ``"ollama"`` for Ollama (ignored).
        base_url: API base URL. Defaults to OpenAI.
        model: Model name.
        prompt: System prompt for frame analysis.
        max_tokens: Max response tokens.
        temperature: Sampling temperature.
        timeout: HTTP timeout in seconds.
        detail: Image detail level (``low``, ``high``, ``auto``).
        connect_timeout: TCP connect timeout in seconds, apart from ``timeout``.
        supports_response_schema: Whether the server applies a ``json_schema``
            response format (RFC §6.7). OpenAI and Ollama's ``/v1`` do; set
            ``False`` for a server that does not.
    """

    api_key: str = field(default="ollama", repr=False)
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen3.5"
    prompt: str = DEFAULT_VISION_PROMPT
    max_tokens: int = 100
    temperature: float = 0.3
    timeout: float = 30.0
    detail: Literal["low", "high", "auto"] = "low"
    connect_timeout: float = 5.0
    supports_response_schema: bool = True


class OpenAIVisionProvider(VisionProvider):
    """Vision provider using any OpenAI-compatible API.

    Sends video frames as base64 JPEG images to a chat completion
    endpoint and parses the response into a :class:`VisionResult`.

    Works with OpenAI, Ollama, vLLM, and any API that supports
    the ``image_url`` content type in chat messages.

    Example::

        # Ollama with qwen3.5 (default)
        provider = OpenAIVisionProvider()

        # Ollama with a different model
        provider = OpenAIVisionProvider(
            OpenAIVisionConfig(model="qwen3-vl:8b")
        )

        # OpenAI GPT-6.2 Sol: its reasoning counts in the cap
        provider = OpenAIVisionProvider(
            OpenAIVisionConfig(
                api_key="sk-...",
                base_url="https://api.openai.com/v1",
                model="gpt-6.2-sol",
                max_tokens=25000,
            )
        )

        result = await provider.analyze_frame(frame)
        print(result.description)
    """

    def __init__(
        self,
        config: OpenAIVisionConfig | None = None,
        *,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        """*transport* carries every request, as for
        :class:`~roomkit.providers.openai.ai.OpenAIAIProvider`: the seam for a
        policy that judges the address dialled when users name ``base_url``.
        It goes into the client built on first use, and closes with it. One
        built on ``httpx`` raises ``TypeError`` here."""
        refuse_httpx_transport(transport, "the openai SDK")
        self._config = config or OpenAIVisionConfig()
        self._transport = transport
        self._client: Any = None

    @property
    def name(self) -> str:
        return f"openai-vision:{self._config.model}"

    def _get_client(self) -> Any:
        """Lazy-init the AsyncOpenAI client."""
        if self._client is None:
            openai = import_openai("OpenAIVisionProvider", "openai")
            self._client = masking_url_refusal(
                lambda: openai.AsyncOpenAI(
                    api_key=self._config.api_key,
                    base_url=self._config.base_url,
                    timeout=openai_timeout(openai, self._config),
                    http_client=openai_http_client(openai, self._transport),
                )
            )
        return self._client

    @property
    def supports_response_schema(self) -> bool:
        """The config's answer: a ``json_schema`` response format, when the
        server behind ``base_url`` applies one."""
        return self._config.supports_response_schema

    def _sampling_kwargs(self) -> dict[str, Any]:
        """The output cap and the temperature, as the endpoint takes them for
        the model: on OpenAI's own, the cap as ``max_completion_tokens`` where
        ``max_tokens`` is refused, and no temperature where only the default is
        taken, as :class:`~roomkit.providers.openai.OpenAIConfig` profiles them.
        """
        model, base_url = self._config.model, self._config.base_url
        cap = "max_completion_tokens" if refuses_max_tokens(model, base_url) else "max_tokens"
        kwargs: dict[str, Any] = {cap: self._config.max_tokens}
        if not refuses_custom_temperature(model, base_url):
            kwargs["temperature"] = self._config.temperature
        return kwargs

    async def analyze_frame(
        self,
        frame: VideoFrame,
        *,
        prompt: str | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> VisionResult:
        """Analyze a video frame via the OpenAI-compatible vision API.

        Encodes the frame as JPEG, sends it as a base64 image in a
        chat completion request, and parses the response.

        Args:
            frame: The video frame (raw_rgb24, raw_bgr24, or encoded).
            prompt: Optional prompt override (defaults to config prompt).
            response_schema: JSON Schema the description must satisfy.

        Returns:
            VisionResult with the model's description.
        """
        if response_schema is not None:
            check_schema_request(
                response_schema, supported=self.supports_response_schema, provider="openai-vision"
            )
        extra: dict[str, Any] = {}
        if response_schema is not None:
            extra["response_format"] = json_schema_format(response_schema)

        response = await self._get_client().chat.completions.create(
            model=self._config.model,
            messages=self._messages(frame, prompt or self._config.prompt),
            **self._sampling_kwargs(),
            **extra,
        )

        choice = response.choices[0]
        description = choice.message.content or ""
        # Thinking blocks that leak through (Qwen3, DeepSeek-R1) are no part of
        # the description, one the output cap cut before its close included.
        description = extract_think_tags(description)[1].strip()
        if response_schema is not None:
            check_schema_answer(
                description,
                schema=response_schema,
                provider="openai-vision",
                refusal=choice_refusal(choice),
                finish_reason=chat_finish_reason(choice.finish_reason),
            )

        return VisionResult(
            description=description,
            metadata={
                "model": self._config.model,
                "usage": {
                    "prompt_tokens": getattr(response.usage, "prompt_tokens", None),
                    "completion_tokens": getattr(response.usage, "completion_tokens", None),
                },
            },
        )

    def _messages(self, frame: VideoFrame, prompt: str) -> list[dict[str, Any]]:
        """The one user message: the prompt, then the frame as a base64 JPEG."""
        image_b64 = frame_to_jpeg_base64(frame)
        return [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_b64}",
                            "detail": self._config.detail,
                        },
                    },
                ],
            }
        ]

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None
