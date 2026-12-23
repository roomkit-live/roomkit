"""Lazy access to the native image analysis clients."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from roomkit.providers._native_media import media_client
from roomkit.video.video_frame import VideoFrame
from roomkit.video.vision.base import VisionProvider, VisionResult

if TYPE_CHECKING:
    import httpx2


class NativeVision(VisionProvider):
    """Keep the SDK's frame API and load the native provider only for an analysis."""

    _vendor: str
    _name: str
    _config: Any
    _transport: httpx2.AsyncBaseTransport | None = None
    _client: VisionProvider | None = None

    def _get_client(self) -> VisionProvider:
        if self._client is None:
            self._client = media_client(
                "vision", self._vendor, self._name, self._config, self._transport
            )
        return self._client

    @property
    def name(self) -> str:
        return f"{self._vendor}-vision:{self._config.model}"

    @property
    def supports_response_schema(self) -> bool:
        return bool(getattr(self._config, "supports_response_schema", True))

    async def analyze_frame(
        self,
        frame: VideoFrame,
        *,
        prompt: str | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> VisionResult:
        return await self._get_client().analyze_frame(
            frame, prompt=prompt, response_schema=response_schema
        )

    async def close(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            await client.close()
