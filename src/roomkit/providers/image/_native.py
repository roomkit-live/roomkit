"""Compatibility constructors for image providers backed by roomkit-providers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel

from roomkit.providers._native_media import media_client
from roomkit.providers.ai.base import AIImagePart
from roomkit.providers.image.base import ImageProgressCallback, ImageProvider, ImageResult
from roomkit.providers.image.options import ImageOptions

if TYPE_CHECKING:
    import httpx2


class NativeImage(ImageProvider):
    """Keep SDK configurations and offline model discovery available without a wheel."""

    _client: ImageProvider

    def _bind(
        self,
        config: BaseModel,
        expected: type[BaseModel],
        vendor: str,
        name: str,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        if type(config) is not expected:
            config = expected.model_validate(
                {k: getattr(config, k) for k in expected.model_fields}
            )
        self._client = media_client("image", vendor, name, config, transport)

    @property
    def model_name(self) -> str:
        return self._client.model_name

    @property
    def supports_editing(self) -> bool:
        return self._client.supports_editing

    async def generate(
        self,
        prompt: str,
        *,
        size: str | None = None,
        n: int = 1,
        reference_images: list[AIImagePart] | None = None,
    ) -> list[ImageResult]:
        return await self._client.generate(
            prompt, size=size, n=n, reference_images=reference_images
        )

    async def generate_with_options(
        self,
        prompt: str,
        *,
        size: str | None = None,
        n: int = 1,
        reference_images: list[AIImagePart] | None = None,
        options: ImageOptions | None = None,
        mask: AIImagePart | None = None,
        on_progress: ImageProgressCallback | None = None,
    ) -> list[ImageResult]:
        return await self._client.generate_with_options(
            prompt,
            size=size,
            n=n,
            reference_images=reference_images,
            options=options,
            mask=mask,
            on_progress=on_progress,
        )

    async def close(self) -> None:
        await self._client.close()
