"""In-memory HTTP endpoint for the SDK's native image providers."""

from __future__ import annotations

import json
from email import policy
from email.parser import BytesParser
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx2


def _payload(reply: Any) -> Any:
    """Serialize fixture records as they appear in the image API response."""
    if isinstance(reply, SimpleNamespace) and hasattr(reply, "output_image"):
        data = vars(reply).copy()
        image = data.pop("output_image")
        data.setdefault("id", "sample")
        if image is not None:
            content = [{"type": "image", **vars(image)}]
            data.setdefault("steps", []).append({"type": "model_output", "content": content})
        reply = data
    return json.loads(json.dumps(reply, default=vars))


class ImageWire:
    def __init__(self) -> None:
        self.requests: list[httpx2.Request] = []
        self.reply: Any = None

    async def receive(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        item = self.reply.pop(0) if isinstance(self.reply, list) else self.reply
        if callable(item):
            item = await item()
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, httpx2.Response):
            return item
        assert item is not None, "unexpected HTTP request"
        body = _payload(item)
        request_id = body.pop("_request_id", None)
        headers = {"x-request-id": request_id} if request_id else {}
        return httpx2.Response(200, json=body, headers=headers)

    @property
    def body(self) -> dict[str, Any]:
        request = self.requests[-1]
        mime = request.headers["content-type"]
        if mime.startswith("application/json"):
            return json.loads(request.content)
        assert mime.startswith("multipart/form-data")
        message = BytesParser(policy=policy.default).parsebytes(
            f"Content-Type: {mime}\r\n\r\n".encode() + request.content
        )
        fields: dict[str, Any] = {}
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if part.get_filename():
                upload = (
                    part.get_filename(),
                    part.get_payload(decode=True),
                    part.get_content_type(),
                )
                if name in {"image", "image[]"}:
                    fields.setdefault("image", []).append(upload)
                else:
                    fields[name] = upload
            else:
                fields[name] = part.get_content()
        return fields


def connected(build: Any, config: Any) -> Any:
    """Install the mock at the HTTP boundary, leaving the actual client intact."""
    wire = ImageWire()
    transport = httpx2.MockTransport(wire.receive)
    if build.__name__ == "GeminiImageProvider":
        # This SDK constructor predates the transport keyword.
        from roomkit_providers.image.gemini import GeminiImage

        with patch(
            "roomkit_providers.image.gemini.GeminiImage",
            lambda c: GeminiImage(c, transport=transport),
        ):
            provider = build(config)
    else:
        provider = build(config, transport=transport)
    provider.wire = wire
    return provider


def event(**data: Any) -> bytes:
    return b"data: " + json.dumps(data, default=vars).encode() + b"\n\n"
