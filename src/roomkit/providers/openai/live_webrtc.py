"""Server-side signaling for a direct GPT-Live peer."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx2

from roomkit.providers._url_refusal import masking_url_refusal_async
from roomkit.providers.openai.live_config import _CONNECT_TIMEOUT
from roomkit.voice.realtime.webrtc import WebRTCAnswer, WebRTCOffer


def require_h264(sdp: str) -> None:
    """Only a payload named by this video section can establish support."""
    payloads: list[str] = []
    for line in sdp.splitlines():
        if line.startswith("m="):
            payloads = line.split()[3:] if line.startswith("m=video ") else []
        elif payloads and line.startswith("a=rtpmap:"):
            mapping = line[9:].split()
            if len(mapping) == 2 and mapping[0] in payloads and mapping[1].upper() == "H264/90000":
                return
    raise ValueError("GPT-Live video requires H.264")


async def exchange(
    base_url: str, headers: dict[str, str], config: dict[str, Any], offer: WebRTCOffer
) -> WebRTCAnswer:
    """One POST starts the session. No redirect, retry or session.start event."""
    scheme, separator, host = base_url.partition("://")
    if not separator or scheme not in ("wss", "ws", "https", "http"):
        raise ValueError("Invalid GPT-Live signaling URL")
    url = f"{scheme.replace('ws', 'http')}://{host}"
    body = {"session": config, "transport": {"type": "webrtc", "sdp": offer.sdp}}

    async def post() -> httpx2.Response:
        async with httpx2.AsyncClient(follow_redirects=False, timeout=_CONNECT_TIMEOUT) as client:
            return await client.post(url, headers=headers, json=body)

    async with asyncio.timeout(_CONNECT_TIMEOUT):
        response = await masking_url_refusal_async(post)
    if not response.is_success:
        raise RuntimeError(f"GPT-Live WebRTC signaling failed (HTTP {response.status_code})")
    try:
        result = response.json()
        transport = result["transport"]
        if transport["type"] != "webrtc":
            raise ValueError
        answer = offer.accept(result["session"]["id"], transport["sdp"])
        if offer.video:
            require_h264(answer.sdp)
    except (TypeError, KeyError, ValueError):
        raise RuntimeError("Invalid GPT-Live WebRTC answer") from None
    return answer
