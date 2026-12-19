"""Caller-owned WebRTC peers. Signaling is the only server-side operation."""

from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest

from roomkit.providers.openai import HostedReasoning, OpenAILiveProvider
from roomkit.voice.realtime import WebRTCOffer

AUDIO = "v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\na=sendrecv\r\n"
DATA = "m=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\n"
VIDEO = "m=video 9 UDP/TLS/RTP/SAVPF 96 98\r\na=sendonly\r\na=rtpmap:98 H264/90000\r\n"
OFFER = AUDIO + VIDEO + DATA
ANSWER = OFFER.replace("sendonly", "recvonly")


def provider(model: str = "gpt-live-1.2") -> OpenAILiveProvider:
    return OpenAILiveProvider(
        api_key="private",
        base_url="wss://peer.test/v1/live/sessions",
        model=model,
        delegation=HostedReasoning(model="backend"),
    )


@pytest.mark.parametrize("video", [False, True])
def test_bundle_only_sections_are_offered_not_disabled(video: bool) -> None:
    """Firefox with bundlePolicy "max-bundle" gives port 0 to every section but the first."""
    bundled = (VIDEO if video else "") + DATA
    bundled = bundled.replace(" 9 UDP", " 0 UDP")
    marked = bundled.replace("SAVPF 96 98\r\n", "SAVPF 96 98\r\na=bundle-only\r\n")
    marked += "a=bundle-only\r\n"
    offer = WebRTCOffer(AUDIO + marked, video=video)
    answer = ANSWER if video else AUDIO + DATA
    assert offer.accept("s", answer).sdp == answer
    with pytest.raises(ValueError, match="Disabled"):
        WebRTCOffer(AUDIO + bundled, video=video)
    with pytest.raises(ValueError, match="Disabled"):
        offer.accept("s", (AUDIO + marked).replace("sendonly", "recvonly"))


@pytest.mark.parametrize("video", [False, True])
async def test_exchange(monkeypatch: pytest.MonkeyPatch, video: bool) -> None:
    sent = []
    offer = WebRTCOffer(OFFER if video else AUDIO + DATA, video=video)
    answer = ANSWER if video else AUDIO + DATA

    async def post(self: Any, url: str, **kwargs: Any) -> httpx2.Response:
        assert url == "https://peer.test/v1/live/sessions"
        assert kwargs["headers"]["Authorization"] == "Bearer private"
        sent.append(kwargs["json"])
        return httpx2.Response(
            201,
            json={
                "session": {"id": "s", "instructions": "private"},
                "transport": {"type": "webrtc", "sdp": answer},
            },
        )

    monkeypatch.setattr(httpx2.AsyncClient, "post", post)
    live = provider()
    result = await live.negotiate_webrtc(
        offer, voice="senda", system_prompt="Observe.", provider_config={"speech_eagerness": "low"}
    )
    assert (result.session_id, result.sdp) == ("s", answer)
    assert "rtpmap" not in repr(offer) + repr(result)
    assert len(sent) == 1
    assert sent[0]["transport"] == {"type": "webrtc", "sdp": offer.sdp}
    config = sent[0]["session"]
    assert config["model"] == "gpt-live-1.2"
    assert config["audio"] == {"output": {"voice": "senda"}}
    assert config["instructions"] == "Observe."
    assert config["speech_eagerness"] == "low"
    assert config["delegation"]["responses"]["model"] == "backend"
    assert "private" not in json.dumps(sent)
    assert not live._states


async def test_video_refused_before_exchange(monkeypatch: pytest.MonkeyPatch) -> None:
    async def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("unexpected signaling request")

    monkeypatch.setattr(httpx2.AsyncClient, "post", unexpected)
    offer = WebRTCOffer(OFFER, video=True)
    with pytest.raises(ValueError, match="1.2"):
        await provider("gpt-live-1.1").negotiate_webrtc(offer)
    for bad in [
        OFFER.replace("H264", "VP8"),
        OFFER.replace("rtpmap:98", "rtpmap:99"),
        OFFER.replace("H264", "VP8") + "a=rtpmap:98 H264/90000\r\n",
    ]:
        with pytest.raises(ValueError, match="H.264"):
            await provider().negotiate_webrtc(WebRTCOffer(bad, video=True))
    with pytest.raises(ValueError, match="codecs"):
        await provider().negotiate_webrtc(offer, provider_config={"codec": "pcm"})


@pytest.mark.parametrize("status", [201, 307, 401, 500])
async def test_no_fallback_or_error_body(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    count = 0

    async def post(*args: Any, **kwargs: Any) -> httpx2.Response:
        nonlocal count
        count += 1
        return httpx2.Response(
            status,
            json={
                "session": {"id": "s"},
                "transport": {"sdp": ANSWER.replace("H264", "VP8"), "type": "webrtc"},
                "error": "private",
            },
        )

    monkeypatch.setattr(httpx2.AsyncClient, "post", post)
    with pytest.raises(RuntimeError, match="WebRTC") as error:
        await provider().negotiate_webrtc(WebRTCOffer(OFFER, video=True))
    assert "private" not in str(error.value)
    assert count == 1
