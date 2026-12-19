"""Direct GPT-Live call with an optional camera. Run locally with OPENAI_API_KEY.

uv run --extra realtime-openai --with fastapi --with uvicorn python examples/openai_live_webrtc.py
Open http://127.0.0.1:8787. This loopback demo has no accounts or room hooks.
Authenticate and rate-limit users before exposing signaling to other machines.
"""

from __future__ import annotations

import os
from pathlib import Path

import httpx2
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from roomkit.providers.openai import HostedReasoning, OpenAILiveProvider
from roomkit.voice.realtime import WebRTCOffer

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
ORIGIN = "http://127.0.0.1:8787"


@app.get("/")
async def index() -> HTMLResponse:
    return HTMLResponse(
        Path(__file__).with_suffix(".html").read_text(),
        headers={"Content-Security-Policy": "frame-ancestors 'none'"},
    )


@app.post("/session")
async def negotiate(request: Request) -> JSONResponse:
    if request.headers.get("origin") != ORIGIN or request.headers.get("host") != "127.0.0.1:8787":
        raise HTTPException(403)
    if request.headers.get("content-type") != "application/sdp":
        raise HTTPException(415)
    length = request.headers.get("content-length", "")
    if not length.isdecimal() or not 0 < int(length) <= 65536:
        raise HTTPException(413)
    try:
        offer = WebRTCOffer((await request.body()).decode(), video=True)
    except ValueError:
        raise HTTPException(400, "Invalid camera offer") from None
    provider = OpenAILiveProvider(
        api_key=os.environ["OPENAI_API_KEY"],
        model="gpt-live-1.2",
        delegation=HostedReasoning(model="gpt-6.3-astra"),
    )
    try:
        answer = await provider.negotiate_webrtc(
            offer,
            system_prompt="Answer briefly in the caller's language. Ask if a detail is unclear.",
        )
        return JSONResponse(
            {"sdp": answer.sdp, "session_id": answer.session_id},
            headers={"Cache-Control": "private, no-store"},
        )
    except (ValueError, RuntimeError, httpx2.HTTPError, TimeoutError):
        raise HTTPException(502, "WebRTC negotiation failed") from None
    finally:
        await provider.close()


if __name__ == "__main__":
    import uvicorn

    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY before starting the example.")
    uvicorn.run(app, host="127.0.0.1", port=8787)
