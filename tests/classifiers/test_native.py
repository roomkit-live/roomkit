"""Exercise the SDK constructors without any vendor package or external service."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

import pytest

from roomkit import (
    ClassifierError,
    GeminiClassifier,
    JevClassifier,
    OpenAIClassifier,
    SystemOneClassifier,
    YesNoQuestion,
)

QUESTIONS = {"answered": YesNoQuestion("Was the question answered?")}


@pytest.mark.parametrize("vendor", ["openai", "gemini", "jev", "system_one"])
async def test_native_classifier_works_without_a_vendor_sdk(
    vendor: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("roomkit_providers")
    for name in ("openai", "google.genai.decisions", "typesafe_sdk"):
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setenv("OPENAI_API_KEY", "local-test")
    classifier = {
        "openai": lambda: OpenAIClassifier(),
        "gemini": lambda: GeminiClassifier("local-test"),
        "jev": lambda: JevClassifier("local-test"),
        "system_one": lambda: SystemOneClassifier("http://127.0.0.1:1", model="d1"),
    }[vendor]()
    await classifier.close()
    with pytest.raises(ClassifierError, match="closed"):
        await classifier.classify("test", QUESTIONS)


@pytest.mark.parametrize(
    ("vendor", "gateway"),
    [("openai", "OPENAI_BASE_URL"), ("gemini", "GOOGLE_GEMINI_BASE_URL")],
)
def test_classifier_cannot_silently_bypass_an_application_gateway(
    vendor: str, gateway: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(gateway, "https://example.invalid")
    with pytest.raises(ValueError, match=gateway):
        (OpenAIClassifier if vendor == "openai" else GeminiClassifier)("local-test")


@pytest.mark.parametrize("vendor", ["system_one", "jev"])
async def test_native_decision_round_trip(vendor: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("roomkit_providers")
    requests: list[tuple[bytes, dict[str, Any]]] = []

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            headers = (await reader.readuntil(b"\r\n\r\n")).lower()
            length = int(headers.split(b"content-length:")[1].splitlines()[0])
            requests.append((headers, json.loads(await reader.readexactly(length))))
            body = json.dumps(
                {
                    "model": "local",
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                    "answers": {"answered": {"type": "noul", "noul": 0.85}},
                }
            ).encode()
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode()
                + body
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    monkeypatch.setenv("TYPESAFE_API_KEY", "unrelated")
    async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        monkeypatch.setenv("TYPESAFE_BASE_URL", url)
        classifier = (
            SystemOneClassifier(url, model="local")
            if vendor == "system_one"
            else JevClassifier("local-test", model="local")
        )
        try:
            answers = await classifier.classify({"last": "Done"}, QUESTIONS)
        finally:
            await classifier.close()
    assert answers.yes("answered") == 0.85
    [(headers, data)] = requests
    assert b"post /v1/systemone " in headers
    assert b"unrelated" not in headers
    if vendor == "system_one":
        assert b"authorization:" not in headers
    else:
        assert b"authorization: bearer local-test" in headers
    assert data["model"] == "local"
    assert data["state"] == {"last": "Done"}
    assert data["questions"]["answered"]["instructions"] == "Was the question answered?"
