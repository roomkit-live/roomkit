"""Every Gemini Developer API client calls v1beta.

google-genai 3.0 made v1 its default version. The Live API, the voices
endpoint and the Decisions API answer 404 there (probed on the live API on
2026-11-12): a voice the store holds read as missing, and a Live session could
not open. A client RoomKit builds names v1beta, whatever the SDK's default.
"""

from __future__ import annotations

from typing import Any

import pytest

genai_live = pytest.importorskip("google.genai.live")

from roomkit.providers.gemini import GeminiLiveProvider  # noqa: E402
from roomkit.voice.base import VoiceSession  # noqa: E402


async def test_a_live_session_opens_on_v1beta(monkeypatch: pytest.MonkeyPatch) -> None:
    dialled: list[str] = []

    def refuse(uri: str, **kwargs: Any) -> Any:
        dialled.append(uri)
        raise ConnectionRefusedError("refused by the test")

    monkeypatch.setattr(genai_live, "ws_connect", refuse)
    provider = GeminiLiveProvider(api_key="k")
    session = VoiceSession(id="s1", room_id="r", participant_id="p", channel_id="rt")
    with pytest.raises(ConnectionRefusedError):
        await provider.connect(session)
    assert len(dialled) == 1
    assert ".generativelanguage.v1beta.GenerativeService.BidiGenerateContent" in dialled[0]
