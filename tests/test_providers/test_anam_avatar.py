"""Tests for AnamAvatarProvider (providers/anam/avatar.py)."""

from __future__ import annotations

import asyncio
import contextlib
import sys
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import roomkit.providers.anam.avatar as anam_avatar
from roomkit.providers.anam.avatar import AnamAvatarProvider
from roomkit.providers.anam.config import AnamConfig
from tests.private_module import load_private_copy


def _build_mock_anam() -> MagicMock:
    """Build a mock anam module."""
    mock_anam = MagicMock()
    mock_anam.PersonaConfig = MagicMock(return_value=SimpleNamespace())
    mock_anam.AnamClient = MagicMock(return_value=MagicMock())
    mock_anam.AgentAudioInputConfig = MagicMock(return_value=SimpleNamespace())
    return mock_anam


class _AnamSessions:
    """A fake anam SDK: it counts the sessions opened and closed and the video
    streams still read; a frame shown reaches the last session's stream. It
    keeps the persona each client was given. ``hold("open")`` holds the next
    connection, ``hold("end")`` the next end of a video stream, until
    ``release()``; ``held`` is set once one is held."""

    def __init__(self) -> None:
        self.opened = 0
        self.closed = 0
        self.reading = 0
        self.personas: list[dict[str, Any]] = []
        self.held = asyncio.Event()
        self._holding: str | None = None
        self._released = asyncio.Event()
        self._streams: list[asyncio.Queue[Any]] = []
        self._contexts: list[Any] = []

    def sdk(self) -> SimpleNamespace:
        return SimpleNamespace(
            PersonaConfig=lambda **fields: fields,
            AnamClient=self._client,
            AgentAudioInputConfig=lambda **fields: fields,
        )

    def hold(self, step: str) -> None:
        self._holding = step

    def release(self) -> None:
        self._released.set()

    async def _wait_if_held(self, step: str) -> None:
        if self._holding == step:
            self._holding = None
            self.held.set()
            await self._released.wait()

    def _client(self, *, api_key: str, persona_config: dict[str, Any]) -> SimpleNamespace:
        self.personas.append(persona_config)
        return SimpleNamespace(connect=self._kept_connection)

    def _kept_connection(self) -> Any:
        """A connection held here, so that only the provider's exit, never
        the garbage collector, closes its session."""
        context = self._connect()
        self._contexts.append(context)
        return context

    @contextlib.asynccontextmanager
    async def _connect(self) -> AsyncIterator[SimpleNamespace]:
        await self._wait_if_held("open")
        self.opened += 1
        stream: asyncio.Queue[Any] = asyncio.Queue()
        self._streams.append(stream)
        try:
            yield SimpleNamespace(
                create_agent_audio_input_stream=lambda _: SimpleNamespace(),
                video_frames=lambda: self._read(stream),
            )
        finally:
            self.closed += 1

    async def _read(self, stream: asyncio.Queue[Any]) -> AsyncIterator[Any]:
        self.reading += 1
        try:
            while True:
                yield await stream.get()
        finally:
            self.reading -= 1
            await self._wait_if_held("end")

    def show_frame(self) -> None:
        pixels = SimpleNamespace(tobytes=lambda: bytes(2 * 2 * 3))
        frame = SimpleNamespace(to_ndarray=lambda format: pixels, width=2, height=2)
        self._streams[-1].put_nowait(frame)


class TestAnamAvatarProvider:
    def _make_config(self) -> AnamConfig:
        return AnamConfig(api_key="test-key", avatar_id="av-1")

    def test_constructor(self) -> None:
        mock_anam = _build_mock_anam()
        fakes = {"anam": mock_anam}
        with patch.dict(sys.modules, fakes):
            mod = load_private_copy("roomkit.providers.anam.avatar", fakes)

            provider = mod.AnamAvatarProvider(self._make_config())
            assert provider.name == "anam-cloud"
            assert provider.fps == 25
            assert provider.is_started is False
            assert provider.is_async is True

    def test_custom_fps(self) -> None:
        mock_anam = _build_mock_anam()
        fakes = {"anam": mock_anam}
        with patch.dict(sys.modules, fakes):
            mod = load_private_copy("roomkit.providers.anam.avatar", fakes)

            provider = mod.AnamAvatarProvider(self._make_config(), video_fps=30)
            assert provider.fps == 30

    def test_on_video_callback_registration(self) -> None:
        mock_anam = _build_mock_anam()
        fakes = {"anam": mock_anam}
        with patch.dict(sys.modules, fakes):
            mod = load_private_copy("roomkit.providers.anam.avatar", fakes)

            provider = mod.AnamAvatarProvider(self._make_config())
            cb = MagicMock()
            provider.on_video(cb)
            assert cb in provider._video_callbacks

    @pytest.mark.parametrize(
        ("calls", "opened"),
        [
            ([], 0),
            (["start"], 1),
            # Nothing a second start is given would change the session.
            (["start", "start"], 1),
            (["start", "stop", "start"], 2),
        ],
        ids=["never-started", "started", "started-twice", "restarted"],
    )
    async def test_stop_ends_every_session_however_it_was_started(
        self, calls: list[str], opened: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sessions = _AnamSessions()
        monkeypatch.setattr(anam_avatar, "_anam_mod", sessions.sdk())
        provider = AnamAvatarProvider(self._make_config())
        shown = asyncio.Event()
        provider.on_video(lambda frame: shown.set())
        for call in calls:
            if call == "start":
                await provider.start(b"")
            else:
                await provider.stop()
        if calls:
            # The session started last shows its video.
            sessions.show_frame()
            await asyncio.wait_for(shown.wait(), 1)

        await provider.stop()

        assert provider.is_started is False
        assert sessions.opened == sessions.closed == opened
        assert sessions.reading == 0

    @pytest.mark.parametrize(
        ("story", "opened", "started"),
        [
            ("two-starts", 1, True),
            ("stop-during-start", 1, False),
            ("start-during-stop", 2, True),
        ],
    )
    async def test_concurrent_starts_and_stops_leave_no_session_open(
        self, story: str, opened: int, started: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """start() and stop() run one at a time (RMK-2390): two starts at
        once opened two sessions, a stop during a start left the session it
        opened running, and a start during a stop had the stop close the
        new session in place of the old one."""
        sessions = _AnamSessions()
        monkeypatch.setattr(anam_avatar, "_anam_mod", sessions.sdk())
        provider = AnamAvatarProvider(self._make_config())
        if story == "start-during-stop":
            await provider.start(b"")
            sessions.hold("end")
            first, then = provider.stop(), provider.start(b"")
        else:
            sessions.hold("open")
            first = provider.start(b"")
            then = provider.start(b"") if story == "two-starts" else provider.stop()
        running = asyncio.create_task(first)
        await asyncio.wait_for(sessions.held.wait(), 1)
        following = asyncio.create_task(then)
        await asyncio.sleep(0)
        sessions.release()
        await asyncio.wait_for(asyncio.gather(running, following), 1)

        assert provider.is_started is started
        assert sessions.reading == int(started)
        await provider.stop()
        assert sessions.opened == sessions.closed == opened
        assert sessions.reading == 0

    @pytest.mark.parametrize("llm_id", [None, "llm-1"])
    async def test_the_persona_is_passthrough_with_the_fields_configured(
        self, llm_id: str | None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sessions = _AnamSessions()
        monkeypatch.setattr(anam_avatar, "_anam_mod", sessions.sdk())
        config = AnamConfig(api_key="test-key", avatar_id="av-1", llm_id=llm_id)
        provider = AnamAvatarProvider(config)

        await provider.start(b"")
        await provider.stop()

        expected = {"enable_audio_passthrough": True, "avatar_id": "av-1"}
        assert sessions.personas == [expected | ({"llm_id": llm_id} if llm_id else {})]

    def test_feed_audio_when_not_started(self) -> None:
        mock_anam = _build_mock_anam()
        fakes = {"anam": mock_anam}
        with patch.dict(sys.modules, fakes):
            mod = load_private_copy("roomkit.providers.anam.avatar", fakes)

            provider = mod.AnamAvatarProvider(self._make_config())
            result = provider.feed_audio(b"\x00" * 100)
            assert result == []
