"""A combined audio/video backend's calls, from INVITE to BYE (RFC §12.8.3).

The backend's own lifecycle is the call's, with or without video; its
``video`` facet reports the video of the calls that negotiated it. A channel
reports each once: ``ON_SESSION_STARTED`` for the call,
``ON_VIDEO_SESSION_STARTED`` and ``ON_VIDEO_SESSION_ENDED`` for its video.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any
from unittest.mock import ANY, MagicMock, patch

import pytest

from roomkit import AudioVideoChannel, HookExecution, HookTrigger, RoomKit
from roomkit.video.backends.av import AudioVideoBackend
from roomkit.video.backends.base import VideoBackend
from roomkit.voice.realtime.mock import MockRealtimeProvider
from roomkit.voice.stt.mock import MockSTTProvider
from roomkit.voice.tts.mock import MockTTSProvider
from tests.test_sip_video_backend import (
    _FakeCall,
    _make_sdp_offer,
    _mock_aiosipua,
    _mock_rtp_bridge,
    _mock_video_bridge,
)

ROOM = "room-1"


def _sip_backend() -> Any:
    with (
        patch("roomkit.voice.backends.sip.import_aiosipua", return_value=_mock_aiosipua()),
        patch(
            "roomkit.voice.backends.sip.import_rtp_bridge",
            return_value=_mock_rtp_bridge(None),
        ),
        patch(
            "roomkit.video.backends.sip._import_video_bridge",
            return_value=_mock_video_bridge(),
        ),
    ):
        from roomkit.video.backends.sip import SIPVideoBackend

        return SIPVideoBackend(
            local_sip_addr=("127.0.0.1", 5060),
            local_rtp_ip="10.0.0.5",
            rtp_port_start=10000,
            rtp_port_end=10100,
        )


async def _room_answering_calls() -> tuple[RoomKit, AudioVideoChannel, Any, dict[str, list]]:
    backend = _sip_backend()
    kit = RoomKit()
    av = AudioVideoChannel("av", stt=MockSTTProvider(), tts=MockTTSProvider(), backend=backend)
    kit.register_channel(av)
    await kit.create_room(room_id=ROOM)
    await kit.attach_channel(ROOM, "av")

    fired: dict[str, list] = {"call": [], "video_started": [], "video_ended": []}
    for trigger, key in (
        (HookTrigger.ON_SESSION_STARTED, "call"),
        (HookTrigger.ON_VIDEO_SESSION_STARTED, "video_started"),
        (HookTrigger.ON_VIDEO_SESSION_ENDED, "video_ended"),
    ):

        async def record(event: Any, ctx: Any, key: str = key) -> None:
            fired[key].append(event.session.id)

        kit.hook(trigger, execution=HookExecution.ASYNC)(record)

    # Joined after the INVITE was answered: the call is reported live before
    # it is bound, as on a real SIP call.
    @backend.on_call
    async def join(session: Any) -> None:
        await kit.join(ROOM, "av", session=session)

    return kit, av, backend, fired


async def _invite(backend: Any, *, has_video: bool) -> _FakeCall:
    # Its ACK has landed, which a hang-up waits for before it sends its BYE.
    dialog = MagicMock(state=ANY)
    call = _FakeCall(sdp_offer=_make_sdp_offer(has_video=has_video), dialog=dialog)
    await backend._handle_invite(call)
    return call


def _bye(backend: Any, call: _FakeCall) -> None:
    backend._handle_bye(call, object())


async def _until(ready: Callable[[], bool]) -> None:
    """Until *ready*: the hooks run on their own, the BYE's teardown too. A
    few more loop turns let a second report scheduled alongside show."""
    async with asyncio.timeout(2):
        while not ready():
            await asyncio.sleep(0.005)
    for _ in range(10):
        await asyncio.sleep(0)


def test_an_av_backend_is_a_voice_backend_whose_video_is_a_facet() -> None:
    backend = _sip_backend()
    assert isinstance(backend, AudioVideoBackend)
    assert not isinstance(backend, VideoBackend)
    assert isinstance(backend.video, VideoBackend)


async def test_an_audio_only_call_starts_and_ends_without_video() -> None:
    kit, av, backend, fired = await _room_answering_calls()
    call = await _invite(backend, has_video=False)
    await _until(lambda: bool(fired["call"]))
    assert fired["call"] == ["session-1"]
    assert "session-1" in av._session_bindings

    _bye(backend, call)
    await _until(lambda: "session-1" not in av._session_bindings)

    # The BYE unbinds the call: binding, pipeline and STT go with it.
    assert "session-1" not in av._session_bindings
    assert fired["video_started"] == fired["video_ended"] == []
    await kit.close()


async def test_a_call_with_video_reports_the_call_and_its_video_once_each() -> None:
    kit, av, backend, fired = await _room_answering_calls()
    call = await _invite(backend, has_video=True)
    await _until(lambda: bool(fired["call"] and fired["video_started"]))
    assert fired["call"] == ["session-1"]
    assert fired["video_started"] == ["session-1"]
    assert backend.video.get_session("session-1") is not None

    _bye(backend, call)
    await _until(lambda: bool(fired["video_ended"]))

    assert fired["video_ended"] == ["session-1"]
    assert "session-1" not in av._session_bindings
    assert backend.video.get_session("session-1") is None
    assert fired["call"] == ["session-1"] and fired["video_started"] == ["session-1"]
    await kit.close()


@pytest.mark.parametrize("how", ["pulled", "named before", "named after"])
async def test_a_call_keeps_its_video_when_its_room_or_channel_is_set(how: str) -> None:
    """A SIP call is answered in the room its INVITE names, on the channel
    "voice". Joined by ``session_id``, or named by the host for kit.leave(),
    which finds the channel by it, it is the same call and the same video."""
    kit, av, backend, fired = await _room_answering_calls()
    frames: list[Any] = []
    av.add_video_media_tap(lambda video, frame: frames.append(video))

    @backend.on_call
    async def join(call: Any) -> None:
        if how == "pulled":
            await kit.join(ROOM, "av", metadata={"session_id": call.id})
            return
        if how == "named before":
            call.channel_id = "av"
        await kit.join(ROOM, "av", session=call)
        call.channel_id = "av"

    try:
        await _invite(backend, has_video=True)
        await _until(lambda: bool(fired["call"]))
        backend._video_call_sessions["session-1"].on_frame(b"\x65\x00\x01", 90000, True)
        video = backend.video.get_session("session-1")
        assert frames == [video]
        assert fired["video_started"] == ["session-1"]
        if how == "pulled":
            assert backend.video.list_sessions(ROOM) == [video]
            assert video.channel_id == "av"

        await kit.leave(backend.get_session("session-1"))
        await _until(lambda: bool(fired["video_ended"]))
        assert fired["video_ended"] == ["session-1"]
    finally:
        await kit.close()


async def test_a_call_the_channel_ends_reports_its_video_ended_once() -> None:
    kit, av, backend, fired = await _room_answering_calls()
    await _invite(backend, has_video=True)
    await _until(lambda: bool(fired["video_started"]))
    session = backend.get_session("session-1")

    await av.disconnect_session(session, ROOM)
    await _until(lambda: bool(fired["video_ended"]))

    assert fired["video_ended"] == ["session-1"]
    assert "session-1" not in av._session_bindings
    await kit.close()


@pytest.mark.parametrize("has_video", [False, True])
async def test_a_call_takes_over_the_id_of_one_the_host_hung_up(has_video: bool) -> None:
    """The caller chooses the id (X-Session-ID), and a hang-up through the
    backend reports no disconnect: the channel still holds the ended call."""
    kit, av, backend, fired = await _room_answering_calls()
    over: list[str] = []

    @kit.on("voice_session_ended")
    async def record(event: Any) -> None:
        over.append(event.room_id)

    @backend.on_call
    async def answer(call: Any) -> None: ...

    await kit.create_room(room_id="next")
    await kit.attach_channel("next", "av")
    try:
        for room_id in (ROOM, "next"):
            await _invite(backend, has_video=has_video)
            call = backend.get_session("session-1")
            await kit.join(room_id, "av", session=call)
            await _until(lambda n=1 + (room_id == "next"): len(fired["call"]) == n)
            if room_id == ROOM:
                await backend.disconnect(call)

        assert av.resolve_trace_room("session-1") == "next"
        assert over == [ROOM]
        assert fired["video_started"] == ["session-1"] * 2 * has_video
        assert fired["video_ended"] == ["session-1"] * has_video
    finally:
        await kit.close()


@pytest.mark.parametrize("has_video", [False, True])
async def test_the_realtime_bridge_lets_a_call_go_on_its_bye(has_video: bool) -> None:
    from roomkit.voice.realtime.bridge import RealtimeAVBridge

    backend = _sip_backend()
    bridge = RealtimeAVBridge(MockRealtimeProvider(), backend)
    call = await _invite(backend, has_video=has_video)
    await _until(lambda: "session-1" in bridge._calls)

    _bye(backend, call)
    await _until(lambda: bridge._calls == {})
    await bridge.close()


async def test_only_the_video_facet_exposes_the_calls_video_api() -> None:
    backend = _sip_backend()
    await _invite(backend, has_video=True)
    await _until(lambda: backend.video.get_session("session-1") is not None)

    for name in (
        "on_video_received",
        "add_video_tap",
        "get_video_session",
        "list_video_sessions",
        "send_video",
        "send_video_sync",
        "request_keyframe",
        "set_video_passthrough",
        "video_capabilities",
    ):
        assert not hasattr(backend, name), name

    video = backend.video
    assert video.list_sessions(ROOM) == [video.get_session("session-1")]
    await backend.close()
