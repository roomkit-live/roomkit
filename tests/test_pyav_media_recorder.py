"""Tests for PyAV-based room-level media recorder."""

from __future__ import annotations

import os
import tomllib
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from packaging.requirements import Requirement

from roomkit import RoomKit, VideoChannel
from roomkit.recorder.base import (
    MediaRecordingConfig,
    RecordingTrack,
    RoomRecorderBinding,
)
from roomkit.video._annexb import split_annex_b
from roomkit.video.backends.mock import MockVideoBackend
from roomkit.video.video_frame import VideoFrame
from roomkit.voice.pipeline.recorder.base import RecordingEncryption

_ROOT = Path(__file__).parents[1]

av = pytest.importorskip("av")
np = pytest.importorskip("numpy")


def _get_recorder():
    from roomkit.recorder.pyav import PyAVMediaRecorder

    return PyAVMediaRecorder()


def _declared_config(**kwargs: Any) -> MediaRecordingConfig:
    """A config whose storage — a test's temp dir — is declared encrypted (RFC §17.6)."""
    return MediaRecordingConfig(storage_encrypted_at_rest=True, **kwargs)


class _ReversingEncryption(RecordingEncryption):
    """Stand-in cipher: the framework owns the *when*, the integrator the *how*."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    @property
    def name(self) -> str:
        return "reversing"

    def encrypt_file(self, path: str) -> str:
        self.calls.append(path)
        src = Path(path)
        dst = src.with_suffix(src.suffix + ".enc")
        dst.write_bytes(src.read_bytes()[::-1])
        src.unlink()
        return str(dst)


class _FailingEncryption(RecordingEncryption):
    @property
    def name(self) -> str:
        return "failing"

    def encrypt_file(self, path: str) -> str:
        raise RuntimeError("no key available")


def _record_one_second(config: MediaRecordingConfig):
    """Record one second of 16 kHz mono audio as lossless WAV, and stop."""
    recorder = _get_recorder()
    handle = recorder.on_recording_start(config)
    track = RecordingTrack(
        id="a1", kind="audio", channel_id="voice", codec="pcm_s16le", sample_rate=16000
    )
    recorder.on_track_added(handle, track)
    for i in range(50):
        recorder.on_data(handle, track, b"\x01\x02" * 320, float(i * 20))
    return recorder.on_recording_stop(handle)


@pytest.mark.parametrize("kind", ["video", "screen_share"])
@pytest.mark.parametrize("codec", ["raw_rgb24", "raw_bgr24", "raw_yuv420p", "raw_nv12"])
def test_red_track_keeps_its_color(tmp_path: Path, kind: str, codec: str) -> None:
    recorder = _get_recorder()
    handle = recorder.on_recording_start(_declared_config(storage=str(tmp_path)))
    track = RecordingTrack(
        id="picture", kind=kind, channel_id="camera", codec=codec, width=68, height=36
    )
    recorder.on_track_added(handle, track)
    area = 68 * 36
    red = {
        "raw_rgb24": bytes([255, 0, 0]) * area,
        "raw_bgr24": bytes([0, 0, 255]) * area,
        "raw_yuv420p": bytes([81]) * area + bytes([90]) * (area // 4) + bytes([240]) * (area // 4),
        "raw_nv12": bytes([81]) * area + bytes([90, 240]) * (area // 4),
    }
    recorder.on_data(handle, track, red[codec], 0.0)
    result = recorder.on_recording_stop(handle)
    assert result.size_bytes > 0
    with av.open(result.url) as container:
        rgb = next(container.decode(video=0)).to_ndarray(format="rgb24")
        r, g, b = rgb.mean(axis=(0, 1))
        assert r > 230 and g < 20 and b < 20, (r, g, b)


def test_close_encrypts_every_recording(tmp_path: Path) -> None:
    recorder = _get_recorder()
    cipher = _ReversingEncryption()
    config = MediaRecordingConfig(storage=str(tmp_path), encryption=cipher)
    track = RecordingTrack(id="voice", kind="audio", channel_id="voice")
    handles = [recorder.on_recording_start(config) for _ in range(2)]
    for handle in handles:
        recorder.on_track_added(handle, track)
        recorder.on_data(handle, track, bytes(6400), 0.0)
    recorder.close()
    assert not list(tmp_path.glob("*.mp4"))
    assert sorted(cipher.calls) == sorted(h.path for h in handles)


@pytest.mark.parametrize("camera", [True, False])
def test_stop_preserves_audio_from_an_ended_track(tmp_path: Path, camera: bool) -> None:
    recorder = _get_recorder()
    handle = recorder.on_recording_start(_declared_config(storage=str(tmp_path)))
    voice = RecordingTrack(id="voice", kind="audio", channel_id="voice", participant_id="speaker")
    recorder.on_track_added(handle, voice)
    if camera:
        recorder.on_track_added(
            handle, RecordingTrack(id="video", kind="video", channel_id="camera")
        )
    recorder.on_data(handle, voice, bytes(6400), 0.0)
    recorder.on_track_removed(handle, voice)
    recorder.on_track_added(handle, RecordingTrack(id="other", kind="audio", channel_id="voice"))
    result = recorder.on_recording_stop(handle)
    assert result.size_bytes > 0
    assert result.tracks == [voice]
    with av.open(result.url) as container:
        assert len(container.streams.audio) == 1
        assert sum(frame.samples for frame in container.decode(audio=0)) >= 3200


def _picture(codec: str, width: int, height: int, left: str, right: str) -> bytes:
    """A picture of two colours side by side, which a wrong width turns into
    stripes. Chroma planes round odd sizes up, as cameras pack them."""

    def plane(columns: int, rows: int, channel: int, values: dict[str, tuple[int, ...]]) -> Any:
        halves = [values[left][channel]] * (columns // 2)
        row = halves + [values[right][channel]] * (columns - len(halves))
        return np.tile(np.array(row, dtype=np.uint8), (rows, 1))

    if codec in {"raw_rgb24", "raw_bgr24"}:
        rgb = {"red": (255, 0, 0), "blue": (0, 0, 255)}
        order = (0, 1, 2) if codec == "raw_rgb24" else (2, 1, 0)
        return np.stack([plane(width, height, i, rgb) for i in order], axis=-1).tobytes()
    yuv = {"red": (81, 90, 240), "blue": (41, 240, 110)}
    luma = plane(width, height, 0, yuv)
    u, v = (plane((width + 1) // 2, (height + 1) // 2, i, yuv) for i in (1, 2))
    chroma = np.stack([u, v], axis=-1) if codec == "raw_nv12" else np.stack([u, v])
    return luma.tobytes() + chroma.tobytes()


def _sides(url: str) -> list[tuple[str, str]]:
    """The colours read on the left and right of each recorded picture."""

    def color(side: Any) -> str:
        r, b = side[..., 0], side[..., 2]
        if r.min() > 180 and b.max() < 80:
            return "red"
        return "blue" if b.min() > 180 and r.max() < 80 else "garbled"

    with av.open(url) as container:
        pictures = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    return [(color(picture[:, 2:24]), color(picture[:, 40:62])) for picture in pictures]


@pytest.mark.parametrize("codec", ["raw_rgb24", "raw_bgr24", "raw_yuv420p", "raw_nv12"])
@pytest.mark.parametrize("resized", [(32, 24), (48, 64), (65, 49)])
@pytest.mark.parametrize("file_waits", [False, True])
async def test_a_camera_that_changes_size_stays_in_the_call_and_the_recording(
    tmp_path: Path, codec: str, resized: tuple[int, int], file_waits: bool
) -> None:
    """The other participants and the file both get every picture: the recorded
    ones are scaled to the first size. A 64x48 camera turned to 48x64 sends as
    many bytes, so only the frame tells."""
    backend = MockVideoBackend()
    kit = RoomKit()
    kit.register_channel(VideoChannel("camera", backend=backend, bridge=True))
    cfg = _declared_config(storage=str(tmp_path))
    await kit.create_room(room_id="r", recorders=[RoomRecorderBinding(_get_recorder(), cfg)])
    await kit.attach_channel("r", "camera")
    alice = await kit.join("r", "camera", participant_id="alice")
    bob = await kit.join("r", "camera", participant_id="bob")
    if not file_waits:
        # Bob's own camera is declared too: the file starts once it sends.
        await backend.simulate_video_received(
            bob,
            VideoFrame(
                data=_picture(codec, 64, 48, "red", "red"), codec=codec, width=64, height=48
            ),
        )
    sides = [("red", "blue")] * 3 + [("blue", "red")] * 3
    for (width, height), (left, right) in zip([(64, 48)] * 3 + [resized] * 3, sides, strict=True):
        data = _picture(codec, width, height, left, right)
        await backend.simulate_video_received(
            alice, VideoFrame(data=data, codec=codec, width=width, height=height, keyframe=True)
        )

    assert sum(session_id == bob.id for session_id, _ in backend.sent_video) == 6
    (result,) = await kit.stop_room_recording("r")
    await kit.close()
    assert _sides(result.url) == sides
    assert (result.tracks[0].width, result.tracks[0].height) == (64, 48)


async def test_room_feeds_share_a_clock(tmp_path: Path) -> None:
    kit = RoomKit()
    cfg = _declared_config(storage=str(tmp_path), video_fps=10)
    await kit.create_room(room_id="meeting", recorders=[RoomRecorderBinding(_get_recorder(), cfg)])
    mic = RecordingTrack(
        id="mic",
        kind="audio",
        channel_id="voice",
        participant_id="one",
        channels=2,
        sample_rate=16000,
    )
    camera = RecordingTrack(
        id="camera",
        kind="video",
        channel_id="camera",
        participant_id="two",
        codec="raw_nv12",
        width=68,
        height=36,
    )
    audio = await kit.add_room_recording_track("meeting", mic)
    video = await kit.add_room_recording_track("meeting", camera)
    assert audio and video
    # The tone resumes at the same time as the second image, after 300 ms of silence.
    tone = np.tile(np.array([8000, 0, -8000, 0], dtype="<i2"), 800).tobytes()
    red = bytes([81]) * (68 * 36) + bytes([90, 240]) * (68 * 36 // 4)
    for at in (2100, 2500):
        audio.feed(tone, at)
        video.feed(red, at)
    audio.close()
    video.close()
    (result,) = await kit.stop_room_recording("meeting")
    await kit.close()
    assert result.tracks == [mic, camera]
    assert result.size_bytes == Path(result.url).stat().st_size
    with av.open(result.url) as container:
        assert len(container.streams) == 2
        assert [frame.time for frame in container.decode(video=0)] == pytest.approx([0.0, 0.4])
    with av.open(result.url) as container:
        audio_samples = np.concatenate(
            [frame.to_ndarray() for frame in container.decode(audio=0)], axis=1
        )
    assert audio_samples.shape[0] == 2
    assert np.abs(audio_samples[:, 400:1200]).mean() > 0.05
    assert np.abs(audio_samples[:, 3200:4800]).max() < 0.01
    assert np.abs(audio_samples[:, 6800:7600]).mean() > 0.05


def test_failed_trailer_still_encrypts(tmp_path: Path) -> None:
    recorder = _get_recorder()
    cipher = _ReversingEncryption()
    handle = recorder.on_recording_start(
        MediaRecordingConfig(storage=str(tmp_path), encryption=cipher)
    )
    track = RecordingTrack(id="mic", kind="audio", channel_id="voice")
    recorder.on_track_added(handle, track)
    recorder.on_data(handle, track, bytes(6400), 0.0)
    state = recorder._recordings[handle.id]
    container = state.container

    class BrokenTrailer:
        mux = container.mux

        def close(self) -> None:
            container.close()
            raise OSError("trailer error")

    state.container = BrokenTrailer()
    with pytest.raises(OSError, match="trailer error"):
        recorder.on_recording_stop(handle)
    assert not Path(handle.path).exists()
    assert cipher.calls == [handle.path]


@pytest.mark.parametrize("fmt", ["m3u8", "mpd", "jpg"])
def test_a_format_of_several_files_is_refused(tmp_path: Path, fmt: str) -> None:
    """A playlist's segments are files the cipher is never handed."""
    storage = tmp_path / "rec"
    for protection in (
        {"encryption": _ReversingEncryption()},
        {"storage_encrypted_at_rest": True},
    ):
        config = MediaRecordingConfig(storage=str(storage), format=fmt, **protection)
        with pytest.raises(ValueError, match="single-file"):
            _get_recorder().on_recording_start(config)
    assert not storage.exists(), "a refused recording must create nothing"


def test_a_format_no_container_has_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown recording format: 'xyz'"):
        _get_recorder().on_recording_start(_declared_config(storage=str(tmp_path), format="xyz"))


@pytest.mark.parametrize("fmt", ["mp4", "MKV", "ts", "m4v", "flv", "mka", "wma"])
def test_a_single_file_format_is_stored_whole_by_the_cipher(tmp_path: Path, fmt: str) -> None:
    cipher = _ReversingEncryption()
    config = MediaRecordingConfig(storage=str(tmp_path), format=fmt, encryption=cipher)

    result = _record_one_second(config)

    assert [str(path) for path in tmp_path.iterdir()] == [result.url]
    plain = tmp_path / f"plain.{fmt}"
    plain.write_bytes(Path(result.url).read_bytes()[::-1])
    with av.open(str(plain)) as container:
        assert sum(frame.samples for frame in container.decode(audio=0)) >= 16000


def _h264_units(pictures: int, **options: str) -> list[list[bytes]]:
    """Each picture of a 64x48 H.264 stream, as the NAL units RTP delivers."""
    enc = av.CodecContext.create("libx264", "w")
    enc.width, enc.height, enc.pix_fmt, enc.time_base = 64, 48, "yuv420p", Fraction(1, 30)
    params = ":".join(f"{key}={value}" for key, value in options.items())
    enc.options = {"tune": "zerolatency", "x264-params": f"sliced-threads=0:{params}"}
    units = []
    for i in range(pictures):
        picture = np.full((48, 64, 3), i % 250, dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(picture, format="rgb24")
        frame.pts = i
        units.append([nal for packet in enc.encode(frame) for nal in split_annex_b(bytes(packet))])
    return units


class _CountedDecoding:
    """PyAV, counting the packets its decoders are handed."""

    def __init__(self) -> None:
        self.packets = 0
        self.CodecContext = self

    def create(self, name: str, mode: str) -> Any:
        context, counted = av.CodecContext.create(name, mode), self

        class Context:
            def decode(self, packet: Any) -> Any:
                counted.packets += 1
                return context.decode(packet)

            def __getattr__(self, attribute: str) -> Any:
                return getattr(context, attribute)

        return Context()

    def __getattr__(self, attribute: str) -> Any:
        return getattr(av, attribute)


@pytest.fixture
def counted(monkeypatch: pytest.MonkeyPatch) -> _CountedDecoding:
    counted = _CountedDecoding()
    monkeypatch.setattr("roomkit_providers.video._media.import_av", lambda: counted)
    return counted


def test_waiting_for_a_keyframe_reads_each_packet_once(
    tmp_path: Path, counted: _CountedDecoding
) -> None:
    """A camera whose first keyframe was lost sends nothing to decode until the
    next one. Each packet is read once, on the thread that delivers the media.
    The pictures start at that keyframe, the sound when the camera did."""
    recorder = _get_recorder()
    handle = recorder.on_recording_start(_declared_config(storage=str(tmp_path)))
    camera = RecordingTrack(id="camera", kind="video", channel_id="camera", codec="h264")
    mic = RecordingTrack(id="mic", kind="audio", channel_id="voice", sample_rate=16000)
    recorder.on_track_added(handle, camera)
    recorder.on_track_added(handle, mic)
    pictures = _h264_units(120, keyint="100", scenecut="0")
    useless = [unit for units in pictures[1:100] for unit in units]
    for i, unit in enumerate(useless):
        recorder.on_data(handle, camera, unit, i * 33.0)
        recorder.on_data(handle, mic, bytes(1056), i * 33.0)
    assert counted.packets == len(useless)

    rest = [unit for units in pictures[100:] for unit in units]
    for i, unit in enumerate(rest):
        recorder.on_data(handle, camera, unit, (len(useless) + i) * 33.0)
    result = recorder.on_recording_stop(handle)

    # The keyframe's own units are read again to record it, nothing before them.
    assert counted.packets <= len(useless) + len(rest) + len(pictures[100]) + 1
    with av.open(result.url) as container:
        assert len(list(container.decode(video=0))) == 20
    with av.open(result.url) as container:
        heard = sum(frame.samples for frame in container.decode(audio=0)) / 16000
    assert heard >= len(useless) * 0.033 - 0.001


def test_what_a_waiting_track_keeps_is_bounded(tmp_path: Path, counted: _CountedDecoding) -> None:
    """A source repeating its parameter sets for long before its first picture."""
    recorder = _get_recorder()
    handle = recorder.on_recording_start(_declared_config(storage=str(tmp_path)))
    camera = RecordingTrack(id="camera", kind="video", channel_id="camera", codec="h264")
    recorder.on_track_added(handle, camera)
    first, second = _h264_units(2, keyint="100")
    parameters = [unit for unit in first if unit[0] & 31 in (7, 8)]
    for i in range(500):
        for unit in parameters:
            recorder.on_data(handle, camera, unit, i * 33.0)
    waited = counted.packets
    for i, unit in enumerate([*first, *second]):
        recorder.on_data(handle, camera, unit, 20_000.0 + i)
    result = recorder.on_recording_stop(handle)

    assert counted.packets - waited < 100
    with av.open(result.url) as container:
        assert len(list(container.decode(video=0))) == 2


def _extras_installing(package: str) -> set[str]:
    """The extras that bring *package*, themselves or through what they install."""
    lock = tomllib.loads((_ROOT / "uv.lock").read_text())["package"]
    roomkit = next(p for p in lock if p["name"] == "roomkit")
    needs: dict[str, list[dict[str, Any]]] = {}
    for entry in lock:
        needs.setdefault(entry["name"], []).extend(entry.get("dependencies", []))
        for extra, more in entry.get("optional-dependencies", {}).items():
            needs.setdefault(f"{entry['name']}[{extra}]", []).extend(more)

    def installs(extra: str) -> set[str]:
        seen: set[str] = set()
        todo = [f"roomkit[{extra}]"]
        while todo:
            name = todo.pop()
            if name not in seen:
                seen.add(name)
                for need in needs.get(name, []):
                    todo += [
                        need["name"],
                        *(f"{need['name']}[{e}]" for e in need.get("extra", [])),
                    ]
        return seen

    return {extra for extra in roomkit["optional-dependencies"] if package in installs(extra)}


def test_no_extra_installs_the_pyav_whose_aac_encoder_hangs() -> None:
    """PyAV 19.1.0 never returns from encoding silence then sound with the
    recorder's own defaults, and the suite runs on the locked version."""
    pyproject = tomllib.loads((_ROOT / "pyproject.toml").read_text())
    extras = pyproject["project"]["optional-dependencies"]
    installing = _extras_installing("av")
    assert "video" in installing

    def excludes(extra: str) -> bool:
        required = [Requirement(line) for line in extras[extra]]
        # An extra made of others is bound by theirs.
        return any(
            (r.name == "av" and not r.specifier.contains("19.1.0")) or r.name == "roomkit"
            for r in required
        )

    assert sorted(extra for extra in installing if not excludes(extra)) == []


class TestEncryptionAtRest:
    """RFC §17.6 — "Audio recordings MUST be encrypted at rest"."""

    @staticmethod
    def _wav_config(tmp_path: Path, **kwargs: Any) -> MediaRecordingConfig:
        return MediaRecordingConfig(
            storage=str(tmp_path / "rec"), format="wav", audio_codec="pcm_s16le", **kwargs
        )

    def test_without_encryption_or_encrypted_storage_is_refused(self, tmp_path: Path) -> None:
        recorder = _get_recorder()

        with pytest.raises(ValueError, match=r"requires MediaRecordingConfig\.encryption"):
            recorder.on_recording_start(self._wav_config(tmp_path))

        assert not (tmp_path / "rec").exists(), "a refused recording must create nothing"

    @pytest.mark.parametrize(
        ("storage", "declared", "fmt", "refusal"),
        [
            ("{tmp}/rec", False, "wav", r"requires MediaRecordingConfig\.encryption"),
            ("s3://recordings/calls", True, "wav", "Storage must be a directory, not a URL"),
            ("{tmp}/rec", True, "wav/../../escaped", "plain file extension"),
        ],
    )
    async def test_create_room_refused_by_the_recorder_writes_no_room(
        self,
        storage: str,
        declared: bool,
        fmt: str,
        refusal: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """RFC §12.11: the recorder starts before the room is written, and refuses first.

        A storage declared nowhere encrypted is refused, and so is a URL, which
        is no directory: it was read as ``./s3:/recordings/calls`` and the
        recording written there in the clear (RMK-2030). So is a format that
        would name the file outside the storage, joined into its name
        unchecked before (RMK-2067).
        """
        monkeypatch.chdir(tmp_path)
        kit = RoomKit()
        config = MediaRecordingConfig(
            storage=storage.format(tmp=tmp_path),
            format=fmt,
            audio_codec="pcm_s16le",
            storage_encrypted_at_rest=declared,
        )
        binding = RoomRecorderBinding(recorder=_get_recorder(), config=config)

        with pytest.raises(ValueError, match=refusal):
            await kit.create_room(room_id="r1", recorders=[binding])

        assert await kit.store.get_room("r1") is None
        assert list(tmp_path.iterdir()) == [], "a refused recording must create nothing"
        await kit.close()

    def test_encrypted_storage_can_be_declared_explicitly(self, tmp_path: Path) -> None:
        result = _record_one_second(self._wav_config(tmp_path, storage_encrypted_at_rest=True))

        assert result.url.endswith(".wav")
        assert result.size_bytes == os.path.getsize(result.url)

    def test_finished_recording_is_encrypted_and_plaintext_removed(self, tmp_path: Path) -> None:
        cipher = _ReversingEncryption()

        result = _record_one_second(self._wav_config(tmp_path, encryption=cipher))

        assert cipher.calls, "the recorder never asked the cipher to encrypt"
        assert result.url.endswith(".wav.enc")
        assert result.size_bytes == os.path.getsize(result.url)
        assert list((tmp_path / "rec").glob("*.wav")) == []
        # The integrator's decryption gives back the recording as it was written.
        plain = tmp_path / "decrypted.wav"
        plain.write_bytes(Path(result.url).read_bytes()[::-1])
        with av.open(str(plain)) as container:
            stream = container.streams.audio[0]
            samples = sum(frame.samples for frame in container.decode(stream))
        assert samples == 16000

    def test_unencryptable_recording_is_discarded_not_left_in_the_clear(
        self, tmp_path: Path
    ) -> None:
        result = _record_one_second(self._wav_config(tmp_path, encryption=_FailingEncryption()))

        assert result.url == ""
        assert result.size_bytes == 0
        assert list((tmp_path / "rec").iterdir()) == []


class TestPyAVMediaRecorder:
    def test_name(self) -> None:
        recorder = _get_recorder()
        assert recorder.name == "pyav"

    def test_audio_only_recording(self, tmp_path: object) -> None:
        recorder = _get_recorder()
        config = _declared_config(
            storage=str(tmp_path),
            audio_codec="aac",
            audio_sample_rate=16000,
        )
        handle = recorder.on_recording_start(config)
        assert handle.state == "recording"

        track = RecordingTrack(
            id="audio:s1",
            kind="audio",
            channel_id="voice-1",
            participant_id="user-1",
            codec="pcm_s16le",
            sample_rate=16000,
        )
        recorder.on_track_added(handle, track)

        # Feed 10 frames of 160 samples (10ms at 16kHz)
        for i in range(10):
            pcm = np.zeros(160, dtype=np.int16).tobytes()
            recorder.on_data(handle, track, pcm, i * 10.0)

        result = recorder.on_recording_stop(handle)
        assert result.size_bytes > 0
        assert os.path.exists(result.url)
        assert result.format == "mp4"
        assert len(result.tracks) == 1
        assert result.tracks[0].kind == "audio"

    def test_video_only_recording(self, tmp_path: object) -> None:
        recorder = _get_recorder()
        config = _declared_config(
            storage=str(tmp_path),
            video_codec="libx264",
        )
        handle = recorder.on_recording_start(config)

        track = RecordingTrack(
            id="video:s1",
            kind="video",
            channel_id="video-1",
            width=64,
            height=48,
        )
        recorder.on_track_added(handle, track)

        # Feed 5 RGB frames
        for i in range(5):
            rgb = np.zeros((48, 64, 3), dtype=np.uint8).tobytes()
            recorder.on_data(handle, track, rgb, i * 66.6)

        result = recorder.on_recording_stop(handle)
        assert result.size_bytes > 0
        assert os.path.exists(result.url)

    def test_mixed_audio_video(self, tmp_path: object) -> None:
        recorder = _get_recorder()
        config = _declared_config(
            storage=str(tmp_path),
            video_codec="libx264",
            audio_codec="aac",
            audio_sample_rate=16000,
        )
        handle = recorder.on_recording_start(config)

        audio_track = RecordingTrack(
            id="audio:s1",
            kind="audio",
            channel_id="voice-1",
            sample_rate=16000,
        )
        video_track = RecordingTrack(
            id="video:s1",
            kind="video",
            channel_id="video-1",
            width=64,
            height=48,
        )
        recorder.on_track_added(handle, audio_track)
        recorder.on_track_added(handle, video_track)

        # Interleave audio and video
        for i in range(5):
            pcm = np.zeros(160, dtype=np.int16).tobytes()
            recorder.on_data(handle, audio_track, pcm, i * 10.0)
            rgb = np.zeros((48, 64, 3), dtype=np.uint8).tobytes()
            recorder.on_data(handle, video_track, rgb, i * 66.6)

        result = recorder.on_recording_stop(handle)
        assert result.size_bytes > 0
        assert len(result.tracks) == 2

    def test_track_removal_flushes(self, tmp_path: object) -> None:
        recorder = _get_recorder()
        config = _declared_config(
            storage=str(tmp_path),
            audio_codec="aac",
        )
        handle = recorder.on_recording_start(config)
        track = RecordingTrack(
            id="audio:s1",
            kind="audio",
            channel_id="v1",
            sample_rate=16000,
        )
        recorder.on_track_added(handle, track)

        pcm = np.zeros(160, dtype=np.int16).tobytes()
        recorder.on_data(handle, track, pcm, 0.0)

        # Remove track (should flush encoder)
        recorder.on_track_removed(handle, track)

        result = recorder.on_recording_stop(handle)
        assert result.size_bytes > 0

    def test_close_cleans_up(self, tmp_path: object) -> None:
        recorder = _get_recorder()
        config = _declared_config(storage=str(tmp_path))
        handle = recorder.on_recording_start(config)

        track = RecordingTrack(
            id="audio:s1",
            kind="audio",
            channel_id="v1",
            sample_rate=16000,
        )
        recorder.on_track_added(handle, track)
        pcm = np.zeros(160, dtype=np.int16).tobytes()
        recorder.on_data(handle, track, pcm, 0.0)

        recorder.close()
        # After close, internal state should be empty
        assert len(recorder._recordings) == 0

    def test_encoded_video_h264(self, tmp_path: object) -> None:
        """Encoded H.264 NAL data is decoded and re-encoded to output."""
        recorder = _get_recorder()
        config = _declared_config(
            storage=str(tmp_path),
            video_codec="libx264",
            video_fps=30,
        )
        handle = recorder.on_recording_start(config)

        track = RecordingTrack(
            id="video:s1",
            kind="video",
            channel_id="voice-1",
            codec="h264",
            # No width/height — should be learned from decoded frames
        )
        recorder.on_track_added(handle, track)

        # Generate valid H.264 NALs by encoding a frame with PyAV
        enc = av.CodecContext.create("libx264", "w")
        enc.width = 64
        enc.height = 48
        enc.pix_fmt = "yuv420p"
        enc.time_base = Fraction(1, 30)
        enc.open()

        for i in range(5):
            frame = av.VideoFrame(64, 48, "yuv420p")
            frame.pts = i
            for pkt in enc.encode(frame):
                # Strip Annex B start codes — _write_encoded_video prepends them
                nal_data = bytes(pkt)
                recorder.on_data(handle, track, nal_data, i * 33.3)

        # Flush encoder to get remaining packets
        for pkt in enc.encode(None):
            nal_data = bytes(pkt)
            recorder.on_data(handle, track, nal_data, 5 * 33.3)

        result = recorder.on_recording_stop(handle)
        assert result.size_bytes > 0
        assert os.path.exists(result.url)

        # Track dimensions should have been learned from decoded frames
        assert track.width == 64
        assert track.height == 48

    def test_encoded_video_codec_populated(self, tmp_path: object) -> None:
        """Track codec is set correctly for encoded video."""
        recorder = _get_recorder()
        config = _declared_config(storage=str(tmp_path), video_codec="libx264")
        handle = recorder.on_recording_start(config)

        track = RecordingTrack(
            id="video:s1",
            kind="video",
            channel_id="voice-1",
            codec="h264",
        )
        recorder.on_track_added(handle, track)
        assert track.codec == "h264"

    def test_audio_before_h264_preserves_both_tracks(self, tmp_path: Path) -> None:
        recorder = _get_recorder()
        handle = recorder.on_recording_start(_declared_config(storage=str(tmp_path)))
        audio = RecordingTrack(id="mic", kind="audio", channel_id="voice")
        video = RecordingTrack(id="camera", kind="video", channel_id="camera", codec="h264")
        recorder.on_track_added(handle, audio)
        recorder.on_track_added(handle, video)
        recorder.on_data(handle, audio, bytes(640), 0.0)
        enc = av.CodecContext.create("libx264", "w")
        enc.width, enc.height, enc.pix_fmt = 64, 48, "yuv420p"
        enc.time_base = Fraction(1, 30)
        frame = av.VideoFrame.from_ndarray(np.zeros((48, 64, 3), dtype=np.uint8), format="rgb24")
        for packet in [*enc.encode(frame), *enc.encode(None)]:
            recorder.on_data(handle, video, bytes(packet), 20.0)
        recorder.on_data(handle, audio, bytes(6400), 20.0)
        result = recorder.on_recording_stop(handle)
        assert result.tracks == [audio, video]
        with av.open(result.url) as container:
            assert len(container.streams.audio) == 1
            assert len(list(container.decode(video=0))) == 1

    def test_stop_without_data(self, tmp_path: object) -> None:
        """Stop a recording that never received any data."""
        recorder = _get_recorder()
        config = _declared_config(storage=str(tmp_path))
        handle = recorder.on_recording_start(config)
        result = recorder.on_recording_stop(handle)
        assert result.id == handle.id
        # No container was ever opened, so no file on disk
        assert result.size_bytes == 0

    def test_late_audio_after_video_24khz(self, tmp_path: object) -> None:
        """Audio arriving after many video frames (screen-agent pattern).

        Reproduces the scenario where video captures for several seconds
        before the AI voice starts responding.  The AAC encoder's initial
        delay packet (DTS=-1024) must be handled correctly.
        """
        recorder = _get_recorder()
        config = _declared_config(
            storage=str(tmp_path),
            video_fps=5,
            audio_codec="aac",
            audio_sample_rate=24000,
        )
        handle = recorder.on_recording_start(config)

        audio_track = RecordingTrack(
            id="audio:s1",
            kind="audio",
            channel_id="voice-1",
            codec="pcm_s16le",
            sample_rate=24000,
        )
        video_track = RecordingTrack(
            id="video:s1",
            kind="video",
            channel_id="video-1",
            width=64,
            height=48,
        )
        recorder.on_track_added(handle, audio_track)
        recorder.on_track_added(handle, video_track)

        # Video runs for ~4 seconds before audio arrives
        base_ms = 100_000.0
        for i in range(20):
            rgb = np.zeros((48, 64, 3), dtype=np.uint8).tobytes()
            recorder.on_data(handle, video_track, rgb, base_ms + i * 200.0)

        # Audio starts late — first audio triggers encoding start
        for i in range(200):
            ts = base_ms + 4000.0 + i * 20.0
            pcm = np.zeros(480, dtype=np.int16).tobytes()
            recorder.on_data(handle, audio_track, pcm, ts)
            if i % 40 == 0 and i > 0:
                rgb = np.zeros((48, 64, 3), dtype=np.uint8).tobytes()
                recorder.on_data(handle, video_track, rgb, ts)

        result = recorder.on_recording_stop(handle)
        assert result.size_bytes > 0
        assert len(result.tracks) == 2

    def test_odd_video_dimensions_rounded(self, tmp_path: object) -> None:
        """Odd video dimensions are rounded to even for libx264 compat."""
        recorder = _get_recorder()
        config = _declared_config(
            storage=str(tmp_path),
            video_codec="libx264",
        )
        handle = recorder.on_recording_start(config)

        # 675 is odd — would fail libx264 without even-rounding
        track = RecordingTrack(
            id="video:s1",
            kind="video",
            channel_id="video-1",
            width=1080,
            height=675,
        )
        recorder.on_track_added(handle, track)

        for i in range(5):
            # Provide data matching the ORIGINAL odd dimensions;
            # the recorder stream uses the rounded-down even size.
            rgb = np.zeros((674, 1080, 3), dtype=np.uint8).tobytes()
            recorder.on_data(handle, track, rgb, i * 200.0)

        result = recorder.on_recording_stop(handle)
        assert result.size_bytes > 0

    def test_variable_size_audio_frames(self, tmp_path: object) -> None:
        """Variable-size audio frames (realtime voice provider pattern).

        Realtime voice providers send audio chunks of varying sizes.
        The cumulative sample count must track correctly to produce
        monotonic PTS for the AAC encoder's af_queue.
        """
        recorder = _get_recorder()
        config = _declared_config(
            storage=str(tmp_path),
            video_fps=5,
            audio_codec="aac",
            audio_sample_rate=24000,
        )
        handle = recorder.on_recording_start(config)

        audio_track = RecordingTrack(
            id="audio:s1",
            kind="audio",
            channel_id="voice-1",
            codec="pcm_s16le",
            sample_rate=24000,
        )
        video_track = RecordingTrack(
            id="video:s1",
            kind="video",
            channel_id="video-1",
            width=64,
            height=48,
        )
        recorder.on_track_added(handle, audio_track)
        recorder.on_track_added(handle, video_track)

        # 1 video frame to start encoding
        rgb = np.zeros((48, 64, 3), dtype=np.uint8).tobytes()
        recorder.on_data(handle, video_track, rgb, 0.0)

        # Variable-size audio: mix of 7200 (300ms), 480 (20ms), 2400 (100ms)
        chunk_sizes = [7200, 7200, 480, 480, 2400, 7200, 480, 7200, 480, 2400]
        ts = 0.0
        for size in chunk_sizes:
            pcm = np.zeros(size, dtype=np.int16).tobytes()
            recorder.on_data(handle, audio_track, pcm, ts)
            ts += size / 24.0  # advance by chunk duration in ms

        result = recorder.on_recording_stop(handle)
        assert result.size_bytes > 0
        assert len(result.tracks) == 2


class TestDeclaredAudioFormat:
    """A track says what its media is, and the file has to come out that way.

    PCM carries no description of itself, so a recorder that assumed 16-bit
    mono wrote a stereo track as twice the audio at twice the speed and an
    8-bit track as noise — a file that opens, plays wrong, and reports nothing.
    Written losslessly here (WAV/`pcm_s16le`) so the assertion is on the
    samples rather than on what an encoder made of them.
    """

    @staticmethod
    def _lossless_recording(tmp_path: object, track: RecordingTrack):
        recorder = _get_recorder()
        handle = recorder.on_recording_start(
            _declared_config(
                storage=str(tmp_path),
                format="wav",
                audio_codec="pcm_s16le",
                audio_sample_rate=track.sample_rate or 16000,
            )
        )
        recorder.on_track_added(handle, track)
        return recorder, handle

    @staticmethod
    def _decode(url: str) -> tuple[int, float, object]:
        """Channel count, duration in seconds, and the interleaved samples."""
        with av.open(url) as container:
            stream = container.streams.audio[0]
            frames = [frame.to_ndarray().reshape(-1) for frame in container.decode(stream)]
            return (
                len(stream.layout.channels),
                container.duration / 1_000_000,
                np.concatenate(frames),
            )

    def test_a_stereo_track_is_written_as_stereo(self, tmp_path: object) -> None:
        """One second in is one second out. Read as mono the same bytes are two
        seconds of audio played at double speed, with the channels alternating.
        """
        track = RecordingTrack(
            id="audio:s1",
            kind="audio",
            channel_id="conf",
            codec="pcm_s16le",
            sample_rate=16000,
            channels=2,
        )
        recorder, handle = self._lossless_recording(tmp_path, track)

        frame = np.empty(320 * 2, dtype=np.int16)  # 20 ms, interleaved L/R
        frame[0::2] = 1000
        frame[1::2] = -1000
        for i in range(50):
            recorder.on_data(handle, track, frame.tobytes(), i * 20.0)
        result = recorder.on_recording_stop(handle)

        channels, duration, samples = self._decode(result.url)
        assert channels == 2
        assert duration == pytest.approx(1.0, abs=0.02)
        assert samples.size == 16000 * 2
        # The channels came out the way they went in, not swapped or summed.
        assert set(np.unique(samples[0::2])) == {1000}
        assert set(np.unique(samples[1::2])) == {-1000}

    def test_an_eight_bit_track_is_read_as_eight_bit(self, tmp_path: object) -> None:
        """Signed 8-bit PCM, which FFmpeg has no sample format for: the samples
        are shifted into unsigned rather than relabelled, so half full scale in
        is half full scale out.
        """
        track = RecordingTrack(
            id="audio:s1",
            kind="audio",
            channel_id="conf",
            codec="pcm_s8",
            sample_rate=8000,
            channels=1,
        )
        recorder, handle = self._lossless_recording(tmp_path, track)

        for i in range(10):
            recorder.on_data(handle, track, np.full(160, 64, dtype=np.int8).tobytes(), i * 20.0)
        result = recorder.on_recording_stop(handle)

        channels, duration, samples = self._decode(result.url)
        assert channels == 1
        assert duration == pytest.approx(0.2, abs=0.02)
        assert samples.size == 1600
        assert set(np.unique(samples)) == {16384}  # 64/128 of full scale

    def test_a_track_that_declares_no_channels_is_still_mono(self, tmp_path: object) -> None:
        """The room recording path names no channel count, and it never carried
        anything but mono. It goes on not having to.
        """
        track = RecordingTrack(
            id="audio:s1",
            kind="audio",
            channel_id="voice-1",
            codec="pcm_s16le",
            sample_rate=16000,
        )
        recorder, handle = self._lossless_recording(tmp_path, track)

        for i in range(10):
            recorder.on_data(handle, track, np.full(320, 500, dtype=np.int16).tobytes(), i * 20.0)
        result = recorder.on_recording_stop(handle)

        channels, duration, samples = self._decode(result.url)
        assert channels == 1
        assert duration == pytest.approx(0.2, abs=0.02)
        assert set(np.unique(samples)) == {500}


class TestComputePts:
    def test_monotonic_with_timestamp(self) -> None:
        from roomkit_providers.video._pyav_mux import compute_pts

        pts = compute_pts(1000.0, 1000.0, 24000, -1, 0)
        assert pts == 0
        pts = compute_pts(1020.0, 1000.0, 24000, 0, 480)
        assert pts == 480

    def test_monotonic_fallback(self) -> None:
        """Fallback PTS must also enforce monotonicity."""
        from roomkit_providers.video._pyav_mux import compute_pts

        # last_pts=5000, fallback_pts=3840 → must return 5001, not 3840
        pts = compute_pts(None, 0.0, 24000, 5000, 3840)
        assert pts == 5001

    def test_jitter_clamped(self) -> None:
        from roomkit_providers.video._pyav_mux import compute_pts

        # Timestamp jitter could produce a lower PTS than last_pts
        pts = compute_pts(1019.0, 1000.0, 24000, 480, 480)
        assert pts == 481  # clamped to last_pts + 1
