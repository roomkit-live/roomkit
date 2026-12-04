"""Deepgram receives the actual PCM format and the requested privacy settings."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from roomkit.models.event import AudioContent
from roomkit.voice import AudioChunk, AudioFrame
from tests.voice.stt.test_deepgram import _make_provider, _mock_deepgram_module


@pytest.mark.parametrize("remote", [False, True])
async def test_batch_protects_raw_audio_and_urls_and_requests_one_transcript(remote: bool) -> None:
    stt = _make_provider(
        _mock_deepgram_module(),
        api_key="fixture",
        mip_opt_out=True,
        redact=["pci", "ssn"],
        profanity_filter=True,
        filler_words=True,
        extra=["context:demo"],
        multichannel=True,
    )
    call = AsyncMock(return_value=SimpleNamespace(results=SimpleNamespace(channels=[])))
    media = stt._client.listen.v1.media
    if remote:
        media.transcribe_url = call
        await stt.transcribe(AudioContent(url="https://example.com/audio.wav"))
    else:
        media.transcribe_file = call
        await stt.transcribe(AudioFrame(data=bytes(8), channels=2))
    sent = call.await_args.kwargs
    query = sent.get("request_options", {}).get("additional_query_parameters", {}) | sent
    assert query["mip_opt_out"] in (True, "true")
    assert query["redact"] == ["pci", "ssn"]
    assert query["profanity_filter"] in (True, "true")
    assert query["filler_words"] in (True, "true")
    assert query["extra"] == ["context:demo"]
    assert query["multichannel"] is False
    if not remote:
        assert query["channels"] == "2"


@pytest.mark.parametrize(
    "audio", [AudioFrame(data=bytes(8), sample_width=4), AudioChunk(data=b"", format="mp3")]
)
async def test_an_unsupported_sample_format_is_refused_before_the_request(
    audio: AudioFrame | AudioChunk,
) -> None:
    stt = _make_provider(_mock_deepgram_module(), api_key="fixture")
    with pytest.raises(ValueError, match="PCM|16-bit"):
        await stt.transcribe(audio)
    stt._client.listen.v1.media.transcribe_file.assert_not_called()


def test_stream_declares_input_channels_and_keeps_privacy_options() -> None:
    stt = _make_provider(
        _mock_deepgram_module(), api_key="fixture", mip_opt_out=True, redact=["ssn"]
    )
    options = stt._build_connect_options(24000, "fr", channels=2)
    assert options["channels"] == "2"
    assert options["multichannel"] == "false"
    assert options["redact"] == ["ssn"]
    assert options["mip_opt_out"] == "true"
