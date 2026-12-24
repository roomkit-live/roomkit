"""Verify Gemini recording recognition through the native client on loopback.

Resumable uploads, including deletion after errors, are exercised on the
Files API wire in roomkit-providers/tests/python/test_gemini_stt.py.
"""

from __future__ import annotations

import base64
import io
import json
import wave
from pathlib import Path
from typing import Any

import pytest
from roomkit_providers.stt import STTError
from roomkit_providers.stt.gemini import (
    SUPPORTED_MIME_TYPES,
    GeminiSTTConfig,
    GeminiSTTProvider,
)
from roomkit_providers.stt.gemini import (
    GeminiTranscript as Transcript,
)
from roomkit_providers.stt.gemini import (
    GeminiTranscriptSegment as TranscriptSegment,
)

from roomkit.models.event import AudioContent
from roomkit.voice.audio_frame import AudioFrame
from tests.gemini_endpoint import Interactions
from tests.gemini_endpoint import serve_gemini_endpoint as serve_gemini_endpoint

TRANSCRIPT = {
    "language": "fr-CA",
    "segments": [
        {"speaker": "Speaker 1", "start": "00:00", "end": "00:04", "text": "On commence."},
        {"speaker": "Speaker 2", "start": "00:04", "end": "00:09", "text": "Je suis prêt."},
    ],
}


def _provider(
    endpoint: Interactions, payload: str | None = None, **overrides: Any
) -> tuple[GeminiSTTProvider, Interactions]:
    text = payload if payload is not None else json.dumps(TRANSCRIPT)
    endpoint.response = json.dumps({"status": "completed", "output_text": text}).encode()
    config = GeminiSTTConfig(api_key="test-key", base_url=endpoint.url, **overrides)
    return GeminiSTTProvider(config), endpoint


def _wav(tmp_path: Path, size: int = 512) -> Path:
    path = tmp_path / "meeting.wav"
    path.write_bytes(b"RIFF" + b"\x00" * size)
    return path


# ---------------------------------------------------------------------------
# Metadata and configuration
# ---------------------------------------------------------------------------


class TestMetadata:
    def test_name(self) -> None:
        provider = GeminiSTTProvider(GeminiSTTConfig(api_key="fixture"))
        assert provider.name == "GeminiSTT"

    def test_streaming_is_not_supported(self) -> None:
        """The API takes a complete recording; a voice channel must transcribe
        on SPEECH_END rather than open a stream."""
        provider = GeminiSTTProvider(GeminiSTTConfig(api_key="fixture"))
        assert provider.supports_streaming is False

    def test_api_key_is_not_in_the_repr(self) -> None:
        assert "super-secret" not in repr(GeminiSTTConfig(api_key="super-secret"))

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"api_key": "  "}, "api_key"),
            ({"model": " "}, "model"),
            ({"language": " "}, "language"),
            ({"timeout": 0}, "timeout"),
            ({"timeout": float("nan")}, "timeout"),
            ({"connect_timeout": float("nan")}, "connect_timeout"),
            ({"max_inline_bytes": 0}, "max_inline_bytes"),
        ],
    )
    def test_invalid_config_is_rejected(self, overrides: dict[str, Any], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            GeminiSTTConfig(**{"api_key": "test-key", **overrides})


# ---------------------------------------------------------------------------
# Request shape
# ---------------------------------------------------------------------------


class TestRequestShape:
    async def test_audio_and_prompt_are_sent_with_a_json_schema(
        self, gemini_endpoint: Interactions, tmp_path: Path
    ) -> None:
        provider, client = _provider(gemini_endpoint)

        await provider.transcribe_recording(_wav(tmp_path))

        call = client.calls[0]
        assert call["model"] == "gemini-3.8-flash"
        assert "timeout" not in call
        audio, prompt = call["input"]
        assert audio["type"] == "audio"
        assert audio["mime_type"] == "audio/wav"
        assert base64.b64decode(audio["data"]).startswith(b"RIFF")
        assert prompt["type"] == "text"
        assert call["response_format"]["mime_type"] == "application/json"
        assert call["response_format"]["schema"]["required"] == ["language", "segments"]

    async def test_diarization_is_asked_for_by_default(
        self, gemini_endpoint: Interactions, tmp_path: Path
    ) -> None:
        provider, client = _provider(gemini_endpoint)

        await provider.transcribe_recording(_wav(tmp_path))

        prompt = client.calls[0]["input"][1]["text"]
        assert "Speaker 1" in prompt
        assert "order of first appearance" in prompt

    async def test_single_speaker_mode_does_not_ask_for_labels(
        self, gemini_endpoint: Interactions, tmp_path: Path
    ) -> None:
        provider, client = _provider(gemini_endpoint, diarize=False)

        await provider.transcribe_recording(_wav(tmp_path))

        prompt = client.calls[0]["input"][1]["text"]
        assert "one speaker" in prompt
        assert "order of first appearance" not in prompt

    async def test_language_hint_and_extra_prompt_reach_the_model(
        self, gemini_endpoint: Interactions, tmp_path: Path
    ) -> None:
        provider, client = _provider(
            gemini_endpoint, language="fr-CA", prompt="The product is spelled RoomKit."
        )

        await provider.transcribe_recording(_wav(tmp_path))

        prompt = client.calls[0]["input"][1]["text"]
        assert "fr-CA" in prompt
        assert "The product is spelled RoomKit." in prompt


# ---------------------------------------------------------------------------
# Input paths
# ---------------------------------------------------------------------------


class TestInputPaths:
    async def test_small_file_is_inlined(
        self, gemini_endpoint: Interactions, tmp_path: Path
    ) -> None:
        provider, client = _provider(gemini_endpoint)

        await provider.transcribe_recording(_wav(tmp_path))

        assert client.received == [("POST", "/v1beta/interactions")]
        assert "data" in client.calls[0]["input"][0]

    @pytest.mark.parametrize(
        "url",
        [
            f"data:audio/wav;base64,{base64.b64encode(b'RIFFfake').decode()}",
            "data:audio/wav;BASE64,UklG RmZh\na2U",  # wrapped, unpadded
            "data:audio/wav,RIFF%66ake",
        ],
        ids=["base64", "base64-as-written", "percent-encoded"],
    )
    async def test_data_url_is_inlined_with_its_own_mime(
        self, gemini_endpoint: Interactions, url: str
    ) -> None:
        """The payload goes as the base64 of the bytes the URI carries: a
        URI without ``;base64`` holds percent-encoded octets (RFC 2397),
        which went to Google as if they were base64 (RMK-2419)."""
        provider, client = _provider(gemini_endpoint)

        await provider.transcribe_recording(AudioContent(url=url, mime_type="audio/wav"))

        audio = client.calls[0]["input"][0]
        assert audio["data"] == base64.b64encode(b"RIFFfake").decode()
        assert audio["mime_type"] == "audio/wav"

    async def test_a_data_url_that_does_not_decode_is_refused_before_any_call(
        self, gemini_endpoint: Interactions
    ) -> None:
        provider, client = _provider(gemini_endpoint)

        with pytest.raises(ValueError, match="invalid audio data URI"):
            await provider.transcribe_recording(
                AudioContent(url="data:audio/wav;base64,QUJDM", mime_type="audio/wav")
            )

        assert client.calls == []

    async def test_raw_frame_is_sent_as_wav_carrying_its_rate(
        self, gemini_endpoint: Interactions
    ) -> None:
        """The dedicated recogniser refuses bare ``audio/l16`` (verified
        2026-09-27); a WAV header carries the rate and channel count to every
        model."""
        pcm = b"\x01\x02" * 100
        provider, client = _provider(gemini_endpoint)

        await provider.transcribe_recording(AudioFrame(data=pcm, sample_rate=24000, channels=1))

        audio = client.calls[0]["input"][0]
        assert audio["mime_type"] == "audio/wav"
        assert audio["mime_type"] in SUPPORTED_MIME_TYPES
        with wave.open(io.BytesIO(base64.b64decode(audio["data"])), "rb") as sent:
            assert sent.getframerate() == 24000
            assert sent.getnchannels() == 1
            assert sent.readframes(sent.getnframes()) == pcm

    async def test_arbitrary_urls_are_refused_rather_than_fetched(
        self, gemini_endpoint: Interactions
    ) -> None:
        """Dereferencing a caller-supplied URL would make this an SSRF vector."""
        provider, client = _provider(gemini_endpoint)

        with pytest.raises(ValueError, match="Gemini Files API URI"):
            await provider.transcribe_recording(
                AudioContent(url="https://evil.example/x.wav", mime_type="audio/wav")
            )

        assert client.calls == []

    async def test_files_api_uri_is_passed_through(self, gemini_endpoint: Interactions) -> None:
        provider, client = _provider(gemini_endpoint)
        uri = "https://generativelanguage.googleapis.com/v1beta/files/xyz"

        await provider.transcribe_recording(AudioContent(url=uri, mime_type="audio/wav"))

        assert client.calls[0]["input"][0]["uri"] == uri

    async def test_a_files_api_uri_over_http_is_refused(
        self, gemini_endpoint: Interactions
    ) -> None:
        """The Files API answers on https only: an http URI to its host is not
        a Files API URI, and forwarding it would only fail at Google's end."""
        provider, client = _provider(gemini_endpoint)
        uri = "http://generativelanguage.googleapis.com/v1beta/files/xyz"

        with pytest.raises(ValueError, match="Gemini Files API URI"):
            await provider.transcribe_recording(AudioContent(url=uri, mime_type="audio/wav"))

        assert client.calls == []

    async def test_a_path_string_with_a_file_scheme_is_read_from_disk(
        self, gemini_endpoint: Interactions, tmp_path: Path
    ) -> None:
        """A recorder can report where it wrote in either form."""
        provider, client = _provider(gemini_endpoint)

        await provider.transcribe_recording(f"file://{_wav(tmp_path)}")

        assert client.received == [("POST", "/v1beta/interactions")]
        assert base64.b64decode(client.calls[0]["input"][0]["data"]).startswith(b"RIFF")

    async def test_unknown_extension_is_rejected(
        self, gemini_endpoint: Interactions, tmp_path: Path
    ) -> None:
        path = tmp_path / "recording.xyz"
        path.write_bytes(b"junk")
        provider, _ = _provider(gemini_endpoint)

        with pytest.raises(ValueError, match="audio file extension"):
            await provider.transcribe_recording(path)

    async def test_missing_file_is_reported_as_such(
        self, gemini_endpoint: Interactions, tmp_path: Path
    ) -> None:
        provider, _ = _provider(gemini_endpoint)

        with pytest.raises(FileNotFoundError, match="No such recording"):
            await provider.transcribe_recording(tmp_path / "absent.wav")

    async def test_empty_audio_is_rejected_without_a_round_trip(
        self, gemini_endpoint: Interactions
    ) -> None:
        provider, client = _provider(gemini_endpoint)

        with pytest.raises(ValueError, match="empty audio"):
            await provider.transcribe_recording(AudioFrame(data=b"", sample_rate=16000))

        assert client.calls == []


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


class TestResults:
    async def test_segments_carry_speakers_and_timestamps(
        self, gemini_endpoint: Interactions, tmp_path: Path
    ) -> None:
        provider, _ = _provider(gemini_endpoint)

        transcript = await provider.transcribe_recording(_wav(tmp_path))

        assert transcript.language == "fr-CA"
        assert transcript.segments == [
            TranscriptSegment("Speaker 1", "00:00", "00:04", "On commence."),
            TranscriptSegment("Speaker 2", "00:04", "00:09", "Je suis prêt."),
        ]

    async def test_blank_segments_are_dropped(
        self, gemini_endpoint: Interactions, tmp_path: Path
    ) -> None:
        payload = json.dumps(
            {
                "language": "en",
                "segments": [
                    {"speaker": "Speaker 1", "start": "00:00", "end": "00:01", "text": "  "},
                    {"speaker": "Speaker 1", "start": "00:01", "end": "00:02", "text": "Real."},
                ],
            }
        )
        provider, _ = _provider(gemini_endpoint, payload)

        transcript = await provider.transcribe_recording(_wav(tmp_path))

        assert [s.text for s in transcript.segments] == ["Real."]

    async def test_transcribe_flattens_to_the_abc_shape(
        self, gemini_endpoint: Interactions
    ) -> None:
        provider, _ = _provider(gemini_endpoint)
        payload = base64.b64encode(b"RIFFfake").decode()

        result = await provider.transcribe(
            AudioContent(url=f"data:audio/wav;base64,{payload}", mime_type="audio/wav")
        )

        assert result.text == "On commence. Je suis prêt."
        assert result.language == "fr-CA"
        assert result.is_final is True
        assert result.words == []

    async def test_missing_transcript_raises_with_the_status(
        self, gemini_endpoint: Interactions, tmp_path: Path
    ) -> None:
        provider, _ = _provider(gemini_endpoint, payload="")

        with pytest.raises(STTError, match="invalid JSON transcript"):
            await provider.transcribe_recording(_wav(tmp_path))

    async def test_non_json_answer_raises(
        self, gemini_endpoint: Interactions, tmp_path: Path
    ) -> None:
        provider, _ = _provider(gemini_endpoint, payload="Sure! Here is the transcript:")

        with pytest.raises(STTError, match="invalid JSON transcript"):
            await provider.transcribe_recording(_wav(tmp_path))


class TestTranscript:
    def test_text_labels_each_turn_and_plain_text_does_not(self) -> None:
        transcript = Transcript(
            language="en",
            segments=[
                TranscriptSegment("Speaker 1", "00:00", "00:02", "Hello."),
                TranscriptSegment("Speaker 2", "00:02", "00:04", "Hi."),
            ],
        )

        assert transcript.text == "Speaker 1: Hello.\nSpeaker 2: Hi."
        assert transcript.plain_text == "Hello. Hi."


async def test_close_is_idempotent_and_prevents_new_requests() -> None:
    provider = GeminiSTTProvider(GeminiSTTConfig(api_key="fixture"))
    await provider.close()
    await provider.close()
    with pytest.raises(RuntimeError, match="closed"):
        await provider.transcribe_recording("data:audio/wav;base64,YWJj")
