"""Audio data URLs are valid RoomKit attachments."""

import pytest


class TestAudioContentDataURL:
    def test_data_url_accepted(self) -> None:
        from roomkit.models.event import AudioContent

        ac = AudioContent(url="data:audio/wav;base64,AAAA", mime_type="audio/wav")
        assert ac.url.startswith("data:")

    def test_invalid_url_rejected(self) -> None:
        from roomkit.models.event import AudioContent

        with pytest.raises(ValueError, match="URL must start with"):
            AudioContent(url="ftp://example.com/audio.wav", mime_type="audio/wav")

    def test_http_url_still_works(self) -> None:
        from roomkit.models.event import AudioContent

        ac = AudioContent(url="https://example.com/audio.wav", mime_type="audio/wav")
        assert ac.url == "https://example.com/audio.wav"
