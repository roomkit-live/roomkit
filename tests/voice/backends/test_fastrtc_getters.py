"""The getter API still selects the provider used by the new import."""

from roomkit_providers.voice import FastRTCVoiceBackend, mount_fastrtc_voice


class TestFastRTCLazyLoader:
    def test_get_fastrtc_backend_returns_class(self) -> None:
        from roomkit.voice import get_fastrtc_backend

        cls = get_fastrtc_backend()
        assert cls is FastRTCVoiceBackend

    def test_get_mount_fastrtc_voice_returns_function(self) -> None:
        from roomkit.voice import get_mount_fastrtc_voice

        fn = get_mount_fastrtc_voice()
        assert fn is mount_fastrtc_voice
