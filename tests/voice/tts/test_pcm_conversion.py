"""Clipping and silence in the shared PCM conversion helper."""

import numpy as np

from roomkit.voice.tts.audio_utils import numpy_to_pcm_s16le as _numpy_to_pcm_s16le


class TestNumpyToPcmS16le:
    def test_silence(self):
        samples = np.zeros(100, dtype=np.float32)
        pcm = _numpy_to_pcm_s16le(samples)
        assert len(pcm) == 200  # 100 samples * 2 bytes

    def test_max_amplitude(self):
        samples = np.ones(1, dtype=np.float32)
        pcm = _numpy_to_pcm_s16le(samples)
        value = int.from_bytes(pcm, byteorder="little", signed=True)
        assert value == 32767

    def test_clipping(self):
        samples = np.array([2.0, -2.0], dtype=np.float32)
        pcm = _numpy_to_pcm_s16le(samples)
        assert len(pcm) == 4
        val1 = int.from_bytes(pcm[0:2], byteorder="little", signed=True)
        val2 = int.from_bytes(pcm[2:4], byteorder="little", signed=True)
        assert val1 == 32767
        assert val2 == -32767
