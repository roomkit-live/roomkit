"""The pipeline is available without vendor extras. Old imports point to one implementation."""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

_STAGES = {
    "aec.speex": ("SpeexAECProvider",),
    "aec.webrtc": ("WebRTCAECProvider",),
    "denoiser.aicoustics": ("AICousticsDenoiserConfig", "AICousticsDenoiserProvider"),
    "denoiser.rnnoise": ("RNNoiseDenoiserProvider",),
    "denoiser.sherpa_onnx": ("SherpaOnnxDenoiserConfig", "SherpaOnnxDenoiserProvider"),
    "denoiser.webrtc": ("WebRTCNoiseSuppressorProvider",),
    "turn.smart_turn": ("SmartTurnConfig", "SmartTurnDetector"),
    "vad.sherpa_onnx": ("SherpaOnnxVADConfig", "SherpaOnnxVADProvider"),
}


@pytest.mark.parametrize("module", _STAGES)
def test_old_imports_warn_once_and_share_the_provider(module: str) -> None:
    stage = module.split(".")[0]
    pipeline = "roomkit.voice.pipeline"
    replacement = f"roomkit_providers.pipeline.{stage}"
    for name in _STAGES[module]:
        current = getattr(importlib.import_module(replacement), name)
        paths = [f"{pipeline}.{module}", f"{pipeline}.{stage}"]
        if module not in {"turn.smart_turn", "aec.webrtc"}:
            paths.append(pipeline)
            if module != "denoiser.aicoustics":
                paths.append("roomkit.voice")
        if name == "WebRTCNoiseSuppressorProvider":
            paths.append("roomkit")
        for path in paths:
            previous = importlib.import_module(path)
            with pytest.warns(FutureWarning) as caught:
                assert getattr(previous, name) is current
            assert len(caught) == 1
            assert Path(caught[0].filename) == Path(__file__)
            assert f"from {replacement} import {name}" in str(caught[0].message)


@pytest.mark.parametrize("installed", [False, True])
def test_minimal_pipeline_defers_missing_providers_until_requested(installed: bool) -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from types import ModuleType
if sys.argv[1] == "True":
    sys.modules["roomkit_providers"] = ModuleType("roomkit_providers")
else:
    sys.modules["roomkit_providers"] = None
from roomkit.voice.pipeline import AudioPipeline, EnergyVADProvider, SimpleAGCProvider
from roomkit.voice.pipeline.aec import AECProvider, MockAECProvider
from roomkit.voice.pipeline.turn import MockTurnDetector
from roomkit.voice.pipeline.diarization import DiarizationProvider, MockDiarizationProvider
from roomkit.voice.wake import WakeWordDetector, WakeWordListener
import roomkit.voice
for package, name in [
    (roomkit.voice.pipeline.diarization, "SherpaOnnxDiarizationProvider"),
    (roomkit.voice.wake, "SherpaOnnxWakeWordDetector"),
    (roomkit.voice, "SherpaOnnxWakeWordConfig"),
]:
    try:
        getattr(package, name)
    except ImportError as exc:
        assert "roomkit-providers[sherpa-pipeline]>=0.15.0" in str(exc), exc
    else:
        raise AssertionError(f"{name} accepted without providers")
try:
    from roomkit.voice.pipeline import SherpaOnnxVADProvider
except ImportError as exc:
    assert "roomkit-providers>=0.14.0" in str(exc), exc
else:
    raise AssertionError("missing provider accepted")
""",
            str(installed),
        ],
        check=True,
    )


def test_native_gain_follows_the_pipeline_stream_lifecycle() -> None:
    from roomkit_providers.pipeline.agc import WebRTCAGCProvider

    from roomkit.voice import AudioFrame, VoiceCapability
    from roomkit.voice.pipeline import AudioPipeline, AudioPipelineConfig

    frame = AudioFrame(data=b"\x00\x02" * 160, sample_rate=16000)
    pipeline = AudioPipeline(AudioPipelineConfig(agc=WebRTCAGCProvider()))
    try:
        first = pipeline.process_inbound_stream("alice", frame).frame
        assert first.metadata["agc"] == "webrtc_agc2"
        assert first.data != frame.data
        assert pipeline.process_inbound_stream("alice", frame).frame.data != first.data
        assert pipeline.process_inbound_stream("bob", frame).frame.data == first.data
        pipeline.release_stream("alice")
        assert pipeline.process_inbound_stream("alice", frame).frame.data == first.data
    finally:
        pipeline.close()

    native = AudioPipeline(
        AudioPipelineConfig(agc=WebRTCAGCProvider()),
        backend_capabilities=VoiceCapability.NATIVE_AGC,
    )
    try:
        bypass = native.process_inbound_stream("mic", frame).frame
        assert bypass.data == frame.data
        assert "agc" not in bypass.metadata
    finally:
        native.close()


@pytest.mark.parametrize(
    ("stage", "names", "packages"),
    [
        (
            "diarization",
            ("SherpaOnnxDiarizationConfig", "SherpaOnnxDiarizationProvider"),
            ("roomkit.voice.pipeline.diarization",),
        ),
        (
            "wake",
            ("SherpaOnnxWakeWordConfig", "SherpaOnnxWakeWordDetector"),
            ("roomkit.voice.wake", "roomkit.voice"),
        ),
    ],
)
def test_sherpa_voice_aliases_warn_at_the_call_site(
    stage: str, names: tuple[str, ...], packages: tuple[str, ...]
) -> None:
    replacement = f"roomkit_providers.pipeline.{stage}"
    provider = importlib.import_module(replacement)
    for name in names:
        for path in (*packages, f"{packages[0]}.sherpa_onnx"):
            previous = importlib.import_module(path)
            with pytest.warns(FutureWarning) as caught:
                assert getattr(previous, name) is getattr(provider, name)
            assert len(caught) == 1
            assert Path(caught[0].filename) == Path(__file__)
            assert f"from {replacement} import {name}" in str(caught[0].message)
