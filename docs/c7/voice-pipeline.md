# Voice Pipeline

The audio pipeline sits between the voice backend and STT/TTS, processing audio through pluggable stages.

## Pipeline Architecture

```
Inbound:   Backend -> [Resampler] -> [Recorder] -> [AEC] -> [AGC] -> [Denoiser] -> VAD -> [Diarization] + [DTMF]
Outbound:  TTS -> [PostProcessors] -> [Recorder] -> AEC.feed_reference -> [Resampler] -> Backend
```

All stages are optional except VAD (required for speech detection). Stages in brackets are skipped if not configured.

## Pipeline Configuration

Keep `AudioPipelineConfig`, generic stages and mocks in `roomkit`. With
`roomkit-providers>=0.31.0`, import each external stage and its configuration
from the same package under `roomkit_providers.pipeline`. The previous
imports warn and will be removed in a future release. Install only the
engines you use. For TEN-VAD and DPDFNet, prepare the local files once.

```bash
python -m pip install "roomkit-providers[sherpa-pipeline]>=0.31.0"
python -m roomkit_providers.local_models download ten-vad dpdfnet2
```

```python
from roomkit import VoiceChannel
from roomkit.voice.pipeline import AudioPipelineConfig, VADConfig

pipeline = AudioPipelineConfig(
    resampler=my_resampler,           # Sample rate conversion
    vad=my_vad_provider,              # Voice activity detection (required)
    denoiser=my_denoiser,             # Background noise removal
    diarization=my_diarizer,          # Speaker identification
    aec=my_aec,                       # Echo cancellation
    agc=my_agc,                       # Automatic gain control
    dtmf=my_dtmf_detector,            # DTMF tone detection
    recorder=my_recorder,             # Audio recording
    recording_config=my_rec_config,   # Recording settings
    turn_detector=my_turn_detector,   # Turn-taking detection
    vad_config=VADConfig(
        silence_threshold_ms=500,     # Silence before speech_end
    ),
)

voice = VoiceChannel(
    "voice",
    stt=stt,
    tts=tts,
    backend=backend,
    pipeline=pipeline,
)
```

## Capability-Aware Skipping

AEC and AGC stages automatically skip when the backend declares native capabilities:

```python
from roomkit.voice import VoiceCapability

# If backend has NATIVE_AEC, pipeline skips the AEC stage
# If backend has NATIVE_AGC, pipeline skips the AGC stage
```

## Pipeline Stages Reference

### Resampler

Converts audio between sample rates (e.g., 8kHz SIP to 16kHz STT). A contract
with no resampler gets `SincResamplerProvider`, a windowed sinc (alias 69 to
83 dB down, THD+N under -80 dB, 13 to 31 µs per 20 ms frame, a delay of 1 to
2 ms), or `LinearResamplerProvider` when NumPy is not installed. The audio
bridge, a conference's mix for its speech-to-speech provider and a realtime
session's conversions build the same default.

Outbound, each reply and the bridge's audio to a session are streams of their
own: two playing to one session at once each sound as they would alone, and a
reply's stream is dropped when it ends or is cut, so the next one never opens
with its end. `process_outbound()` converts one stream per session.

```python
from roomkit.voice.pipeline.resampler import NumpyResamplerProvider, SincResamplerProvider

resampler = SincResamplerProvider()  # the default
# The default before: linear interpolation, each frame on its own
resampler = NumpyResamplerProvider()
```

### VAD (Voice Activity Detection)

Detects speech start/end events. Required for the pipeline.

```python
from roomkit.voice.pipeline import MockVADProvider, VADEvent, VADEventType, VADConfig

# Mock for testing
vad = MockVADProvider(events=[
    VADEvent(type=VADEventType.SPEECH_START),
    None,  # No event for this frame
    VADEvent(type=VADEventType.SPEECH_END, audio_bytes=b"speech-data"),
])

# Production: SherpaOnnx VAD (local, offline)
from roomkit_providers.pipeline.vad import SherpaOnnxVADConfig, SherpaOnnxVADProvider

vad = SherpaOnnxVADProvider(SherpaOnnxVADConfig.from_local_model("ten-vad", threshold=0.5))
```

### AEC (Acoustic Echo Cancellation)

Removes echo from the microphone signal caused by speaker output.

```python
# Speex AEC
from roomkit_providers.pipeline.aec import SpeexAECProvider

aec = SpeexAECProvider(sample_rate=16000, frame_size=160, filter_length=1024)

# WebRTC AEC
# pip install "roomkit-providers[webrtc-aec]>=0.14.0"
from roomkit_providers.pipeline.aec import WebRTCAECProvider

aec = WebRTCAECProvider(sample_rate=16000)
```

The pipeline feeds TTS audio as reference to the AEC via `process_outbound()`.
Reference audio is converted to the exact post-resampler capture format, and
AEC state and playback activation are isolated per voice session.
While playback is active, realtime backends keep the render timeline aligned
with capture by feeding hardware silence during jitter gaps. A backend that
also reports the silence it plays between responses (`LocalAudioBackend` in
realtime mode marks its played blocks `reference_continues`) keeps the AEC
running on it until the session ends: bypassed and resumed, WebRTC AEC3 comes
back with its timelines out of step. Elsewhere, ending playback bypasses AEC
but preserves its converged filter until the session ends.

### AGC (Automatic Gain Control)

Normalizes audio volume levels. AGC does not remove background noise; it makes
quiet and loud speech reach downstream denoising, VAD, and STT at a predictable
level.

```python
from roomkit.voice.pipeline import AGCConfig, AudioPipelineConfig, SimpleAGCProvider

agc = SimpleAGCProvider(AGCConfig(target_level_dbfs=-12.0))

# Or let the pipeline create the built-in provider from the config:
pipeline = AudioPipelineConfig(agc_config=AGCConfig(target_level_dbfs=-12.0))
```

Gain state is isolated per stream, near-silence is not amplified, and a peak
limiter prevents PCM clipping. Processed frames expose
`metadata.gain_applied_db`. Backends declaring `NATIVE_AGC` skip this stage.

WebRTC AGC2 runs in the Rust extension and accepts aligned mono or stereo
PCM16 at 8, 16, 32, 44.1 or 48 kHz. The pipeline skips this stage when the
backend advertises `NATIVE_AGC`. Leave `enable_agc` off when you also use a
WebRTC echo canceller with this standalone gain stage.

```python
from roomkit.voice.pipeline import AudioPipelineConfig
from roomkit_providers.pipeline.agc import WebRTCAGCProvider

pipeline = AudioPipelineConfig(agc=WebRTCAGCProvider())
```

### Denoiser

Removes background noise from audio.

```python
# Continuous WebRTC NS (same optional dependency as WebRTC AEC)
from roomkit_providers.pipeline.denoiser import WebRTCNoiseSuppressorProvider

denoiser = WebRTCNoiseSuppressorProvider(sample_rate=24000)

# RNNoise (local, CPU-based): the system librnnoise, else pip install "roomkit-providers[rnnoise]>=0.14.0"
from roomkit_providers.pipeline.denoiser import RNNoiseDenoiserProvider

denoiser = RNNoiseDenoiserProvider()

# ai|coustics Quail with AIC_SDK_LICENSE in the environment
# pip install "roomkit-providers[aicoustics]>=0.17.0"
from roomkit_providers.pipeline.denoiser import AICousticsDenoiserProvider

denoiser = AICousticsDenoiserProvider()

# SherpaOnnx denoiser (local ONNX model)
from roomkit_providers.pipeline.denoiser import SherpaOnnxDenoiserConfig, SherpaOnnxDenoiserProvider

# python -m roomkit_providers.local_models download gtcrn-simple
denoiser = SherpaOnnxDenoiserProvider(SherpaOnnxDenoiserConfig.from_local_model("gtcrn-simple"))

# DPDFNet through the same provider (sherpa-onnx 1.12.30+), streaming
from roomkit_providers.pipeline.denoiser import SherpaOnnxDenoiserConfig, SherpaOnnxDenoiserProvider

denoiser = SherpaOnnxDenoiserProvider(
    SherpaOnnxDenoiserConfig.from_local_model("dpdfnet2")
)
```

`SherpaOnnxDenoiserConfig.model_type` is `"gtcrn"` (default, `gtcrn_simple.onnx`)
or `"dpdfnet"`. DPDFNet models come from sherpa-onnx's `speech-enhancement-models`
release: `dpdfnet_baseline`, `dpdfnet2`, `dpdfnet4`, `dpdfnet8` (16 kHz) and
`dpdfnet2_48khz_hr` (48 kHz). DPDFNet runs sherpa-onnx's streaming denoiser, which
keeps the model's state between frames; its output trails the input by a constant
50 ms. It denoises frames at the model's own rate only: a 16 kHz model needs a
16 kHz pipeline, the 48 kHz model a 48 kHz one, and frames at another rate pass
through unchanged with a warning. The silence gate (`silence_threshold`) stops the
model once the input has been quiet for 100 ms. A DPDFNet config without `model`,
an unknown `model_type`, or `context_frames` (GTCRN's sliding window) set with
DPDFNet is refused when the config is built. A model file of the other family
(its ONNX `model_type` metadata says `gtcrn` under a DPDFNet config, or the
reverse), or an 8 kHz DPDFNet with sherpa-onnx older than 1.13.5, is refused when
the provider is built: sherpa-onnx would end the process on it.
`provider.model_sample_rate` gives the rate the file declares. A stream's model is
kept for the next stream when `reset()` ends it, so a new session does not load it
again; a model that fails to load is reported once, then audio passes through.

WebRTC NS, RNNoise, and ai|coustics accept arbitrary caller chunk sizes without
duplicating or dropping audio; an irregular stream uses a fixed one-native-block
delay (10 ms for WebRTC NS and RNNoise). All built-in denoisers validate PCM
format before creating native state and keep model history isolated per stream.

### Diarization

To identify enrolled voices, configure a VAD and a Sherpa speaker embedding
model. Use one provider per room and a 16 kHz mono PCM16 sample per speaker.

```python
from roomkit_providers.pipeline.diarization import (
    SherpaOnnxDiarizationConfig,
    SherpaOnnxDiarizationProvider,
)

diarizer = SherpaOnnxDiarizationProvider(SherpaOnnxDiarizationConfig(model="speaker.onnx"))
diarizer.enroll_speaker("Alice", diarizer.extract_embedding(pcm, 16000))
```

An unmatched voice yields a result with `speaker_id=None`. For a test
without a model, use the SDK mock.

```python
from roomkit.voice.pipeline.diarization import MockDiarizationProvider

diarizer = MockDiarizationProvider()
```

### DTMF Detection

Detects dual-tone multi-frequency signals (phone keypad tones).

```python
from roomkit.voice.pipeline.dtmf import MockDTMFDetector

dtmf = MockDTMFDetector()
```

DTMF runs in parallel with other pipeline stages (before AEC/AGC/denoiser).

### Audio Recorder

Records inbound and outbound audio.

```python
from roomkit.voice.pipeline.recorder import (
    MockAudioRecorder,
    RecordingChannelMode,
    RecordingConfig,
)

recorder = MockAudioRecorder()
config = RecordingConfig(
    format="wav",
    channels=RecordingChannelMode.MIXED,
)
```

### Turn Detector

Determines when a speaker's turn is complete (post-STT):

```python
from roomkit.voice.pipeline.turn import MockTurnDetector

turn = MockTurnDetector()

# Production: Smart turn detection (ML-based)
# pip install "roomkit-providers[smart-turn]>=0.31.0"
# python -m roomkit_providers.local_models download smart-turn-v3.2-cpu
from roomkit_providers.pipeline.turn import SmartTurnConfig, SmartTurnDetector

turn = SmartTurnDetector(SmartTurnConfig.from_local_model("smart-turn-v3.2-cpu"))
```

Turn detection accumulates transcription fragments until `is_complete=True`, then routes the combined text.

### Backchannel Detector

Classifies short utterances as backchannel (e.g., "uh-huh", "yeah") to prevent false interruptions:

```python
from roomkit.voice.pipeline.backchannel import MockBackchannelDetector

bc = MockBackchannelDetector()
```

Used with `InterruptionStrategy.SEMANTIC`.

### Post-Processors

Custom audio transformations on outbound TTS audio:

```python
from roomkit.voice.pipeline.postprocessor import AudioPostProcessor
```

## Local Models

The sherpa-onnx STT, TTS, VAD and denoiser models and Smart Turn are known by
name, each pinned to its URLs and SHA-256. Download them once, while online
(checked, atomic, skipped when already there):

```bash
python -m roomkit_providers.local_models list
python -m roomkit_providers.local_models download zipformer-en-2023-06-26 kokoro-int8-multi-lang-v1_0 ten-vad smart-turn-v3.2-cpu
```

From Python, `list_local_models(kind=None)` returns the known models
(`list_local_models("sherpa-onnx-tts")` keeps one config's) and
`is_downloaded(model)` says which are there.

then build each config by the model's name. `from_local_model()` never touches
the network; a model that is not downloaded raises `ModelNotDownloadedError`,
whose message is the download command. Other keywords override the model's
settings:

```python
from roomkit.voice.pipeline import AudioPipelineConfig
from roomkit_providers.pipeline.vad import SherpaOnnxVADConfig, SherpaOnnxVADProvider
from roomkit_providers.pipeline.turn import SmartTurnConfig, SmartTurnDetector
from roomkit_providers.stt.sherpa_onnx import SherpaOnnxSTTConfig, SherpaOnnxSTTProvider
from roomkit_providers.tts.sherpa_onnx import SherpaOnnxTTSConfig, SherpaOnnxTTSProvider

stt = SherpaOnnxSTTProvider(SherpaOnnxSTTConfig.from_local_model("zipformer-en-2023-06-26"))
tts = SherpaOnnxTTSProvider(
    SherpaOnnxTTSConfig.from_local_model("kokoro-int8-multi-lang-v1_0", voice="af_heart")
)
pipeline = AudioPipelineConfig(
    vad=SherpaOnnxVADProvider(SherpaOnnxVADConfig.from_local_model("ten-vad")),
    turn_detector=SmartTurnDetector(SmartTurnConfig.from_local_model("smart-turn-v3.2-cpu")),
)
```

Models: streaming STT `zipformer-en-2023-06-26`, `zipformer-en-20M-2023-02-17`,
`zipformer-en-kroko-2025-08-06`, `zipformer-fr-kroko-2025-08-06`,
`nemotron-3.5-asr-streaming-0.6b-560ms-int8` (multilingual, detects the language;
`stream_language="fr"` fixes it); offline STT
`parakeet-tdt-0.6b-v3-int8` (25 European languages), `whisper-tiny.en-int8`,
`whisper-base-int8` (multilingual, `language="fr"` to fix the language),
`moonshine-tiny-en-2026-02-27`, `moonshine-base-en-2026-02-27` (`mode="moonshine"`); TTS
`kokoro-int8-multi-lang-v1_0` (54 named voices), legacy `vits-piper-en_US-amy-low`,
`vits-piper-fr_FR-siwis-medium`, `kitten-nano-en-v0_8-int8`, `kitten-mini-en-v0_8`
(Kitten, English, 8 named voices, `model_type="kitten"`); VAD `ten-vad`, `silero-vad`; denoiser
`gtcrn-simple`, `dpdfnet2` (16 kHz), `dpdfnet2-48khz-hr` (48 kHz); turn
`smart-turn-v3.2-cpu`, `smart-turn-v3.2-gpu`. They live in
`$ROOMKIT_MODELS_DIR`, else `~/.cache/roomkit/models`; `--models-dir` /
`models_dir=` picks another directory. The legacy Piper exports require built-in eSpeak.
Run them separately with Sherpa 1.13.8 or use the native Phonon TTS
provider alongside Sherpa 2.0.4 recognition. A Kokoro voice is named wherever a
speaker id is taken (`voice="ff_siwis"`, per synthesis too).

## Interruption Handling

The `InterruptionHandler` manages what happens when the user speaks during TTS playback:

```python
from roomkit.voice import InterruptionConfig, InterruptionStrategy

config = InterruptionConfig(
    strategy=InterruptionStrategy.CONFIRMED,
    min_speech_ms=300,
    allow_during_first_ms=600,
)
```

For `RealtimeVoiceChannel` with provider-side VAD, `allow_during_first_ms`
guards the provider input after physical playback begins. RoomKit continues to
process the real microphone signal through AEC, AGC, denoising, and recording,
but forwards equal-duration PCM silence to the provider until the guard expires.
This gives an acoustic echo canceller time to converge without letting residual
onset echo trigger a server-side interruption. The guard requires a transport
with playback callbacks; set it to `0` on a headset or another already-clean
audio path when immediate barge-in is more important.

| Strategy | When to Use |
|----------|-------------|
| `IMMEDIATE` | Fast response, accept false positives |
| `CONFIRMED` | Balanced — waits for sustained speech |
| `SEMANTIC` | Ignore backchannel ("uh-huh") using BackchannelDetector |
| `DISABLED` | Never interrupt (e.g., announcements) |

## AudioFrame

Inbound audio is represented as `AudioFrame`:

```python
from roomkit.voice import AudioFrame

frame = AudioFrame(
    data=b"\x00" * 320,   # Raw PCM bytes
    sample_rate=16000,     # Hz
    channels=1,            # Mono
    sample_width=2,        # 16-bit PCM
    timestamp_ms=0.0,
)
```

Pipeline stages annotate `frame.metadata` as they process: `denoiser`, `vad`, `aec`, `agc`, `diarization`, `dtmf` keys.

## Mock Providers for Testing

Every pipeline stage has a mock provider with pre-configured event sequences:

```python
from roomkit.voice.pipeline import (
    MockVADProvider,
    MockDenoiserProvider,
    MockDiarizationProvider,
    MockAGCProvider,
    MockAECProvider,
    MockDTMFDetector,
    MockAudioRecorder,
    MockTurnDetector,
    MockBackchannelDetector,
)
```

Example with mock VAD:

```python
from roomkit.voice.pipeline import MockVADProvider, VADEvent, VADEventType

vad = MockVADProvider(events=[
    VADEvent(type=VADEventType.SPEECH_START),
    None,
    VADEvent(type=VADEventType.SPEECH_END, audio_bytes=b"speech"),
])
```
