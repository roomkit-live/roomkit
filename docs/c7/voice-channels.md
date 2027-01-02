# Voice Channels

VoiceChannel handles real-time audio conversations with speech-to-text, text-to-speech, and an audio processing pipeline.

## Basic Voice Setup

```python
from roomkit import RoomKit, VoiceChannel
from roomkit.voice.pipeline import AudioPipelineConfig, MockVADProvider, VADEvent, VADEventType
from roomkit.voice.stt import MockSTTProvider
from roomkit.voice.tts import MockTTSProvider
from roomkit.voice.backends import MockVoiceBackend

kit = RoomKit()

# Create providers
backend = MockVoiceBackend()
stt = MockSTTProvider(transcripts=["Hello, how can I help?"])
tts = MockTTSProvider()
vad = MockVADProvider(events=[
    VADEvent(type=VADEventType.SPEECH_START),
    None,
    VADEvent(type=VADEventType.SPEECH_END, audio_bytes=b"audio"),
])

# Create voice channel with pipeline
voice = VoiceChannel(
    "voice-agent",
    stt=stt,
    tts=tts,
    backend=backend,
    pipeline=AudioPipelineConfig(vad=vad),
)
kit.register_channel(voice)
```

## Joining a Voice Session

```python
# Create room and attach voice channel
await kit.create_room(room_id="call-room")
await kit.attach_channel("call-room", "voice-agent")

# Join a participant to the voice session
session = await kit.join(
    room_id="call-room",
    channel_id="voice-agent",
    participant_id="caller-1",
)

# Leave when done
await kit.leave(session)
```

A host serving several organizations passes `organization_id=` to `join()`:
the room is read with that scope first (RFC §17.2), so another
organization's room raises `RoomNotFoundError` and no session joins it or
reaches its recordings. Left unset, the read is unscoped.

`VoiceChannel(session_ending=SessionEnding(silence_seconds=20,
max_duration_seconds=900))` ends a session nobody uses any more, and
`await voice.hang_up(session)` ends one after the assistant's goodbye.

## STT Providers

| Provider | Class | Config | Extra |
|----------|-------|--------|-------|
| Deepgram | `DeepgramSTTProvider` | `DeepgramSTTConfig` | `roomkit-providers>=0.31.0` |
| SherpaOnnx | `SherpaOnnxSTTProvider` | `SherpaOnnxSTTConfig` | `roomkit-providers[sherpa-onnx]>=0.11.0` |
| Gradium | `GradiumSTTProvider` | `GradiumSTTConfig` | `roomkit-providers>=0.31.0` |
| Qwen3-ASR | `SherpaOnnxSTTProvider` | `SherpaOnnxSTTConfig.from_local_model("qwen3-asr-0.6b-int8")` | `roomkit-providers[sherpa-onnx]` |
| Qwen Audio 4 (file + realtime) | `QwenAudioSTTProvider` | `QwenAudioSTTConfig` | `roomkit-providers>=0.34.0` |
| Voxtral 3.1 (Mistral, file + realtime) | `VoxtralSTTProvider` | `VoxtralSTTConfig` | `roomkit-providers>=0.31.0` |
| Mock | `MockSTTProvider` | — | built-in |
| Gemini recordings | `GeminiSTTProvider` | `GeminiSTTConfig` | `roomkit-providers>=0.31.0` |
| Gemini Live captions | `GeminiTranscribeProvider` | `GeminiTranscribeConfig` | `roomkit-providers>=0.31.0` |
| Azure MAI | `AzureMAISTTProvider` | `AzureMAISTTConfig` | `roomkit-providers>=0.31.0` |
| Rime | `RimeSTTProvider` | `RimeSTTConfig` | `roomkit-providers>=0.31.0` |

Import `VoxtralSTTProvider` and `VoxtralSTTConfig` from
`roomkit_providers.stt.voxtral`. Pass `api_key=` and other settings by name.
The default Mini 3.1 stream detects turns and requests the last words at
each turn boundary. For speaker labels use `diarize=True, turn_detection=None`.
The old imports will be removed in a future release.

Import both Gemini recognizers and their configurations from
`roomkit_providers.stt.gemini`. Use `api_key=` and named settings.
For microphone captions, iterate over `GeminiTranscribeProvider.transcribe_stream`
with mono PCM16. For recordings, call `GeminiSTTProvider.transcribe_recording`
with a trusted path. The default `gemini-3.8-flash` returns speaker turns.
Set `model="gemini-transcribe-1"` to get word offsets in `transcript.words`.

Import `AzureMAISTTConfig` and `AzureMAISTTProvider` from
`roomkit_providers.stt.azure_mai`. Pass `endpoint=` and `api_key=` by name.
Use a pipeline VAD to commit one utterance at a time. Omit `language` for
automatic detection. A stream can yield a final transcript before raising
the original microphone error. Catch `roomkit_providers.stt.STTError` for
service failures.

Import `RimeSTTConfig` and `RimeSTTProvider` from `roomkit_providers.stt.rime`.
Pass `api_key=` and the other settings by name. English is the default.
Choose one of 13 languages or set `language="auto"` to detect it per utterance.
Rime yields revised partials and one final when the input ends. Configure
a pipeline VAD or use `batch_mode=True` with explicit `flush_stt()`.
Streams last at most 120 seconds and do not provide speaker labels.
Catch `roomkit_providers.stt.STTError` and inspect `error_type` for the cause.

Import `SherpaOnnxSTTConfig` and `SherpaOnnxSTTProvider` from
`roomkit_providers.stt.sherpa_onnx`. Select a downloaded model with
`SherpaOnnxSTTConfig.from_local_model(name)` or supply trusted local
file paths by keyword. Transducers support streaming. Parakeet TDT,
Whisper, Moonshine v2 and Qwen3-ASR accept complete utterances and batch
previews. Use mono PCM16 and a 2.0.4 runtime. Qwen3-ASR requires
`roomkit-providers>=0.31.0`. Its catalog entry detects language automatically.
With a local VAD, choose `stt_mode="batch"` for a single decode per utterance.

Import `GradiumSTTConfig` and `GradiumSTTProvider` from
`roomkit_providers.stt.gradium`. Supply `api_key=` by name and feed decoded
mono PCM16 at 8, 16, 22.05, 24, 44.1 or 48 kHz. By default, the recognizer
connects on the first block and requests a flush after three consecutive
inactivity predictions above 0.5. The matching acknowledgement confirms
the turn. Use `roomkit[gradium]` for both recognition and synthesis.

Import `QwenAudioSTTConfig` and `QwenAudioSTTProvider` from
`roomkit_providers.stt.qwen_audio`. Pass a QwenCloud key as `api_key=` and the
expected languages in `language_hints`. One stream carries turn after turn
without a pipeline VAD. French and other languages without interim text only
return complete sentences.

For Deepgram, use the native provider directly.

```python
from roomkit_providers.stt.deepgram import DeepgramSTTConfig, DeepgramSTTProvider

stt = DeepgramSTTProvider(DeepgramSTTConfig(
    api_key="...",
    model="nova-2",
    language="en",
))
```

### Speaker labels with a local VAD

A diarizing STT can opt into local VAD by declaring
`supports_segmented_diarization = True` and implementing
`open_diarization_session()`. Return a new recognizer for each binding. Its
`transcribe(audio)` receives complete passages in capture order and returns
one `SpeakerSegment` per speaker utterance, including simultaneous voices.
A returning speaker keeps the same label and epoch across VAD pauses. Each
segment becomes a separate room message. Labels are scoped to their binding.

### STT language per session

A streaming STT fixes its language when the stream opens. RoomKit opens one
stream per utterance (VAD mode) or per turn (continuous mode; a provider that
diarizes or reports `keeps_stream_across_turns` keeps one stream across turns,
ended for a new language), so the language can change between them: `VoiceChannel.set_stt_language(session,
"fr-CA")` applies from the session's next stream, `None` returns to the
provider's configuration, `get_stt_language(session)` reads it back. Only
providers with `supports_language_override` (Deepgram, the mock) are handed
a language. `TranscriptionResult.language`, `TranscriptionEvent.language`
and `PartialTranscriptionEvent.language` carry what the provider reported —
Deepgram Nova-3 in `language="multi"` reports the language most words were
tagged with; a pinned stream reports nothing.

`STTLanguageLock` packages the detect-then-lock loop:

```python
from roomkit import STTLanguageLock, VoiceChannel

voice = VoiceChannel(
    "voice",
    stt=DeepgramSTTProvider(DeepgramSTTConfig(api_key="...", model="nova-3", language="multi")),
    backend=backend,
    pipeline=AudioPipelineConfig(),
    stt_language_lock=STTLanguageLock(
        detect_language="multi",   # every session starts here
        prefer={"fr": "fr-CA"},    # reported -> locked
        lock_after=1,              # agreeing finals before locking
        release_after=2,           # consecutive misses (no text, low confidence,
    ),                             # another language) before detecting again
)
```

Or from a hook, with the same primitives:

```python
@kit.hook(HookTrigger.ON_TRANSCRIPTION)
async def pin_language(event, ctx):
    if event.language == "fr":
        voice.set_stt_language(event.session, "fr-CA")
    return HookResult.allow()
```

## TTS Providers

| Provider | Class | Config | Extra |
|----------|-------|--------|-------|
| ElevenLabs | `ElevenLabsTTSProvider` | `ElevenLabsConfig` | `roomkit[elevenlabs]` |
| SherpaOnnx (VITS/Piper, Kokoro) | `SherpaOnnxTTSProvider` | `SherpaOnnxTTSConfig` | `roomkit-providers[sherpa-onnx]` |
| Gradium | `GradiumTTSProvider` | `GradiumTTSConfig` | `roomkit[gradium]` |
| Qwen3 | `roomkit_providers.tts.qwen3.Qwen3TTSProvider` | `Qwen3TTSConfig` | `roomkit[qwen-tts]` |
| Qwen Audio 4 | `roomkit_providers.tts.qwen_audio.QwenAudioTTSProvider` | `QwenAudioTTSConfig` | `roomkit-providers>=0.34.0` |
| NeuTTS Mini 1 | `roomkit_providers.tts.neutts.NeuTTSProvider` | `NeuTTSConfig` | `roomkit[neutts]` |
| Grok TTS | `GrokTTSProvider` | `GrokTTSConfig` | xAI |
| Gemini TTS | `GeminiTTSProvider` | `GeminiTTSConfig` | `roomkit[gemini]` |
| Fish Audio (Drama 3, S2) | `FishAudioTTSProvider` | `FishAudioTTSConfig` | `roomkit[fish-audio]` |
| Phonon (Gradium, local CPU) | `PhononTTSProvider` | `PhononTTSConfig` | `roomkit_providers.tts.phonon` |
| Voxtral 3 (Mistral) | `VoxtralTTSProvider` | `VoxtralTTSConfig` | `roomkit[mistral-voice]` |
| Mock | `MockTTSProvider` | — | built-in |
| Rime Coda / Mist v3 | `RimeTTSProvider` | `RimeTTSConfig` | `roomkit[rime]` |

Rime TTS streams mono PCM16 at 8/16/24/48 kHz and supports streamed text input.
`synthesize()` returns a WAV data URL. Each synthesis owns its connection, so
cancelling one leaves other calls active. Use `list_voices(language="fr")` to
query voices for the configured model; select a matching voice and language.
The standalone `roomkit-examples/python/voice/tts/voice_rime.py` combines synthesis and transcription.

```python
from roomkit.voice.tts import ElevenLabsConfig, ElevenLabsTTSProvider

tts = ElevenLabsTTSProvider(ElevenLabsConfig(
    api_key="...",
    voice_id="21m00Tcm4TlvDq8ikWAM",
    model_id="eleven_flash_v2_5",
    output_format="pcm_16000",  # a VoiceChannel plays PCM only
))
```

A Voice Channel plays decoded 16-bit PCM (RFC §12.2): a TTS chunk in MP3,
Opus or G.711 is refused before a byte plays, with an error naming the
format. ElevenLabs streams MP3 by default, so give it `output_format="pcm_<rate>"`.

Kokoro runs locally through sherpa-onnx (`kokoro-int8-multi-lang-v1_0` from
sherpa-onnx's `tts-models` release). `lang` names the espeak-ng language of
text that is neither English nor Chinese; without it French is read as English.

Fish Audio's Drama 3 (`model="drama-3"`, the default) is directed in the text:
with `FishAudioTTSConfig(expressive=True)` it performs `[calm]`, `[sigh]` and
`<whisper>…</whisper>`; without it the text is spoken as written. A sentence
with no word to say is never sent (the model invents speech for one): on a
stream it goes with the next sentence. Do not put `StripBrackets` in front of
an expressive provider: it removes the directions.

```python
from roomkit.voice.tts import FishAudioTTSConfig, FishAudioTTSProvider

tts = FishAudioTTSProvider(FishAudioTTSConfig(api_key="...", voice="<voice id>", expressive=True))
```
A voice is an index into `voices.bin` (`ff_siwis` is 30). It speaks 24 kHz.

```python
from roomkit_providers.tts.sherpa_onnx import SherpaOnnxTTSConfig, SherpaOnnxTTSProvider

d = "kokoro-int8-multi-lang-v1_0"
tts = SherpaOnnxTTSProvider(SherpaOnnxTTSConfig(
    model_type="kokoro", model=f"{d}/model.int8.onnx", voices=f"{d}/voices.bin",
    tokens=f"{d}/tokens.txt", data_dir=f"{d}/espeak-ng-data",
    lexicon=f"{d}/lexicon-us-en.txt,{d}/lexicon-zh.txt",
    lang="fr", speaker_id=30, sample_rate=24000,
))
```

### Voices, dialogue and custom voices

Every TTS lists its voices as `VoiceInfo` (`available_voices()` offline,
`list_voices(language=, gender=, query=)` live); `VoiceInfo.id` is what
`synthesize(voice=...)` takes, and the filters behave the same on every
provider (`"fr"` finds `fr-CA` and `fr-FR`). Gemini voices a two-speaker
dialogue in one clip, and `GeminiVoiceLibrary` designs or replicates custom
voices, replication requiring the person's recorded consent.

```python
from roomkit.voice.tts import GeminiTTSConfig, GeminiTTSProvider
from roomkit.voice import DialogueTurn

tts = GeminiTTSProvider(GeminiTTSConfig(api_key="..."))
quebec = await tts.list_voices(language="fr-CA", gender="female")   # 37 voices
audio = await tts.synthesize_dialogue(
    [DialogueTurn(speaker="A", text="Bonjour!"), DialogueTurn(speaker="B", text="Salut!")],
    {"A": quebec[0].id, "B": "fr-ca-advisor-2"},
)
```

Gradium voices two or three speakers together. With `roomkit[gradium]`,
`GradiumTTSProvider.synthesize_dialogue` returns a WAV. For a streaming mix use
`synthesize_dialogue_stream(turns, voices)` with a complete script or
`synthesize_dialogue_stream_input(turns, voices)` with an async iterator of
complete `DialogueTurn` lines. Check `supports_dialogue_streaming` first.
`dialogue_events(turns, voices, separate_output_streams=True)` yields aligned
speaker tracks and timed words. See `roomkit-examples/python/voice/assistants/radio_orbite.py`.

## Voice Backends

Import SIP, RTP, WebTransport, Twilio Media Streams and Buzz huddles from
`roomkit_providers.voice` in version 0.17.0 or later. Pass the backend to
the same RoomKit channel as before.

| Backend | Class | Extra | Use Case |
|---------|-------|-------|----------|
| Local mic/speaker | `LocalAudioBackend` | `roomkit-providers[local-audio]>=0.16.0` | Development/testing |
| FastRTC (WebRTC) | `FastRTCVoiceBackend` | `roomkit-providers[fastrtc]` | Browser-based voice |
| RTP | `RTPVoiceBackend` | `roomkit-providers[rtp]` | VoIP integration |
| SIP | `SIPVoiceBackend` | `roomkit-providers[sip]` | Telephony |
| WebTransport | `WebTransportBackend` | `roomkit-providers[webtransport]` | Low-latency web |
| Twilio Media Streams | `TwilioWebSocketBackend` | `roomkit-providers` | Telephony |
| Buzz huddles | `BuzzHuddleBackend` | `roomkit-providers[buzz]` | Group calls |
| Mock | `MockVoiceBackend` | built-in | Testing |

```python
from roomkit_providers.local_audio import LocalAudioBackend

backend = LocalAudioBackend(input_sample_rate=16000, channels=1)
```

`LocalAudioBackend` reads the microphone and feeds the speaker through
PortAudio's own buffers, from threads: Python held by a C call (an image decoded,
a garbage collection) loses no captured audio and leaves no hole in a response
while the buffers last, 85 ms for the speaker. `output_latency_ms` keeps more:

```python
backend = LocalAudioBackend(aec=aec, output_latency_ms=200)
```

It costs latency: what the buffer keeps delays each response and each cut by as
much, so a value under 85 ms changes nothing. A value that is not positive and
finite raises `ValueError`. A buffer that still runs dry is logged as an output
underflow.

With an `aec`, each captured frame brings the audio that played while it was
captured, placed by counting both devices' samples, so the speaker's buffer adds
nothing to the echo delay. An echo delay past WebRTC's 500 ms is logged as a
warning, once per session.

## Shared Capture Sources

A backend takes the microphone when a session starts and releases it when the
session ends. An `AudioCaptureSource` owns the device instead, so anything that
must listen *before* a session exists — a wake word, a level meter — keeps
running, and the session becomes one subscriber among several.

| Source | Class | Extra | Use Case |
|--------|-------|-------|----------|
| Local microphone | `LocalMicSource` | `roomkit-providers[local-audio]>=0.16.0` | Wake word, always-on capture |
| Mock | `MockCaptureSource` | built-in | Testing |

```python
from roomkit_providers.local_audio import LocalAudioBackend, LocalMicSource

mic = LocalMicSource(sample_rate=24000, backlog_seconds=10)
mic.start()                                        # the device opens once
detector = mic.subscribe(enqueue, name="wakeword") # no session in sight

transport = LocalAudioBackend(source=mic)          # a subscriber, not the owner

mark = mic.mark()                                  # at SPEECH_START
await channel.start_session(                       # once the trigger matched
    room_id, participant_id, connection=None,
    metadata={"capture_since": mark},
)
```

The source retains recent audio in a bounded ring. `mark()` names a position in
it and `subscribe(since=mark)` replays from there before going live; a mark that
has aged out replays what remains and reports `truncated`. Replayed frames take
the ordinary inbound path — no new control point.

Fan-out is synchronous on the capture thread, which keeps AEC's capture and
reference timing in step, so a subscriber must enqueue the frame and return.
`start()` / `stop()` alone acquire and release the device: dropping to zero
subscribers never stops capture, and a detector can safely detach for the
duration of a call — which it should, since source frames are pre-AEC.

### Wake Words

`WakeWordListener` waits for a phrase on a capture source and gives the session
the audio from the phrase on:

```python
from roomkit.voice import WakeWordListener
from roomkit_providers.local_audio import LocalMicSource
from roomkit_providers.pipeline.wake import SherpaOnnxWakeWordDetector

mic = LocalMicSource(sample_rate=24000)
mic.start()
detector = SherpaOnnxWakeWordDetector.kroko_fr(["salut marcel", "hey nova"])
listener = WakeWordListener(mic, detector)

wake = await listener.listen()                     # wake.phrase, wake.confidence
session = await channel.start_session(
    room_id, participant_id, connection=None, metadata=wake.session_metadata()
)
```

`kroko_fr` takes any French phrase of two words or more, with no training. It
needs `roomkit-providers[sherpa-pipeline]>=0.31.0` and `python -m roomkit_providers.local_models download
zipformer-fr-kroko-2025-08-06` (noncommercial weights). Call `listen()` again
after the call. For another engine or language, subclass `WakeWordDetector`:
`process(frame, stream)` returns a `WakeWordDetection` or `None`.

### Local playback suppression

Set `AudioPipelineConfig(denoiser=PlaybackDenoiserProvider(reference))`
to suppress local music. Install `roomkit-providers[local-audio]>=0.16.0`. For each 20 ms
16 kHz mono PCM16LE frame, `reference(frame, stream)` returns the paired
stereo frame or `None`. The host owns the authorized playback tap and excludes
the assistant output already handled by AEC. Signal delay is 60 ms, including
during reference loss. Gain defaults to 12 dB after alignment.

For a local detector, `DenoisedVADProvider(vad, denoiser, delay_ms=50)`
can run DPDFNet on a copy and return the matching recognition samples.
Set the delay to that of the copy denoiser. Both providers are available
from `roomkit.voice.pipeline`.

### Capture Format

`LocalAudioBackend(source=...)` derives its input format from the source and
rejects a contradicting explicit argument; with no source its behaviour is
unchanged.

## Audio Focus

A local transport shares the machine's speakers and microphone with every
other application: music, a video, a notification. An `AudioFocus` lowers them
while a voice session lasts and brings them back when it ends, the way a phone
ducks other apps during a call (RFC §12.13). roomkit decides when; a
`DuckingProvider` does it on its platform.

```python
from roomkit.voice import AudioFocus, AudioFocusConfig
from roomkit_providers.local_audio import LocalAudioBackend

focus = AudioFocus(MyDucking(), AudioFocusConfig(level_db=-15.0, fade_ms=300))
backend = LocalAudioBackend(audio_focus=focus)     # each session holds it

await focus.request("wake-word")                   # ahead of the session
session = await channel.start_session(...)         # the transport requests it
await focus.abandon("wake-word")                   # the session still holds it

await focus.close()                                # at the application's end
```

The focus counts **holders**: the first request lowers the others, the last
abandon brings them back, so a wake word can lower them as the phrase is heard
and hand over to the session without the sound coming back in between. The
transport requests it under the session's id before capture starts and abandons
it at disconnect, on a failed opening and at its close. Without `audio_focus`
nothing is lowered.

A provider's failure fails nothing: `request()` returns `False`, `focus.error`
says why, and the session goes on at the others' own level. A failed lowering
is tried again once every holder has left. Leave the focus out for a session
that joins a call the person is in: lowering the others would lower the call.

A `DuckingProvider` implements `lower(level_db, fade_ms)`, `restore(fade_ms)`
and optionally `close()`. It never lowers the process it runs in (the agent's
voice), raises from `lower` before changing anything when it cannot, and what it
lowered comes back when the process ends, even after a crash.
`MockDuckingProvider` records its calls for tests.

## Interruption Handling

Four strategies for handling user speech during TTS playback:

```python
from roomkit.voice import InterruptionConfig, InterruptionStrategy

voice = VoiceChannel(
    "voice",
    stt=stt,
    tts=tts,
    backend=backend,
    pipeline=AudioPipelineConfig(vad=vad),
    interruption=InterruptionConfig(
        strategy=InterruptionStrategy.CONFIRMED,
        min_speech_ms=300,  # Wait 300ms of sustained speech before interrupting
    ),
)
```

| Strategy | Behavior |
|----------|----------|
| `IMMEDIATE` | Interrupt on any detected speech |
| `CONFIRMED` | Wait for sustained speech (min_speech_ms). Default. |
| `SEMANTIC` | Use BackchannelDetector to ignore "uh-huh", "yeah" |
| `DISABLED` | Never interrupt TTS playback |

## Voice Greeting

Send a greeting when a session starts:

```python
await kit.send_greeting(
    room_id="call-room",
    channel_id="voice-agent",
    greeting="Welcome! How can I help you today?",
    session=session,
)
```

Or configure on the Agent:

```python
from roomkit import Agent

agent = Agent(
    "voice-agent",
    provider=provider,
    greeting="Welcome! How can I help you today?",
    stt=stt,
    tts=tts,
    backend=backend,
    pipeline=AudioPipelineConfig(vad=vad),
)
```

## Voice Hooks

```python
from roomkit import HookTrigger, HookExecution

@kit.hook(HookTrigger.ON_SPEECH_START, execution=HookExecution.ASYNC)
async def on_speech(event, ctx):
    print("User started speaking")

@kit.hook(HookTrigger.ON_TRANSCRIPTION, execution=HookExecution.ASYNC)
async def on_transcription(event, ctx):
    print(f"Transcription: {event.content.body}")

@kit.hook(HookTrigger.BEFORE_TTS)
async def before_tts(event, ctx):
    # Can modify or block TTS text
    return HookResult.allow()

@kit.hook(HookTrigger.ON_BARGE_IN, execution=HookExecution.ASYNC)
async def on_barge_in(event, ctx):
    print("User interrupted the AI")
```

## Audio Bridging

Bridge audio between sessions for human-to-human voice calls:

```python
voice = VoiceChannel("voice", backend=backend, bridge=True)

# With bridge + STT for live transcription
voice = VoiceChannel("voice", stt=stt, backend=backend, bridge=True)
```

Audio bridge supports N-party calls with mixing and cross-rate resampling, with
the pipeline's default windowed sinc: a stream per speaker and listener, released
when either leaves. With `mixing_strategy="mix"`, each listener receives one mix
per 20 ms window, of up to a window of what each other session sent, oldest
first; a session that sent nothing is silence, and a mix of silence alone is
not sent.

Several transports in one room: build the channel on one backend and add the
others with `voice.add_backend(sip_backend)`. The added backend's audio goes
through the same pipeline, bridge and STT; everything sent to one of its
sessions (bridged audio, TTS, transcriptions, the hang-up of `kit.leave()`)
goes out on it. A session finds its transport through `kit.join(..., backend=)`
or by the added backend reporting it holds the session. The channel needs a primary
backend (else `RuntimeError`); closing it closes the added backends.

## DTMF

Send and detect DTMF tones:

```python
# Send DTMF
await voice.send_dtmf(session, digit="1", duration_ms=160)

# Detect DTMF via hook
@kit.hook(HookTrigger.ON_DTMF, execution=HookExecution.ASYNC)
async def on_dtmf(event, ctx):
    print(f"DTMF digit: {event.data['digit']}")
```
