# RoomKit

> Pure async Python library for multi-channel conversations with rooms, hooks, and pluggable backends.

## SQLite migration

The SDK no longer ships its own SQLite driver. Install `roomkit-providers>=0.7.0`
and import `SQLiteStore` and `SQLiteSchemaError` from `roomkit_providers.store`.
For an existing file, check `PRAGMA user_version` before switching. Stop writers
and back up the database. Migrate schemas 1 through 11 on a copy using
`roomkit==0.126.0` in isolation. The native driver upgrades 12 and 13 and
opens 14. Never change the version by hand. Follow the
[upgrade procedure](https://github.com/roomkit-live/roomkit-docs/blob/main/docs/guides/migrating-providers.md#upgrade-an-existing-sqlite-database).

## Related Repositories

The SDK uses these repositories in a side-by-side checkout.

| Repo | Path | Purpose |
|------|------|---------|
| **roomkit** | `.` (this repo) | Python library source and tests |
| **roomkit-examples** | `../roomkit-examples/` | Runnable Python and Rust examples grouped by topic, with shared helpers for each language |
| **roomkit-docs** | `../roomkit-docs/` | MkDocs documentation site (42 pages: features, architecture, guides, API reference) |
| **roomkit-specs** | `../roomkit-specs/` | Normative RFC specification (`roomkit-rfc.md`) |

### RFC Conformance

The RFC at `../roomkit-specs/roomkit-rfc.md` is the **normative specification**. All implementations must conform to it. Key invariants enforced by the RFC:

- **Inbound pipeline order** (Section 10.1): route → handle_inbound → identity → lock → idempotency → index → BEFORE_BROADCAST → store → broadcast → AFTER_BROADCAST → unlock. MUST NOT reorder.
- **Permission model** (Section 7): access (READ_WRITE/READ_ONLY/WRITE_ONLY/NONE), muting (suppresses responses, not side effects), visibility filtering.
- **Event indexing**: sequential, atomic, monotonically increasing per room, starting at 0.
- **Chain depth**: default max=5. MUST be enforced to prevent AI-to-AI infinite loops.
- **Voice pipeline** (Section 12): stage ordering, AEC double-feeding prevention, DTMF parallel execution before AEC/AGC/denoiser, recording consent, turn detection latency <200ms.
- **Side effects always collected**: tasks and observations are captured regardless of mute/access. "Muting silences the voice, not the brain."
- **4 conformance levels**: Level 0 (Core, REQUIRED), Level 1 (Transport, RECOMMENDED), Level 2 (Rich, OPTIONAL), Level 3 (Voice, OPTIONAL).

If a proposed change conflicts with the RFC, update the RFC first (in `roomkit-specs`), then update the code.

### Documentation

The docs at `../roomkit-docs/` are a MkDocs Material site. When adding features, update the corresponding docs page. Key structure:
- `docs/features.md` — comprehensive feature reference
- `docs/architecture.md` — architecture overview
- `docs/guides/` — practical guides (resampler, sherpa-onnx, smart-turn, WAV recorder, RTP, SIP)
- `docs/api/` — 27 API reference pages (generated via mkdocstrings)

## Quick Reference

```bash
# Install dependencies
uv sync --extra dev

# Run all checks (lint + typecheck + security + test)
make all

# Run specific checks
uv run ruff check src/roomkit/         # Lint check
uv run ruff check src/roomkit/ --fix   # Lint fix
uv run ruff format src/ tests/         # Format code
uv run ty check src/roomkit/            # Type check (enforced in CI)
uv run bandit -r src/ -c pyproject.toml # Security scan (enforced in CI)

# Run tests
make test                              # All tests, one worker per core
make test-changed                      # Only the tests whose code changed
uv run pytest tests/test_framework.py -v  # Specific test file
make coverage                          # With coverage
```

## Project Structure

```
src/roomkit/
├── __init__.py              # Top-level public API; each package exports its own in __all__
├── _version.py              # Version string (auto-managed)
├── ai_docs.py               # AI documentation helpers (llms.txt, AGENTS.md)
├── core/
│   ├── framework.py         # RoomKit class — central orchestrator
│   ├── _inbound.py          # Inbound message processing pipeline
│   ├── _room_lifecycle.py   # Room CRUD, timers, participant resolution
│   ├── _channel_ops.py      # Channel attach/detach/mute/access/visibility
│   ├── _helpers.py          # Shared helper methods
│   ├── hooks.py             # HookEngine, HookRegistration
│   ├── event_router.py      # Broadcast routing to channels
│   ├── inbound_router.py    # InboundRoomRouter ABC, DefaultInboundRoomRouter
│   ├── locks.py             # RoomLockManager ABC, InMemoryLockManager
│   ├── circuit_breaker.py   # CircuitBreaker (closed/open/half-open)
│   ├── rate_limiter.py      # TokenBucketRateLimiter
│   ├── retry.py             # retry_with_backoff() with RetryPolicy
│   ├── transcoder.py        # DefaultContentTranscoder
│   └── router.py            # ContentTranscoder ABC
├── channels/
│   ├── __init__.py          # Factory functions: SMSChannel(), EmailChannel(), etc.
│   ├── base.py              # Channel ABC
│   ├── transport.py         # TransportChannel (generic transport wrapper)
│   ├── ai.py                # AIChannel (intelligence layer)
│   ├── voice.py             # VoiceChannel (real-time audio with STT/TTS)
│   ├── _voice_hooks.py      # Voice-specific hook implementations
│   ├── _voice_stt.py        # Speech-to-text orchestration
│   ├── _voice_tts.py        # Text-to-speech orchestration
│   ├── _voice_turn.py       # Turn-taking logic for voice channels
│   ├── realtime_voice.py    # RealtimeVoiceChannel (speech-to-speech AI)
│   └── websocket.py         # WebSocketChannel (bidirectional real-time)
├── providers/
│   ├── ai/                  # AIProvider ABC, AIContext, AIResponse, MockAIProvider
│   ├── anthropic/           # AnthropicAIProvider, AnthropicConfig
│   ├── openai/              # OpenAIAIProvider, OpenAIConfig
│   ├── gemini/              # GeminiAIProvider, GeminiConfig
│   ├── mistral/             # MistralAIProvider, MistralConfig
│   ├── vllm/                # VLLMConfig, create_vllm_provider (local AI)
│   ├── openrouter/          # OpenRouterAIProvider, OpenRouterConfig (300+ models)
│   ├── litellm/             # LiteLLMAIProvider, LiteLLMConfig (self-hosted gateway)
│   ├── xai/                 # XAIAIProvider, XAIConfig (Grok) + XAIRealtimeProvider (voice)
│   ├── deepseek/            # DeepSeekAIProvider, DeepSeekConfig (nested thinking object)
│   ├── minimax/             # MiniMaxAIProvider, MiniMaxConfig (reasoning_content on a round)
│   ├── kimi/                # KimiAIProvider, KimiConfig (reasoning_content on a round, required)
│   ├── qwen/                # QwenAIProvider, QwenConfig (Alibaba Model Studio)

│   ├── sms/                 # SMSProvider ABC, MockSMSProvider, phone utils
│   ├── twilio/              # TwilioSMSProvider, TwilioRCSProvider
│   ├── telnyx/              # TelnyxSMSProvider, TelnyxRCSProvider
│   ├── sinch/               # SinchSMSProvider
│   ├── voicemeup/           # VoiceMeUpSMSProvider
│   ├── rcs/                 # RCSProvider ABC, MockRCSProvider
│   ├── email/               # EmailProvider ABC, MockEmailProvider
│   ├── elasticemail/        # ElasticEmailProvider
│   ├── sendgrid/            # SendGridEmailProvider
│   ├── messenger/           # FacebookMessengerProvider, MockMessengerProvider
│   ├── teams/               # BotFrameworkTeamsProvider, MockTeamsProvider
│   ├── whatsapp/            # WhatsAppProvider ABC, WhatsAppPersonalProvider
│   └── http/                # WebhookHTTPProvider, MockHTTPProvider
├── models/
│   ├── enums.py             # All enumerations (ChannelType, EventType, HookTrigger, etc.)
│   ├── event.py             # RoomEvent, content types (Text, Rich, Media, Audio, etc.)
│   ├── room.py              # Room, RoomTimers
│   ├── participant.py       # Participant
│   ├── identity.py          # Identity, IdentityResult, IdentityHookResult
│   ├── delivery.py          # InboundMessage, InboundResult, DeliveryStatus
│   ├── channel.py           # ChannelBinding, ChannelCapabilities, RateLimit, RetryPolicy
│   ├── hook.py              # HookResult, InjectedEvent
│   ├── context.py           # RoomContext (room, bindings, participants, recent_events)
│   ├── task.py              # Task, Observation
│   ├── trace.py             # ProtocolTrace (SIP/RTP debugging)
│   └── framework_event.py   # FrameworkEvent (observability)
├── store/
│   ├── base.py              # ConversationStore ABC
│   ├── memory.py            # InMemoryStore (default)
│   ├── sqlite.py            # Deprecated imports for roomkit_providers.store
│   └── postgres.py          # PostgresStore (asyncpg, multi-process)
├── realtime/
│   ├── base.py              # RealtimeBackend ABC, EphemeralEvent, EphemeralEventType
│   └── memory.py            # InMemoryRealtime (default)
├── sources/
│   ├── base.py              # SourceProvider ABC, SourceStatus, SourceHealth
│   ├── websocket.py         # WebSocketSource
│   ├── sse.py               # SSESource (Server-Sent Events)
│   └── __init__.py          # WhatsAppPersonalSourceProvider (native re-export)
├── voice/
│   ├── __init__.py          # Voice subsystem exports
│   ├── base.py              # AudioChunk, VoiceSession, VoiceCapability, callbacks
│   ├── audio_frame.py       # AudioFrame dataclass (inbound audio)
│   ├── events.py            # BargeInEvent, VADSilenceEvent, SpeakerChangeEvent, etc.
│   ├── stt/                 # Speech-to-text: DeepgramSTT, SherpaOnnxSTT, GradiumSTT, MockSTT
│   ├── tts/                 # Text-to-speech: ElevenLabsTTS, SherpaOnnxTTS, QwenTTS, GradiumTTS, FishAudioTTS, MockTTS
│   ├── interruption.py      # InterruptionHandler, InterruptionConfig, 4 strategies
│   ├── pipeline/            # Audio processing pipeline (10 provider ABCs)
│   │   ├── engine.py        # AudioPipeline orchestrator (inbound + outbound)
│   │   ├── config.py        # AudioPipelineConfig
│   │   ├── debug_taps.py    # Debug tapping for audio inspection
│   │   ├── resampler/       # ResamplerProvider ABC, LinearResampler, SincResampler, Mock
│   │   ├── vad/             # VADProvider ABC, VADEvent, VADConfig, MockVADProvider
│   │   ├── denoiser/        # DenoiserProvider ABC, RNNoiseDenoiserProvider, Mock
│   │   ├── diarization/     # DiarizationProvider ABC, DiarizationResult, Mock
│   │   ├── aec/             # AECProvider ABC, SpeexAECProvider, Mock
│   │   ├── agc/             # AGCProvider ABC, AGCConfig, Mock
│   │   ├── dtmf/            # DTMFDetector ABC, DTMFEvent, Mock
│   │   ├── recorder/        # AudioRecorder ABC, RecordingConfig, Mock
│   │   ├── turn/            # TurnDetector ABC, TurnContext, TurnDecision, Mock
│   │   ├── backchannel/     # BackchannelDetector ABC, Mock
│   │   └── postprocessor/   # AudioPostProcessor ABC
│   ├── realtime/            # Speech-to-speech: GeminiLive, OpenAIRealtime, Mock
│   └── backends/            # Audio transport: FastRTC, RTP, SIP, Local, MockVoiceBackend
└── identity/
    ├── base.py              # IdentityResolver ABC
    └── mock.py              # MockIdentityResolver

tests/
├── conftest.py              # Shared fixtures
├── test_framework.py        # Core RoomKit tests, SimpleChannel fixture
├── test_framework_events.py # Framework event observability
├── test_framework_queries.py # Timeline/query tests
├── test_hooks.py            # Hook system tests
├── test_identity_pipeline.py # Identity resolution tests
├── test_realtime.py         # Ephemeral events (typing, presence, reactions, tool calls)
├── test_router.py           # Event routing and transcoding
├── test_circuit_breaker.py  # Circuit breaker tests
├── test_resilience.py       # Retry and rate limiting tests
├── test_observability.py    # Task/observation tests
├── test_sources_*.py        # Source provider tests
├── test_voice*.py           # Voice subsystem tests
├── test_channels/           # Channel-specific tests
├── test_integration/        # Integration tests
├── text_conformance/        # Same tool scenarios on every AI provider, one driver per wire
└── test_providers/          # Provider-specific tests

examples/                    # Guide to ../roomkit-examples/python/
```

## Architecture Patterns

### ABC + Default Implementation

RoomKit uses abstract base classes with in-memory defaults:

```python
# ABC in base.py
class ConversationStore(ABC):
    @abstractmethod
    async def create_room(self, room: Room) -> Room: ...

# Default in memory.py
class InMemoryStore(ConversationStore):
    async def create_room(self, room: Room) -> Room:
        self._rooms[room.id] = room
        return room

# Usage - default is automatic
kit = RoomKit()  # Uses InMemoryStore
kit = RoomKit(store=PostgresStore(...))  # Custom backend
```

This pattern applies to: `ConversationStore`, `RoomLockManager`, `RealtimeBackend`, `IdentityResolver`, `InboundRoomRouter`.

### Channel Implementation

Channels are created via factory functions in `roomkit.channels`:

```python
from roomkit.channels import SMSChannel
from roomkit.providers.twilio import TwilioConfig, TwilioSMSProvider

# Factory function creates a TransportChannel with the right provider
sms = SMSChannel("sms-main", provider=TwilioSMSProvider(TwilioConfig(...)))
kit.register_channel(sms)
```

For custom channels, extend `Channel` or `TransportChannel`:

```python
from roomkit import Channel

class CustomChannel(Channel):
    channel_type = ChannelType.WEBHOOK

    async def deliver(
        self, event: RoomEvent, binding: ChannelBinding, context: RoomContext
    ) -> ChannelOutput:
        # Send to external system
        return ChannelOutput.empty()
```

### Provider Implementation

```python
from roomkit.providers.sms import SMSProvider

class TwilioSMSProvider(SMSProvider):
    def __init__(self, config: TwilioConfig) -> None:
        self._config = config

    async def send(
        self, event: RoomEvent, to: str, from_: str | None = None
    ) -> ProviderResult:
        # Extract content from event and send via API
        return ProviderResult(success=True, provider_message_id="SM123")

    async def close(self) -> None:
        await self._client.aclose()
```

### Hook Implementation

```python
from roomkit import RoomKit, HookTrigger, HookExecution, HookResult

kit = RoomKit()

# Sync hook — can block/modify events (BEFORE_BROADCAST)
@kit.hook(HookTrigger.BEFORE_BROADCAST)
async def content_filter(event: RoomEvent, ctx: RoomContext) -> HookResult:
    if "spam" in event.content.body.lower():
        return HookResult.block("Spam detected")
    return HookResult.allow()

# Async hook — fire-and-forget side effects (AFTER_BROADCAST)
@kit.hook(HookTrigger.AFTER_BROADCAST, execution=HookExecution.ASYNC)
async def log_event(event: RoomEvent, ctx: RoomContext) -> None:
    await analytics.track("message", {"room": event.room_id})

# Hook with filters — only run for specific channels/directions
@kit.hook(
    HookTrigger.AFTER_BROADCAST,
    execution=HookExecution.ASYNC,
    channel_types={ChannelType.SMS},
    directions={EventDirection.INBOUND},
    priority=10,  # Lower runs first
)
async def sms_audit(event: RoomEvent, ctx: RoomContext) -> None:
    ...
```

### Audio Pipeline (Voice)

The audio pipeline sits between the voice backend and STT, processing audio through pluggable inbound and outbound chains:

```
Inbound:   Backend → [Resampler] → [Recorder] → [DTMF] → [AEC] → [AGC] → [Denoiser] → VAD → [Diarization]
Outbound:  TTS → [PostProcessors] → [Recorder] → AEC.feed_reference → [Resampler] → Backend
```

AEC and AGC stages are automatically skipped when the backend declares `NATIVE_AEC` / `NATIVE_AGC` capabilities via `VoiceCapability` flags.

```python
from roomkit import VoiceChannel
from roomkit.voice.pipeline import AudioPipelineConfig, VADConfig
from roomkit.voice import InterruptionConfig, InterruptionStrategy

# All stages are optional — configure what you need
pipeline = AudioPipelineConfig(
    resampler=my_resampler,
    vad=my_vad_provider,
    denoiser=my_denoiser,
    diarization=my_diarizer,
    aec=my_aec,
    agc=my_agc,
    dtmf=my_dtmf_detector,
    recorder=my_recorder,
    recording_config=my_recording_config,
    turn_detector=my_turn_detector,
    vad_config=VADConfig(silence_threshold_ms=500),
)

voice = VoiceChannel(
    "voice", stt=stt, tts=tts, backend=backend, pipeline=pipeline,
    interruption=InterruptionConfig(strategy=InterruptionStrategy.CONFIRMED, min_speech_ms=300),
)
```

**Provider ABCs** (implement these to add a new provider):

- `ResamplerProvider` — `resample(frame, target_rate, target_channels, target_width) -> AudioFrame`, `close()`
- `VADProvider` — `process(frame) -> VADEvent | None`, `reset()`, `close()`
- `DenoiserProvider` — `process(frame) -> AudioFrame`, `reset()`, `close()`
- `DiarizationProvider` — `process(frame) -> DiarizationResult | None`, `reset()`, `close()`
- `AudioPostProcessor` — `process(frame) -> AudioFrame`, `reset()`, `close()`
- `AGCProvider` — `process(frame) -> AudioFrame`, `reset()`, `close()`
- `AECProvider` — `process(frame) -> AudioFrame`, `feed_reference(frame)`, `reset()`, `close()`
- `DTMFDetector` — `process(frame) -> DTMFEvent | None`, `reset()`, `close()`
- `AudioRecorder` — `start(session, config) -> RecordingHandle`, `stop(handle) -> RecordingResult`, `tap_inbound/outbound(handle, frame)`
- `TurnDetector` — `evaluate(context: TurnContext) -> TurnDecision`
- `BackchannelDetector` — `classify(context: BackchannelContext) -> BackchannelDecision`

**Capability flags** (`voice/base.py`):
- `VoiceCapability.NATIVE_AEC` — backend has built-in echo cancellation; AEC stage is skipped
- `VoiceCapability.NATIVE_AGC` — backend has built-in gain control; AGC stage is skipped
- `VoiceCapability.DTMF_INBAND` — backend sends DTMF as in-band audio tones
- `VoiceCapability.DTMF_SIGNALING` — backend sends DTMF via out-of-band signaling

**Audio bridging** (`voice/bridge.py`):
Direct session-to-session audio forwarding for human-to-human voice calls, bypassing STT/TTS. Enabled via `VoiceChannel("voice", backend=backend, bridge=True)`. Audio flows through the inbound pipeline, then the bridge forwards each processed frame to other sessions in the same room via `send_audio_sync()`, passing through the outbound pipeline (recorder tap, AEC reference, resampler) per target. `AudioBridge` is a concrete class — not an ABC — with `AudioBridgeConfig(max_participants=10, mixing_strategy="forward"|"mix", mixer=MixerProvider|None)`. For N-party calls use `mixing_strategy="mix"`: 2-source sum with clipping, 3+ source averaging with int16 clamping, int32 accumulation; each listener gets one mix per 20 ms window, of up to a window of what each other session sent, oldest first; a session that sent nothing is silence, and a mix of silence alone is not sent. `MixerProvider` ABC in `voice/pipeline/mixer/base.py` — `NumpyMixerProvider` (~20x faster, auto-detected) and `PythonMixerProvider` (zero-dep fallback). Cross-rate resampling: when participants have different sample rates (SIP 8kHz + WebRTC 48kHz), the bridge converts each frame to the listener's rate before mixing and before the outbound pipeline, with a resampler of its own (the windowed sinc with NumPy, linear interpolation without), one stream per (source, listener) pair, released when a session leaves. Bridge operates alongside STT/TTS (not either/or): `bridge=True, stt=provider` gives bridging plus live transcription; `bridge=True, tts=provider` lets AI speak into bridged calls via `say()`. `set_bridge_filter(fn)` on `VoiceChannel` registers a synchronous per-frame filter for muting or gain adjustment (runs as the frame is forwarded: in the pipeline's frame callback, or after a `BEFORE_BRIDGE_AUDIO` hook when one is registered; must complete < 1ms). `BEFORE_BRIDGE_AUDIO` hook fires per-frame before forwarding — supports `HookResult.block()` to drop frames; fires via event loop only when hooks are registered (zero overhead otherwise). `BridgeAudioEvent(session, frame, room_id)` is the hook event type.

**Outbound DTMF** (`channels/voice.py` → `voice/backends/`):
`VoiceChannel.send_dtmf(session, digit, duration_ms=160)` sends an RFC 4733 telephone-event to the remote party. The digit must be `'0'-'9'`, `'*'`, `'#'`, or `'A'-'D'`; `duration_ms` must be 1–10000. Raises `ValueError` on invalid input, `RuntimeError` if no backend or session is ended. SIP and RTP backends implement this; others raise `NotImplementedError`.

**InterruptionHandler** (`voice/interruption.py`):
Four strategies for handling user speech during TTS playback:
- `IMMEDIATE` — interrupt on any speech (matches legacy `enable_barge_in=True`)
- `CONFIRMED` — wait for `min_speech_ms` of sustained speech (default)
- `SEMANTIC` — use `BackchannelDetector` to ignore acknowledgements ("uh-huh", "yeah")
- `DISABLED` — ignore speech during playback (matches legacy `enable_barge_in=False`)

Legacy `enable_barge_in`/`barge_in_threshold_ms` params are automatically mapped to the appropriate strategy.

**Turn detection** (`voice/pipeline/turn/base.py`):
`TurnDetector` integrates post-STT in `VoiceChannel._process_speech_end()`. Transcription fragments accumulate in `_pending_turns` until the detector returns `is_complete=True`, at which point the combined text is routed. `ON_TURN_COMPLETE` and `ON_TURN_INCOMPLETE` hooks fire accordingly.

**AudioFrame** (`voice/audio_frame.py`) is the inbound audio unit:

```python
@dataclass
class AudioFrame:
    data: bytes
    sample_rate: int = 16000
    channels: int = 1
    sample_width: int = 2        # bytes per sample (2 = 16-bit PCM)
    timestamp_ms: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
```

Pipeline stages annotate `frame.metadata` as they process (e.g., `denoiser`, `vad`, `aec`, `agc`, `diarization`, `dtmf` keys).

**Mock providers** (each in its provider's `mock.py`, e.g. `voice/pipeline/vad/mock.py`) — 9 mocks for testing: `MockVADProvider`, `MockDenoiserProvider`, `MockDiarizationProvider`, `MockAGCProvider`, `MockAECProvider`, `MockDTMFDetector`, `MockAudioRecorder`, `MockTurnDetector`, `MockBackchannelDetector`. All accept pre-configured event sequences:

```python
from roomkit.voice.pipeline import MockVADProvider, VADEvent, VADEventType

vad = MockVADProvider(events=[
    VADEvent(type=VADEventType.SPEECH_START),
    None,  # no event for this frame
    VADEvent(type=VADEventType.SPEECH_END, audio_bytes=b"speech"),
])
```

### Realtime Ephemeral Events

Typing, presence, reactions, and tool calls are ephemeral — not stored in history:

```python
# Publish typing indicator
await kit.publish_typing("room-1", "alice", is_typing=True)

# Publish presence
await kit.publish_presence("room-1", "alice", "online")  # online/away/offline

# Publish reaction
await kit.publish_reaction("room-1", "alice", target_event_id="evt-123", emoji="thumbsup")

# Publish read receipt
await kit.publish_read_receipt("room-1", "alice", event_id="evt-123")

# Publish tool call event (manual — AIChannel does this automatically)
await kit.publish_tool_call("room-1", "ai-agent", [
    {"id": "tc1", "name": "search", "arguments": {"q": "test"}}
], EphemeralEventType.TOOL_CALL_START)

# Subscribe to ephemeral events for a room
sub_id = await kit.subscribe_room("room-1", my_callback)
await kit.unsubscribe_room(sub_id)
```

#### Tool Call Events

AIChannel automatically broadcasts `TOOL_CALL_DELTA`, `TOOL_CALL_START` and `TOOL_CALL_END`
ephemeral events when executing tools in its tool loop, whatever the provider streams
(`TOOL_CALL_DELTA` only where the provider streams a call's arguments). The streamed text
stays clean — no inline XML.

- **TOOL_CALL_DELTA** payload: `{tool_calls: [{id, name, arguments_chars}], round, channel_id}`
- **TOOL_CALL_START** payload: `{tool_calls: [{id, name, arguments}], round, channel_id}`
- **TOOL_CALL_END** payload: `{tool_calls: [{id, name, result}], round, channel_id, duration_ms}`

DELTA fires while the model composes a call's arguments, carrying the running size and
**never the argument content**; an empty `tool_calls` is the terminal frame saying the
composition ended, which a round that never reaches START (cancelled, out of rounds, out
of time, provider failure, retry, or fallback) still sends. A retry begins a new
composition attempt, so its cumulative character counts restart from zero.

Results in END events are preview-truncated to 500 characters. Events are best-effort
(failures are logged at DEBUG, never break the tool loop).

### Sources (Event-Driven Providers)

Sources maintain persistent connections and push events into the framework:

```python
from pathlib import Path

from roomkit_providers.whatsapp.personal import WhatsAppDevice
from roomkit.sources import WhatsAppPersonalSourceProvider

# Link a test device in a new private directory before connecting.
device = WhatsAppDevice(Path.home() / ".roomkit" / "whatsapp")
source = WhatsAppPersonalSourceProvider(device, live_only=True)
await kit.attach_source(
    "whatsapp-personal", source,
    auto_restart=True,            # Auto-restart on failure
    max_restart_attempts=5,       # Give up after 5 failures
    max_concurrent_emits=20,      # Backpressure control
)

# Check health
health = await kit.source_health("whatsapp-personal")
sources = kit.list_sources()  # {channel_id: SourceStatus}

# Detach
await kit.detach_source("whatsapp-personal")
```

### Resilience Patterns

```python
from roomkit.models import RateLimit, RetryPolicy

# Rate limit and retry with exponential backoff, per channel binding
await kit.attach_channel("room-1", "sms-out",
    rate_limit=RateLimit(max_per_second=1.0, max_per_minute=30.0),
    retry_policy=RetryPolicy(max_retries=3, base_delay_seconds=1.0, max_delay_seconds=60.0),
)

# Each transport channel has a circuit breaker: 5 failed deliveries (retries
# included) open it, deliveries are skipped for 60 s, then one probe goes through.
@kit.on("circuit_breaker_opened")
async def breaker_opened(event):
    logger.warning("Deliveries to %s suspended", event.data["channel_id"])

@kit.on("circuit_breaker_closed")
async def breaker_closed(event):
    logger.info("Deliveries to %s resumed", event.data["channel_id"])
```

### Room Timers

```python
from roomkit import RoomTimers

# Create room with auto-pause after 5 min, auto-close after 1 hour
room = await kit.create_room(
    room_id="support-123",
    timers=RoomTimers(inactive_after_seconds=300, closed_after_seconds=3600),
)

# Adjust timers on an existing room later (no model_copy needed)
await kit.set_room_timers("support-123", RoomTimers(closed_after_seconds=7200))

# Check timers for one room
room = await kit.check_room_timers("support-123")

# Batch check all rooms (call periodically, e.g. every 60s)
transitioned = await kit.check_all_timers()
```

### Delivery Status Tracking

```python
from roomkit import DeliveryStatus

@kit.on_delivery_status
async def track_delivery(status: DeliveryStatus) -> None:
    if status.status == "failed":
        logger.error("Message %s failed: %s", status.message_id, status.error_message)

# Process status webhooks from providers
await kit.process_delivery_status(status)
```

### Framework Events (Observability)

```python
# Listen for framework-level events (not message events)
@kit.on("room_created")
async def on_room_created(event):
    logger.info("Room created: %s", event.data["room_id"])

@kit.on("source_error")
async def on_source_error(event):
    logger.error("Source failed: %s", event.data["error"])

# Event types: room_created, room_closed, room_paused,
# room_channel_attached, room_channel_detached,
# channel_connected, channel_disconnected,
# voice_session_started, voice_session_ended,
# source_attached, source_connected, source_disconnected,
# source_detached, source_error, source_exhausted
```

## Code Style

### Required in All Files

```python
from __future__ import annotations  # Always first import
```

### Models Use Pydantic

```python
from pydantic import BaseModel, Field

class Room(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    status: RoomStatus = RoomStatus.ACTIVE
    metadata: dict[str, Any] = Field(default_factory=dict)
```

### Async-First

All I/O operations must be async:

```python
# Correct
async def send(self, event: RoomEvent, to: str) -> ProviderResult:
    response = await self._client.post(...)
    return ProviderResult(success=True, provider_message_id=response["id"])

# Wrong — blocks event loop
def send(self, event: RoomEvent, to: str) -> ProviderResult:
    response = requests.post(...)  # Never use sync HTTP
```

### Type Hints Required

```python
# All public methods must have type hints
async def process_inbound(self, message: InboundMessage) -> InboundResult:
    ...

# Use | for unions (Python 3.12+)
def get_room(self, room_id: str) -> Room | None:
    ...
```

### Imports

```python
# Standard library
from __future__ import annotations
import asyncio
from typing import TYPE_CHECKING, Any

# Third party (if needed)
import httpx2

# Local imports — absolute from roomkit
from roomkit.models import Room, RoomStatus

# TYPE_CHECKING imports for circular dependencies
if TYPE_CHECKING:
    from roomkit import RoomKit
```

## Testing Patterns

### Test Class Structure

```python
class TestFeatureName:
    async def test_specific_behavior(self) -> None:
        """Docstring describing what is tested."""
        kit = RoomKit()
        # ... test code
        assert result.expected == actual
```

### Use SimpleChannel for Tests

```python
from tests.test_framework import SimpleChannel

async def test_something() -> None:
    kit = RoomKit()
    ch = SimpleChannel("test-ch")
    kit.register_channel(ch)
    await kit.create_room(room_id="r1")
    await kit.attach_channel("r1", "test-ch")
```

### Async Test Methods

All test methods that use async code must be `async def`:

```python
# Correct
async def test_create_room(self) -> None:
    kit = RoomKit()
    room = await kit.create_room()
    assert room.status == RoomStatus.ACTIVE
```

## Common Tasks

### Where an implementation lives

Placement follows the **ABC**, never the vendor. `providers/` is the
messaging-and-AI provider subsystem holding its own ABCs (`providers/ai/base.py`,
`providers/sms/base.py`, …); every other subsystem keeps implementations beside
its own ABC, flat, one file each:

| Contract | ABC | Implementations |
|---|---|---|
| `AIProvider`, `SMSProvider`, `EmailProvider`, `RCSProvider`, … | `providers/<kind>/base.py` | `providers/<vendor>/<kind>.py` |
| `ConferenceBackend` | `conference/base.py` | `conference/<name>.py` |
| `VoiceBackend` | `voice/backends/base.py` | `voice/backends/<name>.py` |
| `STTProvider` / `TTSProvider` | `voice/stt/base.py`, `voice/tts/base.py` | `voice/stt/<name>.py`, `voice/tts/<name>.py` |
| `MediaRecorder` | `recorder/base.py` | `recorder/<name>.py` |
| pipeline stages | `voice/pipeline/<stage>/base.py` | `voice/pipeline/<stage>/<name>.py` |

A vendor spanning two contracts is split, not gathered — Twilio lives in
`providers/twilio/` (SMS, RCS) *and* `voice/backends/twilio_ws.py` (voice);
ElevenLabs in `providers/elevenlabs/` (realtime) *and* `voice/tts/elevenlabs.py`
(synthesis). Neither implementation imports from the other's directory: each
carries its own config dataclass. The question to ask is "which contract does
this satisfy", never "who sells it".

### Adding a New Provider

For a messaging or AI provider — one implementing an ABC that lives under
`providers/`:

1. Create config in `providers/<name>/config.py`
2. Create provider in `providers/<name>/<type>.py`
3. Create webhook parser if needed: `parse_<name>_webhook()`
4. Export from the provider package's `__init__.py` (its `__all__`)
5. Add tests in `tests/test_<name>_provider.py`
6. For an `AIProvider`: register it with the text conformance suite
   (`tests/text_conformance/`). A provider on an existing wire adds one entry
   to that family's `wires()`; a new wire gets its own driver module. The suite
   fails on a provider class with neither a driver nor an exemption, with its
   reason, in `registry.EXEMPT`

### Adding a New Backend (subsystem ABC)

For a `ConferenceBackend`, `VoiceBackend`, `STTProvider`, `TTSProvider`,
`MediaRecorder`, `ConversationStore`, `RealtimeBackend` or `IdentityResolver`:

1. Create the implementation beside the ABC it implements — `conference/<name>.py`,
   `voice/stt/<name>.py`, `recorder/<name>.py` — with its own config dataclass in
   the same file
2. Declare capabilities honestly where the ABC has a capability flag: what is
   wired, not what the vendor's product can do
3. Add optional runtime deps as their own `pyproject.toml` extra, named for the
   vendor, imported lazily behind `try/except ImportError`
4. Export from the subsystem `__init__.py` (its `__all__`); a module that
   needs an optional dependency at import is exported lazily
   (`roomkit._lazy.lazy_exports`), so `import roomkit` never needs the extra
5. Add contract tests that need no network, plus an integration suite skipped
   when the service is absent

### Adding a New Channel Type

1. Add enum value to `ChannelType` in `models/enums.py`
2. Create channel class extending `TransportChannel` or `Channel`
3. Export from `channels/__init__.py`: list it in `roomkit.channels.__all__`
4. Add to main `roomkit/__init__.py` exports

### Adding a New Pipeline Provider

1. Create provider in the appropriate subdirectory, e.g. `voice/pipeline/vad/silero.py`, implementing the corresponding ABC (`VADProvider`, `DenoiserProvider`, `DiarizationProvider`, `AGCProvider`, `AECProvider`, `DTMFDetector`, `AudioRecorder`, `AudioPostProcessor`, `TurnDetector`, or `BackchannelDetector`)
2. Implement `name` property, `process()` (or `evaluate()` for TurnDetector/BackchannelDetector), and `reset()` / `close()`
3. Add a corresponding mock to the provider's `mock.py` (e.g. `voice/pipeline/vad/mock.py`)
4. Export from the subdirectory's `__init__.py` and from `voice/pipeline/__init__.py`
5. Add tests in `tests/test_audio_pipeline.py`

### Adding a New Hook Trigger

1. Add enum value to `HookTrigger` in `models/enums.py`
2. Add firing logic in appropriate mixin (`_inbound.py`, `_room_lifecycle.py`, etc.)
3. Add tests

## Boundaries

### Always Do

- Run `make all` before committing (lint + typecheck + security + test)
- Add tests for new features
- List every new public name in its package's `__all__`: a name is public only
  there, and documents and examples import it from there
- Follow existing ABC patterns for new pluggable backends
- Use `model_copy(update={...})` for Pydantic model updates (immutable pattern)

### Ask First

- Adding new dependencies to `pyproject.toml`
- Changing public API signatures
- Modifying hook trigger behavior
- Changes to the inbound processing pipeline

### Never Do

- Modify `_version.py` manually
- Use synchronous I/O (requests, open()) in async methods
- Add `print()` statements — use `logging.getLogger("roomkit.xxx")`
- Break backward compatibility of public API
- Commit without running tests
- Add secrets or credentials to code

## Key Concepts

### Room Lifecycle

```
ACTIVE → PAUSED → CLOSED → ARCHIVED
         ↑          ↓
         └──────────┘ (can close from paused)
```

Timers: `inactive_after_seconds` (ACTIVE→PAUSED), `closed_after_seconds` (→CLOSED).

### Channel Access

```
READ_WRITE  — receives and sends messages (default)
READ_ONLY   — receives messages only
WRITE_ONLY  — sends messages only
NONE        — temporarily disabled
```

Channels can also be muted/unmuted per binding: `kit.mute("room", "channel")`.

### Event Flow

```
Inbound Message
    → InboundRoomRouter.route()           # Find target room
    → Channel.handle_inbound()            # Parse external → RoomEvent
    → IdentityResolver.resolve()          # Identify sender
    → Identity hooks                      # ON_IDENTITY_AMBIGUOUS/UNKNOWN
    → Room lock acquired
    → Idempotency check
    → BEFORE_BROADCAST hooks              # Sync: can block/modify
    → Store event + update room counters
    → EventRouter.broadcast()             # Deliver to all channels
        → Content transcoding             # Adapt content per channel capabilities
        → Rate limiting                   # TokenBucketRateLimiter
        → Retry with backoff              # RetryPolicy per binding
    → AFTER_BROADCAST hooks               # Async: logging, analytics, side effects
    → Framework event emitted             # Observability
```

### Identity Resolution

```python
# IdentityResult statuses and their hooks:
IDENTIFIED      → No hook, participant_id stamped on event
AMBIGUOUS       → ON_IDENTITY_AMBIGUOUS hook
PENDING         → ON_IDENTITY_AMBIGUOUS hook
UNKNOWN         → ON_IDENTITY_UNKNOWN hook
REJECTED        → ON_IDENTITY_UNKNOWN hook; held when no hook answers

# Hook can return:
IdentityHookResult.resolved(identity)  # Identity found
IdentityHookResult.pending(candidates) # Wait for manual resolution
IdentityHookResult.challenge(inject)   # Ask sender to identify
IdentityHookResult.reject(reason)      # Block the message
```

### Content Types

```python
TextContent         # Plain text with optional language
RichContent         # HTML/Markdown with buttons, cards, quick replies
MediaContent        # Image/video/document with MIME type
AudioContent        # Audio file with optional transcript
VideoContent        # Video with optional thumbnail
LocationContent     # Latitude/longitude with label/address
CompositeContent    # Multi-part (text + media + location in one event)
TemplateContent     # Pre-approved templates (WhatsApp Business)
EditContent         # Edit a previously sent message
DeleteContent       # Delete a previously sent message
SystemContent       # System notifications with code & data
```

### Hook Triggers

```
Event Pipeline:      BEFORE_BROADCAST, AFTER_BROADCAST
Channel Lifecycle:   ON_CHANNEL_ATTACHED, ON_CHANNEL_DETACHED, ON_CHANNEL_MUTED, ON_CHANNEL_UNMUTED
Room Lifecycle:      ON_ROOM_CREATED, ON_ROOM_PAUSED, ON_ROOM_CLOSED
Identity & Members:  ON_IDENTITY_AMBIGUOUS, ON_IDENTITY_UNKNOWN, ON_PARTICIPANT_IDENTIFIED,
                     ON_PARTICIPANT_JOINED, ON_PARTICIPANT_LEFT
Delivery:            ON_DELIVERY_STATUS
Side Effects:        ON_TASK_CREATED, ON_ERROR
Voice:               ON_SPEECH_START, ON_SPEECH_END, ON_TRANSCRIPTION, BEFORE_TTS, AFTER_TTS
Voice Pipeline:      ON_VAD_SILENCE, ON_VAD_AUDIO_LEVEL, ON_SPEAKER_CHANGE, ON_BARGE_IN, ON_TTS_CANCELLED
                     ON_DTMF, ON_TURN_COMPLETE, ON_TURN_INCOMPLETE, ON_BACKCHANNEL,
                     ON_RECORDING_STARTED, ON_RECORDING_STOPPED
Audio Levels:        ON_INPUT_AUDIO_LEVEL, ON_OUTPUT_AUDIO_LEVEL
Tool Execution:      BEFORE_TOOL_USE, ON_TOOL_CALL (unified — fires from AIChannel and RealtimeVoiceChannel),
                     AFTER_TOOL_ROUND (AIChannel, between two rounds), ON_USER_INPUT_REQUIRED
Realtime Voice:      ON_REALTIME_TEXT_INJECTED, ON_REALTIME_DELEGATION
```

The triggers a turn fires (`roomkit.TURN_TRIGGERS`: BEFORE_AI_GENERATION,
ON_AI_THINKING, ON_AI_RESPONSE, BEFORE_TOOL_USE, AFTER_TOOL_ROUND,
ON_TOOL_CALL, ON_USER_INPUT_REQUIRED, ON_SPEAK_DECISION, ON_THOUGHT,
ON_PLAN_UPDATED) fire on the turn executor: `@kit.hook(...)` registers them on
the kit's own executor, and refuses one an agent the kit holds by its
declaration alone could fire (register it on that agent's executor,
`executor.hook(...)`; RFC §10.6.6).

Common triggers grouped for quick reference; RFC §9.2 lists the complete,
authoritative set (65 implemented) with per-trigger execution mode and status.
