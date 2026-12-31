# RoomKit

[![PyPI](https://img.shields.io/pypi/v/roomkit)](https://pypi.org/project/roomkit/)
[![Python](https://img.shields.io/pypi/pyversions/roomkit)](https://pypi.org/project/roomkit/)
[![License](https://img.shields.io/github/license/roomkit-live/roomkit)](LICENSE)

**Pure async Python 3.12+ framework for multi-channel conversation orchestration.**

RoomKit gives you one abstraction — the **room** — to wire together any combination of SMS, WhatsApp, Email, Teams, Telegram, Discord, Voice, Video, Conference, WebSocket, and AI channels. Messages flow in, pass through a hook pipeline, get routed to the right agent, and broadcast out to every attached channel. You focus on the conversation logic; the framework handles routing, transcoding, audio processing, video processing, and agent handoffs.

**Website:** [roomkit.live](https://www.roomkit.live) &nbsp;|&nbsp; **Docs:** [roomkit.live/docs](https://www.roomkit.live/docs/) &nbsp;|&nbsp; **API Reference:** [roomkit.live/docs/api](https://www.roomkit.live/docs/api/)

---

## How it works

![RoomKit architecture](docs/diagrams/architecture.svg)

Every channel implements the same interface: `handle_inbound()` converts a provider message into a `RoomEvent`, and `deliver()` pushes events out. Channels have two categories: **transport** (delivers to external systems) and **intelligence** (generates content, like AI agents).

> **Provider-agnostic.** Intelligence providers are pluggable (Anthropic, OpenAI, Gemini, Mistral, Ollama, PolarGrid, …) — pick any; nothing assumes a single vendor. An **image tool result** (`AIToolResultPart.result` carrying an `AIImagePart` — e.g. a screenshot tool) reaches the model as a real image on providers whose chat APIs accept multimodal turns: Anthropic embeds it in the `tool_result` block, while OpenAI, Mistral, Ollama, Gemini, and PolarGrid keep the tool message text-only and carry the image on a synthetic `user` message in their native shape (Ollama `images`, OpenAI/Mistral/PolarGrid `image_url`, Gemini inline-bytes `Part`). Whether the model can actually *see* it is the model's capability, not RoomKit's — point a vision-capable model (gpt-6-sol, Gemini, a Qwen-VL/llava on Ollama, a Canadian-hosted qwen on PolarGrid, …) at it; a text-only model simply won't use the image.

### Message flow

![Message flow through a room](docs/diagrams/message-flow.svg)

An inbound message is normalized into a `RoomEvent`, passes through the hook pipeline (where it can be blocked, modified, or enriched), gets stored, then fans out to every attached channel. AI agents generate responses that re-enter the same pipeline.

---

## Quickstart

```bash
python -m pip install roomkit "roomkit-providers>=0.33.0"
```

### Example: AI chatbot in 20 lines

```python
import asyncio
from roomkit import (
    AIChannel,
    ChannelCategory,
    InboundMessage,
    RoomKit,
    TextContent,
    WebSocketChannel,
)
from roomkit_providers.llm.anthropic import Anthropic, AnthropicConfig

async def main():
    kit = RoomKit()

    # One channel for the user, one for AI
    ws = WebSocketChannel("ws-user")
    ai = AIChannel("assistant", provider=Anthropic(
        AnthropicConfig(api_key="sk-...", model="claude-opus-5")
    ), system_prompt="You are a helpful assistant.")

    kit.register_channel(ws)
    kit.register_channel(ai)

    # Create a room and wire everything together
    await kit.create_room(room_id="chat")
    await kit.attach_channel("chat", "ws-user")
    await kit.attach_channel("chat", "assistant", category=ChannelCategory.INTELLIGENCE)

    # Process a message — AI responds automatically
    await kit.process_inbound(InboundMessage(
        channel_id="ws-user", sender_id="user-1",
        content=TextContent(body="What is RoomKit?"),
    ))

asyncio.run(main())
```

That's it. The message flows through the hook pipeline, gets routed to the AI channel, and the response is broadcast back to the WebSocket.

### Example: Multi-channel bridge

The same room can bridge any mix of channels — a user on SMS, another on WhatsApp, and an AI assistant all sharing one conversation:

```python
from roomkit_providers.sms.twilio import TwilioSMS
from roomkit_providers.whatsapp.twilio import TwilioWhatsApp

kit = RoomKit()

sms = SMSChannel("sms", provider=TwilioSMS(config))
wa = WhatsAppChannel("whatsapp", provider=TwilioWhatsApp(config))
ai = AIChannel("assistant", provider=...)

for ch in [sms, wa, ai]:
    kit.register_channel(ch)

await kit.create_room(room_id="support-case-42")
await kit.attach_channel("support-case-42", "sms")
await kit.attach_channel("support-case-42", "whatsapp")
await kit.attach_channel("support-case-42", "assistant", category=ChannelCategory.INTELLIGENCE)

# Message from SMS → broadcast to WhatsApp + AI
# AI reply → broadcast to SMS + WhatsApp
```

Content is automatically transcoded between channel capabilities (rich → text fallback, media handling, etc.).

See the [Python catalogue](https://github.com/roomkit-live/roomkit-examples/tree/main/python)
for runnable examples by topic and the [local setup](examples/README.md) for a first run.

---

## Installation

RoomKit's core has three dependencies (`pydantic`, `pyyaml` for skill frontmatter, and `httpx2`, the HTTP client). Everything else is optional:

```bash
pip install roomkit                    # core only
pip install roomkit[anthropic]         # + Anthropic Claude
pip install roomkit[openai]            # + OpenAI GPT
pip install roomkit[cerebras]          # + Cerebras chat, reasoning and tools
pip install roomkit[gemini]            # + Google Gemini AI and TTS

# Voice & video
pip install "roomkit-providers[fastrtc]>=0.19.0"           # WebRTC audio
pip install "roomkit-providers[console]>=0.29.0"    # CLI rendering and voice dashboard
pip install "roomkit-providers[livekit]>=0.28.0"      # LiveKit conferences
pip install "roomkit-providers[websocket]>=0.28.0"    # WebSocket events and realtime voice
pip install "roomkit-providers>=0.28.0"               # SSE event streams
pip install roomkit-providers[sip]               # SIP voice + video
pip install roomkit[elevenlabs]        # ElevenLabs TTS
pip install "roomkit-providers[local-audio]>=0.16.0"           # Local microphone and speakers
pip install "roomkit-providers[sherpa-pipeline]>=0.15.0"       # Local speech, VAD, denoising, speaker ID and wake phrases
pip install roomkit[vui]               # Vui Nano TTS (Python 3.12, CUDA)
pip install "roomkit-providers>=0.23.0"    # Rime Prism, PersonaPlex, Deepgram and ElevenLabs
pip install "roomkit-providers[anam]>=0.23.0"  # Anam WebRTC and avatar
pip install "roomkit-providers>=0.21.0"                   # Gemini Live, OpenAI Realtime, GPT-Live, Qwen Audio Live and xAI Grok

# Messaging
pip install "roomkit-providers>=0.33.0" # HTTP webhooks, SMS, RCS, Messenger, Telegram, Teams, Discord, Twilio WhatsApp, Elastic Email and SendGrid
pip install "roomkit[teams]"           # Microsoft Teams
pip install "roomkit[telegram]"        # SDK plus roomkit-providers
pip install roomkit[whatsapp-personal] # WhatsApp Personal

# Speech recognition
pip install "roomkit-providers>=0.10.0" # Gradium STT (use roomkit[gradium] for STT and TTS)
pip install "roomkit-providers>=0.9.0"  # Deepgram STT (also available via roomkit[deepgram])
pip install "roomkit-providers>=0.8.0"  # Meta Muse Voice Transcribe

# Infrastructure
pip install "roomkit-providers>=0.7.0"  # SQLite, PostgreSQL and Redis
pip install "roomkit-providers[opentelemetry,pyroscope]>=0.7.0"  # Tracing and profiling
pip install roomkit[mcp]               # Model Context Protocol tools

# Compatible SDK extras
pip install roomkit[all]
```

**Sherpa-ONNX speech recognition.** Install
`roomkit-providers[sherpa-onnx]>=0.31.0` for local CPU recognition. Import
`SherpaOnnxSTTConfig` and `SherpaOnnxSTTProvider` from
`roomkit_providers.stt.sherpa_onnx`. The model catalog remains available
through `SherpaOnnxSTTConfig.from_local_model`. Legacy Piper voices
require a separate environment. See the [migration guide](https://www.roomkit.live/docs/guides/migrating-providers/#sherpa-onnx-speech-recognition)
for a local Phonon alternative.

**Gradium speech recognition.** Use `GradiumSTTConfig` and `GradiumSTTProvider`
from `roomkit_providers.stt.gradium`. See the [migration guide](https://github.com/roomkit-live/roomkit-docs/blob/main/docs/guides/migrating-providers.md#gradium-speech-recognition)
for PCM input and turn detection settings.

**Meta speech recognition.** Import `MetaSttConfig` and `MetaSttProvider` from
`roomkit_providers.stt.meta`. Pass the key as `api_key=` and timeouts in whole
seconds. The [migration guide](https://github.com/roomkit-live/roomkit-docs/blob/main/docs/guides/migrating-providers.md#meta-speech-recognition)
covers the deprecated SDK imports and error handling.

**SQLite breaking change.** The SDK no longer includes a SQLite driver.
Install `roomkit-providers>=0.7.0` and import `SQLiteStore` and
`SQLiteSchemaError` from `roomkit_providers.store`. For schemas 1 through 11,
[upgrade a copy with RoomKit 0.126.0](https://github.com/roomkit-live/roomkit-docs/blob/main/docs/guides/migrating-providers.md#upgrade-an-existing-sqlite-database) before switching.
The native store upgrades 12 and 13 and opens 14.

The native stores need a RoomKit SDK that exports `roomkit.store.written`.
PostgreSQL room locking also requires `roomkit.track_host_room_lock`.
If your application shares an `asyncpg` pool or a `redis.asyncio` client,
keep the previous SDK imports until you can switch to URLs.

All 19 [chat constructors](https://www.roomkit.live/docs/api/providers-ai/#native-chat-clients)
and the six image providers use the Rust clients in `roomkit-providers>=0.32.0`.
Install the same package for concrete chat, image and delivery settings,
including when importing a configuration through an older SDK path.
OpenAI and Gemini frame analysis use the same package. The old provider imports
still work with the corresponding extra and now warn about their future removal.
Use the [Python provider migration guide](https://github.com/roomkit-live/roomkit-docs/blob/main/docs/guides/migrating-providers.md)
to update imports and client options. Channels, interfaces and mocks
remain available in `roomkit`. For offline discovery, call the native class
method, for example `OpenAI.available_models()`. It requires no account or
network. Use `python -m roomkit_providers.local_models list` to inspect local
downloads.

```python
from roomkit_providers.image.azure import AzureImage, AzureImageConfig
from roomkit_providers.llm.openai import OpenAI, OpenAIConfig
from roomkit_providers.vision.gemini import GeminiVision, GeminiVisionConfig
```

OpenAI and eleven compatible clients accept a trusted
`httpx2.AsyncBaseTransport` via `transport=`. It sees authenticated requests
including redirects. Pass gateway URLs explicitly. Recreate clients when
their settings change and call `await provider.close()` after their last use.

The `providers` and `all` extras now include the native package. For a smaller
installation, choose one extra such as `roomkit[anthropic]`, `roomkit[mistral]`,
`roomkit[ollama]` or `roomkit[llamacpp]`. The last also supports local
System One classification. OpenAI, Gemini, Jev and remote System One also
use native classifiers. Some extras retain vendor SDKs for caller-supplied
classifier clients, speech and realtime sessions.

### Messaging upgrades

Buzz relay and WhatsApp Personal use the same native package. Existing public
imports resolve to the native transports. Use the paired Buzz provider for
messages and reactions. For WhatsApp, [link a test account](https://www.roomkit.live/docs/api/providers-whatsapp/)
in a new private directory and pass a `WhatsAppDevice` to the source.
Keep previous Neonize databases separate. The new source never opens them.

For development:

```bash
git clone https://github.com/roomkit-live/roomkit.git
cd roomkit
uv sync --extra dev
make all                               # ruff check + ty + pytest
```

Requires **Python 3.12+**.

---

## Multi-Agent Orchestration

![Multi-agent orchestration](docs/diagrams/orchestration.svg)

RoomKit has five built-in orchestration strategies, all configured through `RoomKit(orchestration=...)`. The framework handles agent registration, routing, handoff tools, and conversation state — you just define agents and pick a strategy.

### Agents

`Agent` extends `AIChannel` with identity metadata (role, scope, voice, greeting) that gets auto-injected into the system prompt:

```python
from roomkit import Agent
from roomkit_providers.llm.anthropic import Anthropic, AnthropicConfig
from roomkit.orchestration import HandoffMemoryProvider
from roomkit.memory import SlidingWindowMemory

triage = Agent(
    "agent-triage",
    provider=Anthropic(
        AnthropicConfig(api_key="sk-...", model="claude-opus-5")
    ),
    role="Triage receptionist",
    description="Routes callers to the right specialist",
    system_prompt="You triage incoming requests.",
    voice="Zephyr",              # TTS voice ID
    language="French",
    greeting="Greet the caller warmly and ask how you can help.",
    memory=HandoffMemoryProvider(SlidingWindowMemory(max_events=20)),
)
```

### Pipeline — linear handoff chain

Agents hand off to the next in a fixed sequence. Each agent gets a `handoff_conversation` tool and can only move forward:

```python
from roomkit import Agent, Pipeline, RoomKit

kit = RoomKit(
    orchestration=Pipeline(agents=[triage, handler, resolver]),
)
```

### Swarm — any-to-any handoff

Every agent can hand off to any other. The AI decides when a topic change requires a different specialist:

```python
from roomkit import Agent, Swarm, RoomKit

kit = RoomKit(
    orchestration=Swarm(
        agents=[sales, support, billing],
        entry="agent-sales",
    ),
)
```

### Loop — iterative refinement

A producer agent generates content, one or more reviewers evaluate it (sequentially or in parallel), and the cycle repeats until all approve or max iterations are reached:

```python
from roomkit import Agent, Loop, RoomKit

kit = RoomKit(
    orchestration=Loop(
        agent=writer,
        reviewers=[quality, accuracy, style],
        strategy="parallel",
        max_iterations=3,
    ),
)
```

### Supervisor — delegating to workers

A supervisor agent talks to the user and delegates tasks to workers that run in isolated child rooms:

```python
from roomkit import Agent, Supervisor, RoomKit

kit = RoomKit(
    orchestration=Supervisor(
        supervisor=manager,
        workers=[researcher, coder],
    ),
)
```

### Discussion — agents and people in one group chat

Several agents and people hold one conversation; any agent addresses another by `@channel_id`, and one agent speaks at a time. An agent with nothing to add stays silent:

```python
from roomkit import Agent, Discussion, RoomKit

kit = RoomKit(
    orchestration=Discussion(agents=[investigator, dev, sre]),
)
```

### Voice orchestration

Pipeline, Swarm, Loop and Supervisor work seamlessly on live voice calls (a Discussion is text only). The voice/realtime channel is a transport — swapping the active agent doesn't touch the audio session:

![Voice orchestration flow](docs/diagrams/voice-orchestration.svg)

For speech-to-speech mode (Gemini Live, OpenAI Realtime), the realtime session is reconfigured on handoff — system prompt, voice, and tools change with ~200-500ms latency while the audio stream stays connected.

---

## Audio Pipeline

![Voice audio pipeline](docs/diagrams/voice-pipeline.svg)

All stages are optional. AEC and AGC are automatically skipped when the backend declares native support.

| Stage | Role | Implementations |
|-------|------|-----------------|
| VAD | Voice activity detection | SherpaOnnx, Energy-based |
| Denoiser | Noise reduction | RNNoise, SherpaOnnx |
| AEC | Acoustic echo cancellation | Speex |
| STT | Speech-to-text | Deepgram, SherpaOnnx, Qwen, Gradium |
| TTS | Text-to-speech | ElevenLabs, Gemini, SherpaOnnx, Qwen, Gradium, Grok, Vui |
| Diarization | Speaker identification | Pluggable |
| DTMF | Tone detection (parallel) | Pluggable |

**Interruption strategies** control how user speech during TTS playback is handled: `IMMEDIATE`, `CONFIRMED` (wait for sustained speech), `SEMANTIC` (backchannel detection ignores "uh-huh"), or `DISABLED`.

```python
voice = VoiceChannel(
    "voice", stt=stt, tts=tts, backend=backend,
    pipeline=AudioPipelineConfig(vad=vad, denoiser=denoiser, aec=aec),
    interruption=InterruptionConfig(
        strategy=InterruptionStrategy.CONFIRMED, min_speech_ms=300
    ),
)
```

---

## Hooks

Hooks intercept events at specific points in the pipeline. They can block, modify, or observe events:

```python
@kit.hook(HookTrigger.BEFORE_BROADCAST, name="compliance_check")
async def check(event: RoomEvent, ctx: RoomContext) -> HookResult:
    if contains_pii(event.content):
        return HookResult.block("PII detected")
    return HookResult.allow()
```

**85 hook triggers** across the full lifecycle: event pipeline (`BEFORE_BROADCAST`, `AFTER_BROADCAST`), room lifecycle, channel lifecycle, identity resolution and membership (join/leave), voice events (speech start/end, transcription, barge-in, VAD, DTMF, speaker change), TTS events, tool execution, speaking turns (`ON_SPEAK_DECISION`, `ON_THOUGHT`), video, conference (participants, tracks, active speaker, connection quality), orchestration (phase transitions, handoffs), and side effects (delivery status, errors, protocol traces).

Hooks support filtering by channel type, channel ID, and direction.

---

## Channels & Providers

| Channel | Media | Provider examples |
|---------|-------|-------------------|
| SMS | text, MMS | Twilio, Telnyx, Sinch, VoiceMeUp (install `roomkit-providers>=0.32.0`) |
| RCS | text, media | Twilio, Telnyx (install `roomkit-providers>=0.32.0`) |
| Email | text, rich, media | Elastic Email and SendGrid (install `roomkit-providers>=0.32.0`) |
| WhatsApp | text, media, templates | Twilio |
| WhatsApp Personal | text, reply buttons | Linked device |
| Messenger | text, rich, templates | Facebook Messenger |
| Teams | text, rich | Bot Framework (install `roomkit-providers>=0.33.0`) |
| iMessage | text | your own service (`IMessageProvider`) |
| Telegram | text, rich, media | Telegram Bot API |
| Discord | text, rich, media | Discord Bot API |
| Buzz | text | Native Nostr relay |
| WebSocket | text, rich, media | Built-in |
| HTTP | text, rich | Generic webhook (install `roomkit-providers>=0.32.0`) |
| CLI | text | Built-in terminal |
| Voice | audio ↔ text | STT/TTS pipeline |
| Realtime Voice | audio (S2S) | Gemini Live, OpenAI Realtime |
| Video | video | SIP/RTP, Webcam, Screen capture |
| Audio+Video | audio + video | SIP A/V (VP9/H.264) |
| Conference | multi-party audio + video (SFU) | LiveKit |
| AI / Agent | text, rich | Claude, GPT, Gemini, Mistral, vLLM |
| ACP | text, rich | External coding agents (Claude Code) |

Every AI and transport provider has a **mock counterpart** for testing without credentials.

---

## Video Pipeline

![Video processing pipeline](docs/diagrams/video-pipeline.svg)

Like the audio pipeline, the video subsystem processes frames through pluggable stages:

```
Inbound:   Backend → [Decoder] → [Resizer] → [Transforms...] → [Filters...] → Vision / Taps
```

All stages are optional — configure only what you need.

Import webcam and screen sources, codecs and recorders from `roomkit_providers.video`. Install
`roomkit-providers[video]>=0.24.0` for PyAV or
`roomkit-providers[local-video]>=0.24.0` for the OpenCV recorder.

| Stage | Role | Implementations |
|-------|------|-----------------|
| Decoder | Encoded → raw pixels | PyAV (H.264, VP9, VP8) |
| Resizer | Scale to target dimensions | PyAV |
| Transforms | Modify pixel data | Grayscale, blur, effects (OpenCV) |
| Filters | Inspect or replace frames | YOLO object detection, Censor, Watermark |
| Vision | Periodic frame analysis → AI context | OpenAI, Gemini |

For talking avatars, get `MuseTalkAvatarProvider` and `WebSocketAvatarProvider`
from `roomkit_providers.video` (0.27.0 or later). The interface and mock
remain in `roomkit.video.avatar`. See the [avatar guide](https://www.roomkit.live/docs/guides/avatar/).

Install `roomkit-providers[local-video,yolo]>=0.26.0` for this example.
Use `roomkit.video.pipeline.overlay` for overlay state and subtitle hooks.
Import the renderers and `subtitle_overlay` from `roomkit_providers.video`.

```python
from roomkit import VideoChannel
from roomkit.video.pipeline import VideoPipelineConfig
from roomkit_providers.video import WatermarkFilter, YOLODetectorFilter

video = VideoChannel(
    "video",
    backend=backend,
    pipeline=VideoPipelineConfig(
        filters=[
            YOLODetectorFilter(model="yolo26n.pt", confidence=0.5),
            WatermarkFilter(text="CONFIDENTIAL", position="bottom-right"),
        ],
        vision=gemini_vision,
    ),
)
```

### Video backends

| Backend | Role | Dependency |
|---------|------|------------|
| `SIPVideoBackend` | SIP A/V calls (VP9/H.264/VP8) | `roomkit-providers[sip]` |
| `RTPVideoBackend` | Raw RTP video transport | `roomkit-providers[rtp]` |
| `LocalVideoBackend` | Webcam capture (OpenCV) | `roomkit-providers[local-video]>=0.25.0` |
| `ScreenCaptureBackend` | Screen capture (mss) | `roomkit-providers[screen-capture]>=0.25.0` |

For on-demand descriptions, install `roomkit-tools>=0.9.0` and the capture
backend for your device. The SDK extras `roomkit[local-video]` and
`roomkit[screen-capture]` include both. The chat receives a text description.

```python
from roomkit_tools.roomkit.vision import DescribeScreenTool, DescribeWebcamTool, ListWebcamsTool
```

### Talking avatars

Avatar providers generate lip-synced video from TTS audio — the visual counterpart of text-to-speech:

![Avatar pipeline](docs/diagrams/avatar-pipeline.svg)

Implementations: MuseTalk (local inference), WebSocket (remote), Anam (cloud).

### Recording

Room-level A/V recording to MP4 with VP9 → H.264 transcoding, per-track sync, and NVENC hardware acceleration:

```python
from roomkit import AudioVideoChannel
from roomkit.video.pipeline import VideoPipelineConfig
from roomkit.video.recorder import PyAVVideoRecorder, VideoRecordingConfig

video = VideoChannel(
    "video",
    backend=backend,
    pipeline=VideoPipelineConfig(
        recorder=PyAVVideoRecorder(),
        recording_config=VideoRecordingConfig(
            storage="./recordings", codec="auto", fps=15.0,
        ),
    ),
)
```

---

## Production Features

### Storage

```python
from roomkit import RoomKit
from roomkit_providers.store import PostgresStore, SQLiteStore

kit = RoomKit()                          # InMemoryStore (development)
kit = RoomKit(store=SQLiteStore("roomkit.db"))  # Embedded, single process
kit = RoomKit(store=PostgresStore())      # PostgreSQL from PG* settings
```

The store persists rooms, events, bindings, participants, identities, tasks, and observations.

### Resilience

Built-in retry with exponential backoff, circuit breaker isolation, token bucket rate limiting, content transcoding, chain depth tracking (prevents infinite loops), and idempotency keys.

```python
await kit.attach_channel("room-1", "sms-out",
    retry_policy=RetryPolicy(max_retries=3, base_delay_seconds=1.0),
    rate_limit=RateLimit(max_per_second=5.0),
)
```

### Room lifecycle

Rooms transition automatically based on activity timers:

![Room lifecycle](docs/diagrams/room-lifecycle.svg)

### Telemetry

```python
kit = RoomKit(telemetry=TelemetryConfig(provider=ConsoleTelemetryProvider()))     # dev
kit = RoomKit(telemetry=TelemetryConfig(provider=OpenTelemetryProvider()))         # production
```

### Identity resolution

Resolve unknown senders to known identities with a pluggable pipeline:

```python
class MyResolver(IdentityResolver):
    async def resolve(self, message, context):
        user = await lookup(message.sender_id)
        if user:
            return IdentityResult(
                status=IdentificationStatus.IDENTIFIED,
                identity=Identity(id=user.id, display_name=user.name),
            )
        return IdentityResult(status=IdentificationStatus.UNKNOWN)

kit = RoomKit(identity_resolver=MyResolver())
```

### MCP Tools

```python
from roomkit.tools import MCPToolProvider, compose_tool_handlers

async with MCPToolProvider.from_url("http://localhost:3000/mcp") as mcp:
    handler = compose_tool_handlers(mcp.as_tool_handler(), my_custom_handler)
```

### Skills

Extensible AI capabilities via a skill registry:

```python
registry = SkillRegistry()
registry.discover("./skills")  # each subdirectory holding a SKILL.md is a skill

ai = AIChannel("ai", provider=provider, skills=registry)
```

### Realtime events

Handle typing indicators, presence, read receipts, and tool call notifications:

```python
sub_id = await kit.subscribe_room("room-1", handle_realtime)
await kit.publish_typing("room-1", "user-1")
await kit.publish_presence("room-1", "user-1", "online")
```

---

## Project Structure

```
src/roomkit/
  core/            Framework, hooks, routing, retry, circuit breaker
  channels/        Channel implementations (Voice, AI, Agent, WebSocket, ...)
  orchestration/   Multi-agent routing, handoff, pipeline, conversation state
  providers/       Provider implementations (AI, SMS, Email, Teams, ...)
  voice/           Voice subsystem
    backends/        Transport contracts, mocks and compatibility imports
    stt/             Speech-to-text providers
    tts/             Text-to-speech providers
    pipeline/        Audio processing stages (VAD, AEC, AGC, Denoiser, ...)
    realtime/        Speech-to-speech (Gemini Live, OpenAI Realtime)
  video/           Video subsystem (RTP, SIP, Local, Screen, Vision AI)
  recorder/        Room-level A/V recording (PyAV)
  models/          Pydantic data models and enums
  memory/          AI context construction (SlidingWindow, Handoff-aware)
  orchestration/   Pipeline, Loop, Supervisor, Swarm
  store/           Conversation store interface, validation and in-memory store
  identity/        User identification resolution
  telemetry/       Tracing (Console, OpenTelemetry)
```

## Public API

A name is public when the `__all__` of `roomkit` or of one of its packages
(an `__init__.py`) lists it, and you import it from that package:

```python
from roomkit import RoomKit, TextContent
from roomkit.voice.stt import STTProvider
from roomkit.voice.backends import MockVoiceBackend
```

A module path, such as `roomkit.models.event` or `roomkit.voice.stt.base`,
is internal even when it holds a public name: it may move or be renamed in any
release. A name that starts with an underscore is internal everywhere.

A change that breaks a public name, a public signature or a documented
behaviour is announced by a **BREAKING** entry in [CHANGELOG.md](CHANGELOG.md),
in the release that ships it. The
[Public API page](https://www.roomkit.live/docs/public-api/) says what counts
as a break.

## AI Assistant Support

RoomKit includes files to help AI coding assistants understand the library:

- **[llms.txt](https://www.roomkit.live/llms.txt)** — structured documentation for LLM context windows
- **[AGENTS.md](AGENTS.md)** — coding guidelines and patterns for AI assistants
- **[MCP Integration](https://www.roomkit.live/docs/mcp/)** — Model Context Protocol support

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

```bash
uv sync --extra dev
make all                # ruff check + ty + pytest
```

All new code needs tests. Aim for >90% coverage.

For repeatable chat E2E measurements with a real model, see the
[chat benchmark](benchmarks/chat/README.md). It covers tools, skills, hooks,
permissions, concurrent rooms and memory/SQLite, with JSON/CSV reports.

## License

[MIT](LICENSE)
