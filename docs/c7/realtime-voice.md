# Realtime Voice (Speech-to-Speech)

RealtimeVoiceChannel connects to speech-to-speech AI models that handle audio directly — no separate STT/TTS needed. The AI model receives audio and responds with audio.

## Basic Setup

```python
from roomkit import ChannelCategory, RealtimeVoiceChannel, RoomKit
from roomkit.voice.backends import MockVoiceBackend

kit = RoomKit()

# Gemini Live example
from roomkit_providers.realtime.gemini import GeminiLiveConfig, GeminiLiveProvider

realtime = RealtimeVoiceChannel(
    "realtime-voice",
    provider=GeminiLiveProvider(
        GeminiLiveConfig(api_key="...", model="gemini-3.8-live")
    ),
    transport=MockVoiceBackend(),
    system_prompt="You are a helpful voice assistant. Keep responses brief.",
)
kit.register_channel(realtime)

await kit.create_room(room_id="voice-room")
await kit.attach_channel("voice-room", "realtime-voice", category=ChannelCategory.INTELLIGENCE)
```

## Providers

`full_duplex` describes a model that listens while it speaks. Direct tool calls
and reasoning delegation are optional. A provider advertises
`supports_integrator_delegation` when its configured mode can hand each new
request to the application's backend with the caller's words. A continuation
can use a question already handed to that backend in the same session.
For an audio-only response, register `on_response_start` and `on_response_end`
on the provider to observe its boundaries.

| Provider | Class | Extra | Description |
|----------|-------|-------|-------------|
| Google Gemini Live | `GeminiLiveProvider` | `roomkit-providers>=0.21.0` | Gemini Live speech-to-speech |
| OpenAI Realtime | `OpenAIRealtimeProvider` | `roomkit-providers>=0.21.0` | GPT Realtime audio (reasoning-capable) |
| OpenAI GPT-Live | `OpenAILiveProvider` | `roomkit-providers>=0.21.0` | Full-duplex speech-to-speech; reasoning and tools delegated to a backend model, hosted or integrator-side |
| xAI Grok | `XAIRealtimeProvider` | `roomkit-providers>=0.21.0` | Grok speech-to-speech |
| ElevenLabs Agents | `ElevenLabsRealtimeProvider` | `roomkit-providers>=0.22.0` | Dashboard agent with 16 kHz mono PCM in both directions |
| Deepgram Voice Agent | `DeepgramAgentProvider` | `roomkit-providers>=0.22.0` | Nova listen + LLM think + Aura speak, each chosen separately |
| Mock | `MockRealtimeProvider` | built-in | Testing |
| Qwen Audio Live | `QwenLiveProvider` | `roomkit-providers>=0.21.0` | Full-duplex PCM16 voice, frontend function calls and Qwen-hosted reasoning |
| PersonaPlex | `PersonaPlexRealtimeProvider` | `roomkit-providers>=0.23.0` | Self-hosted speech with native Opus |
| Anam | `AnamRealtimeProvider` | `roomkit-providers[anam]>=0.23.0` | WebRTC audio and avatar video |
| Rime Prism | `RimeRealtimeProvider` | `roomkit-providers>=0.23.0` | English speech-to-speech, native turn detection and function tools |

```python
# OpenAI Realtime
from roomkit_providers.realtime.openai import OpenAIRealtimeConfig, OpenAIRealtimeProvider

# Use 24000 Hz PCM for both input and output on the channel.
provider = OpenAIRealtimeProvider(OpenAIRealtimeConfig(api_key="sk-..."))

# OpenAI GPT-Live (full-duplex; the model listens and speaks at once)
from roomkit_providers.realtime.openai_live import HostedReasoning, OpenAILiveConfig, OpenAILiveProvider

provider = OpenAILiveProvider(
    OpenAILiveConfig(
        api_key="sk-...",
        model="gpt-live-1.2",
        delegation=HostedReasoning(model="gpt-5.6-terra"),
    )
)
# channel.start_session(..., metadata={"provider_config": {"speech_eagerness": "low"}})
# gives callers longer to finish. Changing low/medium/high restarts the session.
# HostedReasoning(model="gpt-6.3-astra", extra={"include_input_audio": True})
# also sends up to 15 seconds of caller audio per delegation. Off by default.
# IntegratorReasoning() (the default) serves delegations through
# RealtimeVoiceChannel(reasoning_backend=AIProviderReasoningBackend(...))
# The live model sees no tools: delegation_policy=LiveDelegationPolicy() (same module)
# lists the channel's tools after the system prompt and says when to delegate.
# backend_tools=["Music: find and play anything"] replaces the list.

# xAI Grok
from roomkit_providers.realtime.xai import XAIRealtimeConfig, XAIRealtimeProvider

provider = XAIRealtimeProvider(XAIRealtimeConfig(api_key="..."))
```

### GPT-Live 1.2 camera input

For direct WebRTC signaling, authenticate the caller and authorize video
on the server. Use `WebRTCOffer` from `roomkit.voice.realtime` and
`answer = await provider.negotiate_webrtc(WebRTCOffer(sdp, video=True))`.
The browser offers audio, send-only H.264 and an event channel. After
`session.started`, attach the camera on user action. The peer owns events
and hangup. No RoomKit room hooks or recording run on the direct path.
See [the WebRTC camera demo](https://github.com/roomkit-live/roomkit-examples/blob/main/python/realtime/openai_live_webrtc.py) for a loopback example.

### Qwen Audio Live

Use `QwenLiveProvider(QwenLiveConfig(api_key=key, backend_model="qwen4-max", frontend_tools=True))`
from `roomkit_providers.realtime.qwen` with a `RealtimeVoiceChannel`. The service is
`qwen-audio-4-live` from `roomkit-providers` 0.34 on. Set `model="qwen-audio-3.1-live"` for the
earlier one, or `backend_model=None` to leave every answer to the voice model.
Send mono PCM16 at 16 kHz and play 24 kHz output. Start with
`roomkit-examples/python/realtime/realtime_voice_local_qwen.py` and a regional `DASHSCOPE_API_KEY`.
Reasoning runs on the Qwen-hosted backend. Non-silent user text opens a typed turn.
Instructions, assistant lines and silent injections return `not_sent`.

### Rime Prism

```python
from roomkit_providers.realtime.rime import RimeRealtimeConfig, RimeRealtimeProvider

provider = RimeRealtimeProvider(RimeRealtimeConfig(api_key="...", voice_id="astra"))
realtime = RealtimeVoiceChannel(
    "voice", provider=provider, transport=transport,
    input_sample_rate=16000, output_sample_rate=24000,
    system_prompt="Keep spoken replies brief.",
)
```

Leave the channel's pipeline VAD unset: it then uses Prism's turn detection.
Prism takes continuous mono PCM16 at 16 kHz and returns 24 kHz audio. The
adapter fills gaps with silence; leave the mic active during playback for
barge-in, using headphones or AEC. Voices: astra, aurora, brando, wawona.
Tool continuation waits for the parent's completion and every result's
acknowledgement. Late user transcripts are supported. Text injection reports
`sent` only after acknowledgement, or `unknown` if acceptance is uncertain.

`reconfigure()` updates voice, instructions, tools and `interrupt_response`
without reconnecting. `provider_config` also accepts `eagerness`,
`end_of_turn_timeout_ms` and `truncation`; eagerness and end-of-turn timeout
are fixed at setup. Temperature, client endpointing, preserved context and
automatic reconnect are unavailable. `full_duplex` is false because Prism
exposes turn boundaries and native tools. The microphone/speaker example
`roomkit-examples/python/realtime/realtime_voice_local_rime.py` enables WebRTC AEC by default; install
`roomkit-providers[local-audio,webrtc-aec]>=0.23.0`. The backend resamples its playback
reference from 24 to 16 kHz. Add the `console` extra and set `CONSOLE=1` to
enable the voice dashboard; it closes with the session. Without AEC the
example mutes capture during playback;
`MUTE_MIC=0` overrides this for headphones (`AEC=0` disables cancellation).

## Audio Transports

Transports handle the client-side audio (browser or device):

| Transport | Class | Extra | Use Case |
|-----------|-------|-------|----------|
| WebSocket | `WebSocketRealtimeTransport` | `roomkit-providers[websocket]>=0.28.0` | Browser via WebSocket |
| FastRTC (WebRTC) | `FastRTCRealtimeTransport` | `roomkit-providers[fastrtc]` | Browser via WebRTC |
| Local mic/speaker | `LocalAudioBackend` | `roomkit-providers[local-audio]>=0.16.0` | Local development |
| Mock | `MockRealtimeTransport` | built-in | Testing |

The WebSocket transport does not listen itself: the application serves the
sockets (here with `websockets`) and starts a session on each connection.

```python
from websockets.asyncio.server import serve

from roomkit_providers.voice import WebSocketRealtimeTransport

realtime = RealtimeVoiceChannel(
    "realtime-voice",
    provider=provider,
    transport=WebSocketRealtimeTransport(),  # audio_format="base64_json" for JSON frames
    system_prompt="You are a helpful assistant.",
)
kit.register_channel(realtime)

async def handle_client(ws):
    room = await kit.create_room()
    await kit.attach_channel(room.id, "realtime-voice")
    await realtime.start_session(room.id, "caller", ws)
    await ws.wait_closed()  # the transport reads the socket until the client leaves

server = await serve(handle_client, "0.0.0.0", 8765)
```

`roomkit-examples/python/realtime/realtime_voice_gemini.py` serves one, with its page and an origin
check.

A host that will not serve a WebRTC peer (no session waits for it, its call
expired) refuses it with `await transport.reject_connection(webrtc_id,
message=...)` on a `FastRTCRealtimeTransport`: the message sent as is on the
peer's data channel, the peer connection (or a websocket client's socket)
closed, the stream cleaned and the
handler unregistered, each step even when an earlier one fails. A peer the
transport's own `auth` refuses is closed the same way.

## Joining a Session

```python
session = await kit.join(
    room_id="voice-room",
    channel_id="realtime-voice",
    participant_id="caller-1",
)

# Leave when done
await kit.leave(session)
```

`join()` and `RealtimeVoiceChannel.start_session()` take `organization_id=`:
the room is read with that scope before the session exists (RFC §17.2), so
another organization's room raises `RoomNotFoundError` and no session joins
it or reaches its recordings. Left unset, `join()` reads the room unscoped and
`start_session()` does not read it.

### Ending a Session

```python
from roomkit.voice import SessionEnding

channel = RealtimeVoiceChannel(
    "voice",
    provider=provider,
    transport=transport,
    session_ending=SessionEnding(silence_seconds=20, max_duration_seconds=900),
)
```

The channel then ends a session by itself: after a silence, or at its longest
duration. Silence is not counted while the assistant answers, nor while a tool,
a delegation or a delegated task runs. `unanswered_seconds` ends it once the
assistant answers nothing for that long though speech is heard (a song, a
television). A hang-up tool calls `await channel.hang_up(session)`, which
returns at once and ends the session after the goodbye. `voice_session_ended`
carries the `reason`: `silence`, `unanswered`, `max_duration` or `hang_up`.

## Tool Calling

Realtime voice channels support tool calling during conversations:

```python
from roomkit.channels import RealtimeVoiceChannel
from roomkit import ToolHandler

async def handle_tool(name: str, arguments: dict) -> str:
    if name == "get_weather":
        return '{"temperature": 22, "condition": "sunny"}'
    return '{"error": "unknown tool"}'

realtime = RealtimeVoiceChannel(
    "realtime-voice",
    provider=provider,
    system_prompt="You help with weather. Use the get_weather tool.",
    tools=[
        {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    ],
    tool_handler=handle_tool,
)
```

### Scheduling live tool calls

`RealtimeVoiceChannel` accepts the same `tool_concurrency` and
`tool_invalidation` maps as `AIChannel`. Both default to empty. A session
receives complete tool calls individually. A sequential call waits for
earlier calls in that session to finish execution and holds later ones.
A shared exclusive group protects one resource across sessions and AI
turns. Waiting precedes the authorization gate and the handler timeout.

A served writer can invalidate a read running in that session. The
provider receives `[stale_tool_result]` with a request to read again.
The hook keeps the actual answer, including any image. A failed writer
changes nothing. A later read starts fresh. Once delivery begins, the
channel cannot recall that result from the provider.

An agent handling a delegation inherits the session's scheduling defaults
and adds its own invalidation rules to the session's. The session acquires
a shared group once at its gate. Set `early_tools` on the agent for reads
during structured generation. A tool declaring `changes_state=True`
keeps that flag through delegation.

Run `uv run --locked python -m desktop.realtime_desktop_observations` for a
simulated voice session with a delayed capture, a click and a fresh read.

### Images in a tool's result

A handler may return text and images, as for an `AIChannel`. A provider whose model reads images declares `supports_tool_result_images`, and its model reads the image itself: `OpenAILiveProvider` with `HostedReasoning`, `OpenAIRealtimeProvider` on `gpt-realtime-2.1` or `gpt-realtime-2.1-mini`, and `GeminiLiveProvider` on the 3.8 models. Any other provider gets the text, each image replaced by an `[image]` mark. `tool_result_max_length` bounds the text only, and `ON_TOOL_CALL` hooks see the actual answer before invalidation.

```python
from roomkit.providers.ai import AIImagePart, AITextPart

async def handle_tool(name: str, arguments: dict) -> list[AITextPart | AIImagePart]:
    png = base64.b64encode(take_screenshot()).decode("ascii")
    return [
        AITextPart(text="The screen, captured now."),
        AIImagePart(url=f"data:image/png;base64,{png}", mime_type="image/png"),
    ]
```

OpenAI Realtime reads PNG and JPEG images only, and both OpenAI Realtime and Gemini Live take images given as `data:` URIs. Any other image reaches the model as its mark, and a warning is logged.

## Text Injection

Inject text into an active realtime session (appears as if the AI said it):

```python
session = await kit.join("room", "realtime-voice", participant_id="user")
await realtime.inject_text(session, "Let me check that for you...")
```

A message another channel broadcasts enters each session of the room as its author's quoted words (`@ws: “...”`), and the model answers it. An edit, a delete, a notice (a `SYSTEM` event) or a reaction enters silently: the session learns the correction, the deletion or the notice, and the model answers the next message. To have the model speak about a notice, deliver it an instruction (`kit.deliver(..., instruction=True)`).

## VAD Configuration

The provider's own turn detection is tuned per session through
`provider_config` in the session metadata (keys as the provider reads them, here
OpenAI's `server_vad`):

```python
session = await kit.join(
    "room",
    "realtime-voice",
    participant_id="user",
    metadata={
        "provider_config": {
            "turn_detection_type": "server_vad",
            "threshold": 0.5,
            "silence_duration_ms": 500,
        }
    },
)
```

A local VAD instead goes in `pipeline=AudioPipelineConfig(vad=..., vad_config=...)`.

## Session Resumption

Some providers support session resumption after disconnection:

```python
# OpenAI Realtime supports session resumption
provider = OpenAIRealtime(
    api_key="sk-...",
    model="gpt-realtime-2.1",
)
# Sessions automatically resume when possible
```

## Hooks

```python
from roomkit import HookTrigger, HookExecution

@kit.hook(HookTrigger.ON_TOOL_CALL, execution=HookExecution.ASYNC)
async def on_tool(event, ctx):
    print(f"Realtime tool call: {event}")

@kit.hook(HookTrigger.ON_REALTIME_TEXT_INJECTED, execution=HookExecution.ASYNC)
async def on_inject(event, ctx):
    print(f"Text injected: {event}")
```
