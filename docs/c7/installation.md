# Installation

## Basic Install

```bash
pip install roomkit
# or with uv
uv add roomkit
```

The core library has three dependencies: `pydantic>=2.9`; `pyyaml>=6`, which reads skill frontmatter; and `httpx2>=2.17,<3`, the HTTP client, whose 2.14 and later read a `NO_PROXY` range (`10.0.0.0/8`, `fd00::/8`).

## Optional Extras

RoomKit uses optional extras for provider-specific dependencies. Install only what you need:

### AI Providers

```bash
python -m pip install roomkit "roomkit-providers>=0.32.0"
```

Import chat clients from `roomkit_providers.llm` and image clients from
`roomkit_providers.image`. Named SDK extras such as `roomkit[anthropic]`
remain available during migration.

### Voice — Speech-to-Text

```bash
pip install "roomkit-providers>=0.9.0"     # Deepgram STT (cloud)
pip install "roomkit-providers[sherpa-onnx]>=0.11.0"  # Local Sherpa-ONNX STT
pip install "roomkit-providers[sherpa-pipeline]>=0.15.0"  # Include the other local Sherpa-ONNX stages
pip install "roomkit-providers>=0.10.0"    # Gradium STT (cloud)
pip install roomkit[qwen-asr]     # Qwen3-ASR via Sherpa-ONNX
pip install roomkit[mistral-voice] # Voxtral 3 STT (Mistral, file + realtime)
pip install "roomkit-providers>=0.34.0"    # Qwen Audio 4 STT and TTS (cloud)
```

### Voice — Text-to-Speech

```bash
pip install roomkit[elevenlabs]   # ElevenLabs TTS (cloud)
pip install "roomkit-providers[sherpa-onnx]>=0.14.0"  # SherpaOnnx TTS (local, offline)
pip install roomkit[gradium]      # Gradium TTS
pip install roomkit[qwen-tts]     # Qwen3 TTS
pip install roomkit[neutts]       # NeuTTS Mini 1, prepare weights separately
pip install roomkit[fish-audio]   # Fish Audio TTS (Drama 3, S2)
pip install "roomkit-providers>=0.12.0"  # Local Phonon TTS. Cache weights before warmup.
pip install roomkit[mistral-voice] # Voxtral 3 TTS (Mistral)
```

### Voice — Backends

```bash
pip install "roomkit-providers[local-audio]>=0.16.0"  # Local mic/speaker (sounddevice + numpy)
pip install "roomkit-providers[fastrtc]>=0.19.0"      # FastRTC WebRTC backend
pip install roomkit-providers[rtp]          # RTP backend
pip install roomkit-providers[sip]          # SIP backend
pip install roomkit-providers[webtransport] # WebTransport backend
```

### Voice — Pipeline

```bash
pip install "roomkit-providers[webrtc-aec]>=0.14.0"   # WebRTC echo cancellation
pip install "roomkit-providers[aicoustics]>=0.17.0"   # ai|coustics denoiser
pip install "roomkit-providers[rnnoise]>=0.14.0"      # librnnoise for RNNoise, when the system has none
pip install "roomkit-providers[smart-turn]>=0.14.0"   # ML-based turn detection
```

### Realtime Voice (Speech-to-Speech)

```bash
pip install "roomkit-providers>=0.23.0"    # Rime Prism, PersonaPlex, Deepgram and ElevenLabs
pip install "roomkit-providers[anam]>=0.23.0"  # Anam WebRTC and avatar
pip install "roomkit-providers>=0.21.0"    # OpenAI Realtime, GPT-Live, Gemini Live, Qwen Audio Live and xAI Grok
```

### Messaging Providers

```bash
pip install "roomkit-providers>=0.32.0" # HTTP webhooks, SMS, RCS, Messenger, Telegram, Teams, Discord, Twilio WhatsApp, Elastic Email and SendGrid
pip install "roomkit[telegram]"        # Alias for the SDK plus roomkit-providers
pip install "roomkit[teams]"           # Microsoft Teams (Bot Framework)
pip install roomkit[whatsapp-personal] # WhatsApp Personal (linked device)
pip install "roomkit-providers[websocket]>=0.28.0"  # WebSocket events and realtime voice
pip install "roomkit-providers>=0.28.0"             # SSESource
pip install "roomkit-providers[console]>=0.29.0"    # CLI rendering and voice dashboard
pip install "roomkit-providers[livekit]>=0.28.0"    # LiveKit conference backend
```

### Storage & Infrastructure

```bash
pip install "roomkit-providers>=0.7.0"  # SQLite, PostgreSQL and Redis
pip install roomkit[mcp]               # Model Context Protocol tools
pip install "roomkit-providers[opentelemetry,pyroscope]>=0.7.0"  # Tracing and profiling
```

### Meta Extras

The chat, image and remote vision extras, including `providers` and `all`, install `roomkit-providers>=0.32.0`. You can also install this package directly for the native clients. The base SDK supplies chat contracts and mocks. Use the provider package for
concrete configurations and offline catalogs. Catalog queries require no key
or network access.

```bash
pip install roomkit[providers]  # Built-in AI and transport extras
pip install roomkit[sources]    # All event-driven sources
pip install roomkit[all]        # Compatible SDK extras
pip install roomkit[dev]        # Development (test + lint + type check)
```

### Incompatible Extras

`qwen-tts` pins an older version of `transformers` than `smart-turn`
allows. Use separate environments for `qwen-tts` and `all`, which includes
`smart-turn`. NeuTTS Mini no longer pins Transformers.

```bash
pip install roomkit[all]              # includes smart-turn
pip install roomkit[qwen-tts]         # in its own environment
```

`pyproject.toml` declares these conflicts, so an unsatisfiable combination fails
at resolution naming the two extras rather than backtracking onto an older
`transformers`.

## Environment Variables

Provider-specific API keys are passed via configuration objects, not environment variables. Example:

```python
from roomkit_providers.llm.anthropic import AnthropicConfig

config = AnthropicConfig(api_key="sk-ant-...", model="claude-opus-5")
```

Voice providers are imported from their package; a provider's module, and the
extra it needs, load on first use of its name:

```python
from roomkit_providers.stt.deepgram import DeepgramSTTConfig, DeepgramSTTProvider

stt = DeepgramSTTProvider(DeepgramSTTConfig(api_key="..."))
```

## Development Setup

```bash
git clone https://github.com/roomkit-live/roomkit
cd roomkit
uv sync --extra dev    # Install all dev dependencies
make all               # Run lint + typecheck + security + tests
```
