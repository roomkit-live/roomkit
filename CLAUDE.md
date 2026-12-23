# CLAUDE.md - RoomKit Framework Guide

RoomKit is a pure async Python library for multi-channel conversations with rooms, hooks, and pluggable backends. It provides a unified abstraction for orchestrating messages across SMS, RCS, Email, WhatsApp, Messenger, Teams, Telegram, Voice, WebSocket, HTTP, and AI channels.

## Storage upgrades

SQLite now requires `roomkit-providers>=0.7.0`. Import `SQLiteStore` and
`SQLiteSchemaError` from `roomkit_providers.store`. The old imports also
load the native driver. Before opening an existing database, stop writers,
back it up and check `PRAGMA user_version`. For schemas 1 through 11, use
`roomkit==0.126.0` in isolation to upgrade a copy. Never edit the version
by hand. See the [SQLite migration instructions](AGENTS.md#sqlite-migration)
and the [tested upgrade procedure](https://github.com/roomkit-live/roomkit-docs/blob/main/docs/guides/migrating-providers.md#upgrade-an-existing-sqlite-database).

Use the native PostgreSQL and Redis providers with a URL. Keep the SDK
imports while sharing an existing `asyncpg` pool or `redis.asyncio` client.

## Related Repositories

The SDK uses these repositories in a side-by-side checkout.

| Repo | Path | Purpose |
|------|------|---------|
| **roomkit** | `.` (this repo) | Python library source and tests |
| **roomkit-examples** | `../roomkit-examples/` | Runnable Python and Rust examples grouped by topic, with shared helpers for each language |
| **roomkit-docs** | `../roomkit-docs/` | MkDocs documentation site (`docs/` with 42 pages, guides, API reference) |
| **roomkit-specs** | `../roomkit-specs/` | Normative RFC specification (`roomkit-rfc.md`) |

### RFC Conformance (IMPORTANT)

The RFC at `../roomkit-specs/roomkit-rfc.md` is the **normative specification** for RoomKit. All implementation decisions must conform to it. When in doubt about behavior, consult the RFC — it defines:

- **Exact inbound/broadcast pipeline ordering** (Section 10) — MUST NOT be reordered
- **Permission enforcement rules** (Section 7) — access, mute, visibility semantics
- **Event indexing invariants** — sequential, atomic, monotonically increasing per room
- **Chain depth limits** — default max=5, prevents AI-to-AI infinite loops
- **Voice pipeline stage ordering and constraints** (Section 12) — AEC/DTMF/recording rules
- **80 hook triggers** with sync/async execution semantics (Section 9)
- **4 conformance levels**: Level 0 (Core, REQUIRED), Level 1 (Transport, RECOMMENDED), Level 2 (Rich, OPTIONAL), Level 3 (Voice, OPTIONAL)

Before implementing new features or changing core behavior, read the relevant RFC section. If a proposed change conflicts with the RFC, the RFC must be updated first (in `roomkit-specs`), then the code follows.

### Documentation Site

The docs at `../roomkit-docs/` are built with MkDocs Material. Key sections:
- `docs/features.md` — comprehensive feature reference
- `docs/architecture.md` — high-level architecture overview
- `docs/guides/` — practical guides (resampler, sherpa-onnx, smart-turn, WAV recorder, RTP, SIP)
- `docs/api/` — 27 API reference pages (auto-generated from docstrings)

When adding new features, update the corresponding docs page in `roomkit-docs`. When adding new API surface, ensure `mkdocstrings` can generate its reference.

`llms.txt` and `llms-full.txt` are written in this repo: edit `llms.txt` and the topic pages in `docs/c7/`, never `llms-full.txt` itself. `make llms-sync` rebuilds `llms-full.txt` and copies both into `roomkit-docs/docs/`, where they are committed as copies and never edited. `make docs` refuses copies that differ; `tests/test_llms_files.py` fails when `llms-full.txt` is not the build of `docs/c7/`, or when the `> Minimum version:` line is behind CHANGELOG's latest release.

## Build & Test Commands

```bash
uv sync --extra dev              # Install dependencies
make all                         # Lint + typecheck + security + test (run before committing)
make test                        # Whole suite, one worker per core (pytest-xdist)
make test-changed                # Only the tests whose code changed (pytest-testmon)
make api-snapshot                # Rewrite the public API snapshot (any commit that changes the public surface; a break also carries its BREAKING entry)
uv run pytest tests/test_X.py -v # Run specific test file
uv run ruff check src/ tests/    # Lint
uv run ruff check --fix          # Lint with auto-fix
uv run ruff format src/ tests/   # Format
uv run ty check src/roomkit/     # Type check (ty)
uv run bandit -r src/ -c pyproject.toml  # Security scan
make coverage                    # Coverage (80% minimum)
uv run python scripts/test_redundancy.py run DIR  # Coverage per test: then `candidates DIR` (pruning candidates per area), `diff BEFORE AFTER` (lines a pruning dropped)
make check-models                # Verify providers/*/models.py against upstream (run by make release)
make llms-sync                   # Rebuild llms-full.txt from docs/c7, copy both llms files into roomkit-docs
make release VERSION=x.y.z      # Release workflow
```

## Core Architecture

### Multi-Channel Room Model

The framework centers on **Rooms** — containers that hold participants and channel bindings. Messages flow through channels into rooms and are broadcast to all attached channels.

```
Inbound Message
  → InboundRoomRouter.route()       # Find target room
  → Channel.handle_inbound()        # Parse → RoomEvent
  → IdentityResolver.resolve()      # Identify sender
  → BEFORE_BROADCAST hooks          # Can block/modify
  → Store event
  → EventRouter.broadcast()         # Deliver to all channels
    → Content transcoding           # Adapt per channel capabilities
    → Rate limiting + retry
  → AFTER_BROADCAST hooks           # Async side effects
```

### Key Components

- **RoomKit** (`core/framework.py`) — central orchestrator, registers channels, manages rooms
- **Channel** (`channels/base.py`) — ABC for all channel types; `TransportChannel` wraps a provider
- **VoiceChannel** (`channels/voice.py`) — real-time audio with STT/TTS/pipeline
- **RealtimeVoiceChannel** (`channels/realtime_voice.py`) — speech-to-speech AI (Gemini Live, OpenAI Realtime)
- **AIChannel** (`channels/ai.py`) — intelligence layer for AI responses
- **HookEngine** (`core/hooks.py`) — event filtering/modification via hook triggers
- **AudioPipeline** (`voice/pipeline/engine.py`) — inbound + outbound audio processing

### Voice Pipeline

Audio processing between voice backend and STT, with pluggable stages:

```
Inbound:   Backend → [Resampler] → [Recorder] → [AEC] → [AGC] → [Denoiser] → VAD → [Diarization] + [DTMF]
Outbound:  TTS → [PostProcessors] → [Recorder] → AEC.feed_reference → [Resampler] → Backend
```

- **VoiceBackend** is a pure transport — no VAD/speech detection
- AEC/AGC stages auto-skip when backend has `NATIVE_AEC`/`NATIVE_AGC` capabilities
- **InterruptionHandler** (`voice/interruption.py`): 4 strategies — IMMEDIATE, CONFIRMED, SEMANTIC, DISABLED
- **AudioFrame** for inbound audio, **AudioChunk** for outbound TTS
- 12 pipeline provider ABCs, each in own subdirectory under `voice/pipeline/`

### Providers

All in `providers/` with the pattern: ABC in `base.py`, implementations alongside:

- **AI**: Anthropic, OpenAI, OpenRouter, LiteLLM (proxy), Gemini, Mistral, DeepSeek, Qwen, vLLM
- **SMS**: Twilio, Sinch, Telnyx, VoiceMeUp
- **Email**: ElasticEmail, SendGrid
- **Chat**: Telegram, Teams (Bot Framework), Facebook Messenger
- **RCS**: Twilio, Telnyx
- **WhatsApp**: Twilio, Personal (native linked device)

### Storage & Realtime

- **ConversationStore** ABC — `InMemoryStore` (default), `PostgresStore` (production)
- **RealtimeBackend** ABC — ephemeral events (typing, presence, reactions)

## Project Structure

```
src/roomkit/
├── core/           # Framework, hooks, event routing, inbound pipeline
├── channels/       # Channel ABC + implementations (Voice, AI, WebSocket, etc.)
├── providers/      # 38 subdirs — AI, SMS, Email, Chat, realtime provider integrations
├── models/         # Pydantic models — enums, events, rooms, participants
├── voice/          # Voice subsystem
│   ├── backends/   # Audio transports (FastRTC, RTP, SIP, Twilio, WebTransport, Local, Mock)
│   ├── capture/    # Local microphone sources
│   ├── stt/        # Speech-to-text (Deepgram, Sherpa-ONNX, Gemini, Azure MAI, Mock, etc.)
│   ├── tts/        # Text-to-speech (ElevenLabs, Sherpa-ONNX, Gemini, Azure, Mock, etc.)
│   ├── pipeline/   # 12 audio processing stages (VAD, AEC, AGC, Denoiser, Turn, etc.)
│   ├── realtime/   # Speech-to-speech (OpenAI Realtime, Gemini Live)
│   └── testing/    # Helpers for voice tests
├── video/          # Video subsystem — backends, pipeline, recorder, vision, avatar
├── conference/     # Conference support (SFU orchestration, LiveKit)
├── webrtc/         # Vendored WebRTC transport (from fastrtc 0.0.34, not restyled)
├── recorder/       # Room-level media recording
├── store/          # Conversation persistence (Memory, SQLite, Postgres)
├── realtime/       # Ephemeral events (typing, presence, reactions)
├── delivery/       # Persistent delivery queue (Memory, Redis) and its worker
├── sources/        # Event-driven providers (WebSocket, SSE, native relay and linked-device exports)
├── identity/       # User identification resolution
├── orchestration/  # Multi-agent conversation orchestration
├── speaking/       # Speaking turns — whether an agent speaks, offers or stays silent
├── classifiers/    # Narrow typed questions answered with probabilities
├── tasks/          # Background task delegation via child rooms
├── knowledge/      # Knowledge retrieval sources for AI context
├── memory/         # Memory providers for AI context construction
├── skills/         # Agent Skills integration
├── tools/          # Bridges from external tool systems
├── sandbox/        # Sandboxed execution integration
├── scoring/        # Conversation scoring and quality evaluation
├── telemetry/      # Telemetry providers
└── console/        # Terminal displays for agent development
tests/              # 800+ test files, conftest.py with shared fixtures
examples/           # Guide to ../roomkit-examples/python/
```

## Important Patterns

### ABC + Default Implementation

Every pluggable backend follows: ABC in `base.py`, default in-memory impl, mock for testing.

```python
# ABC
class ConversationStore(ABC):
    @abstractmethod
    async def create_room(self, room: Room) -> Room: ...

# Default
class InMemoryStore(ConversationStore): ...

# Usage
kit = RoomKit()                          # InMemoryStore by default
kit = RoomKit(store=PostgresStore(...))   # Custom backend
```

Applies to: `ConversationStore`, `RoomLockManager`, `RealtimeBackend`, `IdentityResolver`, `InboundRoomRouter`.

### Channel Factory Functions

Channels created via PascalCase factories in `roomkit.channels`:

```python
from roomkit.channels import SMSChannel
sms = SMSChannel("sms-main", provider=TwilioSMSProvider(TwilioConfig(...)))
kit.register_channel(sms)
```

### Hook System

```python
@kit.hook(HookTrigger.BEFORE_BROADCAST)          # Sync: can block/modify
async def filter(event, ctx) -> HookResult: ...

@kit.hook(HookTrigger.AFTER_BROADCAST, execution=HookExecution.ASYNC)  # Fire-and-forget
async def log(event, ctx) -> None: ...
```

### Pipeline Provider Pattern

Each of the 12 pipeline stages lives in `voice/pipeline/<stage>/`:
- `base.py` — ABC with `process()`, `reset()`, `close()`
- `mock.py` — Mock with pre-configured event sequences
- Implementation files alongside (e.g., `vad/silero.py`, `aec/speex.py`)

## Development Standards

### Code Style

- `from __future__ import annotations` — always first import
- **All imports at the top of the file** — never import inside functions or methods (except lazy imports for optional dependencies behind `try/except ImportError`)
- Python 3.12+ — use `X | None` unions, not `Optional[X]`
- Type hints required on all public methods
- Ruff: 99-char line length, `E/F/I/N/UP/B/SIM` rules
- Models use Pydantic `BaseModel`
- Async-first — never use synchronous I/O in async methods
- Logging via `logging.getLogger("roomkit.xxx")` — no `print()`
- **Public API**: a name is public when the `__all__` of `roomkit` or of one of its packages (an `__init__.py`) lists it, imported from that package. A module path (`roomkit.voice.stt.deepgram`) is internal and may move; an underscore name is internal everywhere. Every public name goes in its package's `__all__`, and documents and examples import it from there

### Testing

- Framework: pytest with `asyncio_mode = "auto"` — no `@pytest.mark.asyncio` needed
- Use `SimpleChannel` fixture from `tests/test_framework.py` for core tests
- Use mock providers (`MockVADProvider`, `MockSTTProvider`, etc.) with event sequences
- Voice pipeline tests: `backend.simulate_audio_received()` to trigger processing
- Run `uv run pytest` (not `python -m pytest`)

#### Rules for a test

The suite is run in parallel, in any order, and only in part while
developing (`make test-changed`). Every test is paid for at each run and at
each refactoring; it has to earn that.

- **A test checks a behaviour someone relies on**: what a caller, a channel or
  the wire observes. Not a private attribute's value, not the order of
  internal calls, unless that order is the contract.
- **A bug fix brings the test that failed before the fix**, next to the tests
  of that behaviour: extend or parametrize the existing test before adding a
  sibling. Cases that differ only by their input are one parametrized test.
- **Search before adding.** A test for the same behaviour may already exist:
  look for it by the function under test, or run `make test-changed` after
  the change and read which tests ran. Two tests that set up the same
  scenario and assert the same thing are one too many.
- **Nothing Python, pydantic or `enum` already guarantees**: no member counts,
  no `Enum("invalid")` raising, no restated field defaults. A value that
  crosses the wire or the store is pinned once, in one place.
- **A change that makes a test redundant deletes it** in the same commit, and
  the commit says which test now covers the behaviour. Deleting a test is a
  normal change, not a loss of coverage to avoid.
- **Under 0.1 s.** Wait on an event, a future or `asyncio.wait_for`, never on
  a fixed sleep; poll with a deadline only when nothing can be awaited.
  Delays and timeouts under test are configured in milliseconds, not left at
  their production defaults. A test that must measure real time is marked
  `wallclock`; load and contention go under `stress`; a type checker run in a
  subprocess goes under `typing`, which `make typecheck` runs.
- **Passes alone and in any order.** No `sys.modules[...] = fake` at import
  time and no manual patch/restore: use `monkeypatch` or a fixture, which
  undo themselves. No fixed port: bind port 0. Close what the test opened —
  `await kit.close()`, not only the channel: a kit left open makes the
  test's teardown wait for its delivery lane.
- **Real services self-skip**: a test that needs Postgres, Redis, a LiveKit
  server or downloaded models reads its DSN, URL, key or directory from the
  environment and skips without it (`ROOMKIT_LIVEKIT_URL`,
  `ROOMKIT_LIVE_MODELS_DIR`). CI's integration job provides Postgres and
  Redis. A vendor's API is reached through a fake of its SDK or its wire,
  never over the network.
- **A new test file sits with its subsystem**: `tests/voice/`,
  `tests/conference/`, `tests/orchestration/`… mirroring `src/roomkit/`.
  The flat root of `tests/` is for the core.

### Adding New Components

Every new feature, provider, or channel type **must** include:

1. **Tests** — unit tests + integration tests where applicable
2. **Documentation** — update or add a guide in `../roomkit-docs/docs/guides/`, add a section to `../roomkit-docs/docs/features.md`, and update `../roomkit-docs/mkdocs.yml` nav if adding a new guide page
3. **Example** — add a runnable example in `../roomkit-examples/python/` demonstrating the feature end-to-end

#### Where an implementation lives

**Placement follows the ABC, never the vendor.** An implementation sits with the
contract it implements, not with the company that supplies it. The repo already
splits two vendors this way: Twilio is in `providers/twilio/` for SMS and RCS
*and* in `voice/backends/twilio_ws.py` for voice; ElevenLabs is in
`providers/elevenlabs/` for realtime *and* in `voice/tts/elevenlabs.py` for
synthesis. Each is self-contained — neither reaches into the other's directory.

`providers/` is the **messaging-and-AI provider subsystem**, not a home for
vendors. It holds its own ABCs — `providers/ai/base.py`, `providers/sms/base.py`,
`providers/email/base.py`, `providers/rcs/base.py`, `providers/whatsapp/base.py`,
`providers/http/base.py` — and the vendor directories that implement several of
*those* at once, which is what earns the vendor-first grouping there and only
there.

**New provider** (messaging or AI): config in `providers/<name>/config.py`, implementation in `providers/<name>/<type>.py`, export from `providers/<name>/__init__.py`, add tests, add example in `../roomkit-examples/python/`, add to docs.

**New backend for a subsystem ABC** (conference, voice transport, STT, TTS, recorder, store, realtime, identity): implementation beside the ABC it implements — `conference/<name>.py`, `voice/backends/<name>.py`, `voice/stt/<name>.py`, `recorder/<name>.py` — self-contained, with its own config dataclass, exported from the subsystem `__init__.py`. Optional runtime deps get their own extra in `pyproject.toml`, named for the vendor. Add tests, example and docs as above.

**New pipeline stage**: implement ABC in `voice/pipeline/<stage>/`, add mock, export from subdirectory and `voice/pipeline/__init__.py`, add tests, add guide in `../roomkit-docs/docs/guides/`, add example.

**New channel type**: add to `ChannelType` enum, extend `TransportChannel` or `Channel`, export from `channels/__init__.py`, add tests, add example, update `features.md`.

## Boundaries

### Always

- Run `make all` before committing
- Add tests for new features
- Add documentation and a runnable example for new features/providers
- List every new public name in its package's `__all__` (Public API, under Code Style)
- Use `model_copy(update={...})` for Pydantic model updates

### Ask First

- Adding dependencies to `pyproject.toml`
- Changing public API signatures
- Modifying hook trigger behavior
- Changes to the inbound processing pipeline

### Never

- Modify `_version.py` manually (managed by release script)
- Use synchronous I/O in async methods
- Add `print()` — use `logging.getLogger()`
- Break backward compatibility of public API
- Commit without running tests
- Add secrets or credentials to code
- Name a downstream application or its tickets in a commit message (`Luge`, `LUG-…`) — the repository is public; reference `RMK-…` ids. The `no-downstream-names` commit-msg hook and CI enforce it

## Reference

For detailed API patterns, content types, hook triggers, and code examples, see [AGENTS.md](AGENTS.md).
