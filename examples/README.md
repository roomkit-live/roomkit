# RoomKit Examples

Runnable examples demonstrating RoomKit features. Each file is self-contained
with a docstring explaining prerequisites and run command.

```bash
# Run any example:
uv run python examples/<example>.py

# Enable console dashboard (voice examples):
CONSOLE=1 uv run python examples/<example>.py
```

## Voice

| Example | Feature | Description |
|---------|---------|-------------|
| `wake_word.py` | Wake word | A French phrase you type, recognized locally, opens a call that hears it from its start |
| `shared_mic_capture.py` | Shared capture | Mic owned outside the session, so speech before it opens is replayed in |
| `voice_cloud.py` | Cloud pipeline | Deepgram STT + Claude + ElevenLabs TTS with full audio pipeline |
| `voice_gradium.py` | Cloud pipeline | Gradium STT/TTS + Claude with local mic |
| `voice_deepgram_grok.py` | Cloud pipeline | Deepgram STT + Claude Haiku + Grok TTS |
| `voice_deepgram_language_lock.py` | STT language | Deepgram Nova-3 starts in `multi`, locks the next stream to the language the caller uses |
| `voice_expressive.py` | TTS | ElevenLabs expressive voice with emotion and accent tags |
| `voice_neutts.py` | TTS | NeuTTS with zero-shot voice cloning from reference audio |
| `voice_local_onnx_vllm.py` | Local AI | Fully local voice assistant with sherpa-onnx STT/TTS + vLLM |
| `voice_local_offline.py` | Local AI | Voice agent with no network: models downloaded once by name, llama.cpp, RNNoise, Smart Turn |
| `voice_parakeet_tdt.py` | Local STT | NVIDIA Parakeet TDT ASR for offline speech recognition |
| `voice_qwen3_asr.py` | Local STT | Qwen3-ASR speech recognition pipeline |
| `voice_qwen3_tts.py` | Local TTS | Qwen3 text-to-speech with voice cloning |
| `voice_pipeline.py` | Audio pipeline | Voice channel with audio processing pipeline (AEC, VAD, diarization, DTMF) |
| `voice_pipeline_advanced.py` | Audio pipeline | Advanced pipeline: AGC, denoiser, debug taps, multiple recorders |
| `voice_sherpa_onnx_vad.py` | VAD | Neural VAD + denoiser with sherpa-onnx models |
| `voice_smart_turn.py` | Turn detection | Audio-native turn detection with smart-turn ONNX model |
| `voice_greeting.py` | Voice UX | Patterns for greeting callers on session start |
| `voice_say_play.py` | Voice UX | Proactive voice output via `say()` and `play()` methods |
| `audio_level_vu_meter.py` | Audio levels | VU meter / audio level monitoring with LocalAudioBackend |
| `wav_recorder.py` | Recording | Debug audio recording with WavFileRecorder pipeline stage |
| `voice_sensitive_data.py` | Security | DTMF redaction and recording encryption at rest (RFC 17.6) |
| `grok_tts.py` | TTS | xAI Grok text-to-speech provider demo |
| `gemini_tts.py` | TTS | Gemini TTS provider API: one-shot, streaming deltas, `style_prompt` — writes WAV files |
| `gemini_tts_room.py` | TTS + room | A room that speaks what you type: CLI channel → Gemini TTS → speakers, with expression tags |
| `ai_image_reference.py` | AI + images | An image by reference: the application keeps its media, a `media_resolver` hands the model the bytes, the store keeps the reference alone |
| `ai_attached_media.py` | AI + images | Files an application keeps beside a message's words: an `attached_media` reader names them, the model sees the image on later turns too, the store keeps the message as stored |
| `voice_fish_audio.py` | TTS | Fish Audio Drama 3: a plain line, a directed one, sentences fed one by one, a dialogue — writes WAV files |
| `meeting_transcription.py` | STT (batch) | A meeting recording → Gemini STT speaker turns → room → AI channel writes the minutes |

## Voice -- SIP / RTP / Transport

| Example | Feature | Description |
|---------|---------|-------------|
| `voice_sip.py` | SIP | Accept SIP calls from a PBX with full hook pipeline |
| `voice_sip_play_prompt.py` | SIP + prompts | Play a WAV prompt to a caller while the AI is muted (runs on mocks by default) |
| `voice_sip_bridge.py` | SIP bridge | Bridge two SIP calls with live Deepgram transcription |
| `voice_sip_bridge_summary.py` | SIP bridge | Bridge SIP calls and summarize transcript with Claude |
| `voice_sip_dtmf.py` | SIP + DTMF | SIP with DTMF tone detection as AI tool calls for IVR |
| `voice_sip_local_agent.py` | SIP + local AI | SIP to fully local AI agent — no cloud dependencies |
| `voice_sip_auth.py` | SIP auth | SIP with authentication and registrar support |
| `voice_sip_dial.py` | SIP outbound | Outbound SIP dialing with Gemini Live AI |
| `voice_rtp.py` | RTP | RTP voice backend with mock providers |
| `voice_fastrtc.py` | WebRTC | Voice assistant over FastRTC WebSocket transport |
| `voice_webtransport.py` | WebTransport | Voice echo via QUIC datagrams (WebTransport) |
| `voice_bridge_with_ai.py` | Multi-party | Multi-party bridge with AI moderator that can interject |
| `voice_bridge_summary.py` | Multi-party | Bridge multi-party call and summarize with AI |
| `voice_multibackend_bridge.py` | Multi-transport | SIP phones and browsers in one bridged room (`add_backend`), live AI analysis, summary at the end |
| `rtp_gradium_stt.py` | RTP + STT | RTP receiver with Gradium STT transcription |
| `rtp_video_call.py` | RTP + video | RTP audio + video direct transport |

## Voice -- Realtime (Speech-to-Speech)

| Example | Feature | Description |
|---------|---------|-------------|
| `voice_session_ending.py` | Ending a call | A session ends after a silence, or once the model has said goodbye (no key needed) |
| `realtime_voice_gemini.py` | Gemini Live | Gemini Live API minimal example over WebSocket |
| `realtime_voice_fastrtc.py` | Gemini + WebRTC | Gemini Live speech-to-speech over FastRTC WebRTC |
| `realtime_voice_local_gemini.py` | Gemini + local | Gemini Live with local mic and speakers |
| `realtime_voice_local_openai.py` | OpenAI Realtime | OpenAI Realtime with local mic and speakers |
| [realtime_voice_local_qwen.py](realtime_voice_local_qwen.py) | Qwen Audio Live | Speak over the assistant, call an inventory tool, or delegate arithmetic with a microphone and echo cancellation |
| [realtime_qwen_live_probe.py](realtime_qwen_live_probe.py) | Qwen Audio Live | Exercise duplex, frontend tools and hosted reasoning with synthetic speech and optional WAV capture |
| `realtime_voice_local_elevenlabs.py` | ElevenLabs | ElevenLabs speech-to-speech with local mic |
| `realtime_voice_local_xai.py` | xAI Realtime | xAI Grok Realtime with local mic and speakers |
| `realtime_voice_local_personaplex.py` | PersonaPlex | PersonaPlex speech-to-speech with local mic |
| `realtime_voice_sip_gemini.py` | SIP + Gemini | SIP calls routed to Gemini Live |
| `realtime_voice_sip_elevenlabs.py` | SIP + ElevenLabs | SIP calls routed to ElevenLabs Conversational AI |
| `realtime_elevenlabs_tools.py` | ElevenLabs tools | ElevenLabs Conversational AI with client-side tool calling |
| `realtime_av_anam.py` | Avatar | Realtime audio-video with Anam AI avatar |
| `realtime_av_bridge_detections.py` | Avatar bridge | What a `RealtimeAVBridge`'s video filters detect, handed to `on_video_detection` (mock provider, no API key) |
| `realtime_tool_gate.py` | Tool gate | One pre-execution gate for every realtime tool call — API, spoken, and infrastructure (mock provider, no API key) |
| `realtime_tool_images.py` | Tool images | A tool's screenshot reaches a realtime model that reads images, and its text with `[image]` marks any other (mock provider, no API key) |

## Video

| Example | Feature | Description |
|---------|---------|-------------|
| `webrtc_video.py` | WebRTC | WebRTC audio + video with AI vision analysis |
| `websocket_video.py` | WebSocket | WebSocket video streaming with AI vision |
| `webcam_assistant.py` | Webcam | Chat with Claude about what it sees on your webcam |
| `webcam_vision.py` | Webcam | Webcam vision analysis with periodic AI snapshots |
| `webcam_recording.py` | Recording | Webcam recording to MP4 file |
| `webcam_censor.py` | Vision filter | Webcam content censoring with recording |
| `screen_describe.py` | Screen capture | Screen description with AI analysis |
| `screen_assistant_ai.py` | Screen + voice | AI screen assistant with speech-to-speech voice |
| `video_live_subtitles.py` | Subtitles | Real-time translated subtitles on webcam video |
| `avatar_call.py` | Avatar + SIP | SIP call with lip-synced avatar video |
| `sip_anam_avatar.py` | Avatar + SIP | SIP-to-Anam AI Avatar bridge |
| `sip_openai_anam_avatar.py` | Avatar + OpenAI | SIP + OpenAI Realtime + Anam Avatar |
| `sip_video_call.py` | SIP video | SIP audio + video call handler |
| `sip_video_bridge.py` | SIP video | Bridge two SIP audio + video calls |
| `sip_send_video.py` | SIP video | SIP send video test pattern |
| `pyav_video_recorder.py` | Recording | PyAV H.264 webcam recorder to MP4 |
| `room_media_recorder.py` | Recording | Room-level media recording: mic + webcam to MP4 |
| `room_recording_on_demand.py` | Recording | Start, feed and stop a recording on an existing room, each start and stop announced, and a trace committed outside the pipeline (mock recorder, no dependency) |
| `conference_recording_result.py` | Recording | Conference recording: finding where each track's file was written |
| `conference_quickstart.py` | Conference | End-to-end conference on the mock backend: mint, lanes, attributed transcriptions |
| `conference_livekit.py` | Conference | A real conference on a LiveKit SFU: two humans, one bot, resume mode |
| `conference_ai_meeting.py` | Conference | The real STT→LLM→TTS loop: a human speaks, the AI answers on the bot's track |
| `conference_realtime_ai.py` | Conference | Speech-to-speech N→1: one realtime session hears the mixed meeting and speaks on the bot's track |
| `conference_notetaker_on_demand.py` | Conference | Hot-plugging intelligence: a purely human meeting gains its notetaker on demand |
| `conference_identity_provenance.py` | Conference | Who a conference believes when it identifies a participant |
| `conference_fault_injection.py` | Conference | Testing a conference against a backend that fails, lags and varies its audio formats |

## Text / Messaging

| Example | Feature | Description |
|---------|---------|-------------|
| `quickstart.py` | WebSocket | Two WebSocket users chatting with an AI assistant |
| `anthropic_ai.py` | Anthropic | AI-powered assistant using Anthropic Claude |
| `openai_ai.py` | OpenAI | AI-powered assistant using OpenAI GPT |
| `openai_outbound_policy.py` | OpenAI | An outbound policy through `transport=`: a private endpoint refused before a byte leaves, to an AI and an image provider (mock endpoint, no API key) |
| `openai_responses_token_source.py` | OpenAI | The Responses API, stateless and streamed, its bearer token from a host's renewable source: a tool round, a failure without the token, a signed-out source refused before the request (mock endpoint, no API key) |
| `cerebras_ai.py` | Cerebras | Assistant with Cerebras reasoning and model selection |
| `mistral_ai.py` | Mistral | AI-powered assistant using Mistral AI |
| `openrouter_ai.py` | OpenRouter | Interactive CLI for any of 300+ models behind one key |
| `deepseek_ai.py` | DeepSeek | Interactive CLI with DeepSeek's thinking mode and effort tiers |
| `qwen_ai.py` | Qwen | Interactive CLI on Alibaba Model Studio, with a real thinking token budget |
| `acp_claude_code.py` | ACP / Claude Code | Interactive Claude Code with live Markdown, reasoning, tools, and permissions |
| `acp_room_mcp.py` | ACP / Claude Code | One channel, two rooms: an MCP server per room (`mcp_servers` as a function of the room) and every session in `default` mode (`session_config`), so each MCP call reaches RoomKit's gate |
| `gemini_vertex_ai.py` | Gemini / Vertex | Gemini on Vertex AI — regional endpoint, data residency, ADC auth |
| `ollama_ai.py` | Ollama | AI-powered assistant using Ollama's native API (proper thinking support) |
| `llamacpp_tools.py` | llama.cpp | A local model RoomKit downloads and runs itself, calling tools (nothing to install beside it) |
| `ollama_cli.py` | Ollama | Interactive CLI test bed — `--think`/`--no-think`, `--stream`/`--no-stream`, `--mcp <url>` |
| `ovhcloud_olala.py` | OVHcloud Olala | Interactive CLI with Olala 1.0 mini on OVHcloud AI Endpoints (OpenAI-compatible API), reasoning shown and tools called |
| `azure_ai.py` | Azure | Azure AI Foundry with OpenAI-compatible API |
| `multichannel_bridge.py` | Multi-channel | WebSocket + SMS + Email + HTTP + AI bridged together |
| `teams_bot.py` | Teams | Microsoft Teams bot via Bot Framework |
| `teams_echo.py` | Teams | Microsoft Teams echo bot with MockTeamsProvider |
| `telegram_bot.py` | Telegram | Telegram bot with webhook integration |
| `whatsapp_personal.py` | WhatsApp | WhatsApp Personal via neonize protocol |
| `facebook_messenger.py` | Messenger | Facebook Messenger chat integration |
| `http_webhook.py` | HTTP | Generic HTTP webhook channel |
| `voicemeup_sms.py` | SMS | VoiceMeUp SMS provider with webhooks |
| `elasticemail.py` | Email | Elastic Email provider integration |
| `async_sms_notification.py` | SMS + voice | Cross-channel SMS notification during a voice call |
| `websocket_streaming.py` | WebSocket | WebSocket streaming text delivery protocol |
| `delivery_status_webhook.py` | Webhooks | Delivery status tracking with webhook callbacks |

## AI Features

| Example | Feature | Description |
|---------|---------|-------------|
| `ai_tools_function_calling.py` | Tools | Custom tools, function calling, and per-room tool config |
| `ai_tool_search.py` | Tools | Progressive tool disclosure for large catalogues (find_tools/list_tools) |
| `ai_tool_history.py` | Tools | An earlier turn's tool call and result, replayed in the next turn's history (mock provider, no API key) |
| `ai_shared_agent_rooms.py` | Context | One agent shared by two rooms: a Stop scoped to one room (`steer(room_id=)`), a captionless upload described (`describe_empty_event`), the host's own identity (`identity_in_prompt=False`) (mock provider, no API key) |
| `agent_skills_in_memory.py` | Skills | Skills from a store (`SkillRegistry.add`), an agent's subset (`copy`), the turn's measured footprint the memory reserves, and `RunSkillScriptTool` (mock provider, no API key) |
| `ai_continuation_policy.py` | Tools | Go on an answer that announced an action and stopped, and the `unfinished` end once the tries run out (mock provider, no API key) |
| `ai_thinking.py` | Reasoning | Extended thinking / chain-of-thought support |
| `ai_multi_speaker.py` | Context | Speaker attribution on user turns when several people talk in a room (mock provider, no API key) |
| `ai_planning.py` | Planning | Structured task tracking with `plan_tasks` tool |
| `ai_eviction.py` | Token mgmt | Auto-pagination of large tool results to avoid overflow |
| `ai_memory.py` | Memory | SummarizingMemory for long conversations with compression |
| `ai_knowledge_scoring.py` | Retrieval | Knowledge retrieval and response scoring with RetrievalMemory |
| `memory_provider.py` | Memory | Custom MemoryProvider for AI context construction |
| `mcp_tool_provider.py` | MCP | Model Context Protocol tool provider integration |
| `mcp_stdio_tools.py` | MCP | An MCP server started as a command (stdio), its tools used by a local llama.cpp model |
| `mcp_read_resource.py` | MCP | Read an MCP server's resource with `discover=False`: no `tools/list` sent |
| `mcp_question_handler.py` | MCP | An MCP server asks for a form to be filled in before it runs a tool, and `question_handler=` answers for the person (scripted model, no API key) |
| `mcp_tasks.py` | MCP | An MCP server runs a long tool call as a task: the provider follows it to its result, and `tool_timeouts=` bounds it (scripted model, no API key) |
| `mcp_server_labels.py` | MCP | Two MCP servers composed, each with `label=`: an alias runs on the server it names, and a policy that names a server holds over a catalogue of aliases |
| `agent_skills.py` | Skills | Agent skills discovery and registration |
| `skill_active_manifest.py` | Skills | A host manifest that marks what the room already loaded, via `active_skill_names` (mock provider, no API key) |
| `streaming_tools.py` | Streaming | Streaming text delivery with interleaved tool calls |
| `tool_call_events.py` | Tool events | Tool call ephemeral event tracking |
| `tool_call_context.py` | Tool context | Which room and whose turn a handler runs under, and resolving the actor before trusting it |
| `external_tool_handler.py` | Tool policy | Tools an external agent runs still go through RoomKit's policy and hooks: allow, deny, ask, rewritten arguments (offline) |
| `image_generation.py` | Image gen | An agent that draws: `generate_image` tool → `ImageProvider` → image in the room, image file on disk |
| `guardrails.py` | Safety | Multi-layer safety: PII redaction, jailbreak detection, output guards |

## Orchestration (Multi-Agent)

| Example | Feature | Description |
|---------|---------|-------------|
| `orchestration_routing.py` | Routing | Rule-based routing with ConversationRouter |
| `orchestration_loop.py` | Loop | Coder/reviewer loop with `can_return_to` |
| `orchestration_loop_cli.py` | Loop CLI | Interactive loop with multiple parallel reviewers |
| `orchestration_swarm.py` | Swarm | Swarm where any agent can hand off to any other |
| `orchestration_swarm_cli.py` | Swarm CLI | Interactive swarm orchestration with specialist agents |
| `discussion_console.py` | Discussion console | Talk with three agents from a full-screen terminal: the room, the agents' live state, the speak queue |
| `strategy_on_the_fly.py` | Strategies | A live room changes strategy: plain chat, then a Discussion that reads the history, then a Swarm (offline) |
| `discussion_two_workers.py` | Discussion across processes | Two workers on one store: a worker that did not install the discussion follows it, one queue, one lease, a crash taken over (offline) |
| `classifier_judgments.py` | Classifiers | Three judgments in one call compose whether Nova speaks; mock, Jev, OpenAI, Haiku, any System One server (`CLASSIFIER=system-one`) or a local decision model run through llama.cpp (`CLASSIFIER=llamacpp`) |
| `discussion_dispatch.py` | Discussion dispatch | Who takes a message that names nobody: every agent (32 turns, 26 silent) against a classifier's pick (8 turns, 2 silent); mock, Jev, OpenAI or Haiku |
| `discussion_background.py` | Discussion tasks | Long work as a task, off the floor: a quick question waits 2.6 s behind the job without, is answered at once with; the result relayed or posted (offline) |
| `discussion_acp.py` | Discussion with Claude Code | Claude Code over ACP as @dev in a discussion: answers in its turn, then a task in a session of its own while @sre answers; `--console` to lead it |
| `discussion_group_chat.py` | Discussion | Agents and a person in one conversation: `@name` addressing, one agent at a time, waiting for a person (offline) |
| `orchestration_pipeline.py` | Pipeline | Multi-agent pipeline: triage -> handler -> resolver |
| `orchestration_pipeline_cli.py` | Pipeline CLI | Interactive pipeline triage |
| `orchestration_supervisor.py` | Supervisor | Manual delegation mode supervisor |
| `orchestration_supervisor_parallel_tasks.py` | Supervisor | Parallel analysis workflow with supervisor |
| `orchestration_supervisor_sequential_content_workflow.py` | Supervisor | Sequential content workflow with supervisor |
| `orchestration_supervisor_voice_parallel.py` | Supervisor + voice | Supervisor with parallel voice analysis |
| `orchestration_approval_loop.py` | Approval | Produce/review approval loop strategy |
| `orchestration_voice_mediator.py` | Voice routing | Channel-aware content adaptation with visibility routing |
| `orchestration_voice_triage.py` | Voice triage | SIP voice orchestration with triage and delegation |
| `orchestration_realtime_triage.py` | Realtime triage | SIP + Gemini Live speech-to-speech triage |

## Infrastructure

| Example | Feature | Description |
|---------|---------|-------------|
| `hook_logging_analytics.py` | Hooks | AFTER_BROADCAST async hooks for logging and analytics |
| `hook_moderation.py` | Hooks | Content moderation with BEFORE_BROADCAST hooks |
| `hook_inject_welcome.py` | Hooks | Auto-inject welcome messages with hooks |
| `hook_after_tool_round.py` | Hooks | AFTER_TOOL_ROUND between two tool rounds: withdraw tools for the rest of the turn and tell the model why (mock provider, no API key) |
| `channel_mute_unmute.py` | Channel mgmt | Dynamic channel muting/unmuting and lifecycle hooks |
| `presence_tracking.py` | Presence | Online/away/offline presence tracking |
| `typing_indicators.py` | Typing | Typing start/stop indicator events |
| `reactions.py` | Reactions | Emoji reactions on messages via ephemeral events |
| `read_receipts.py` | Read receipts | Read receipt and delivery tracking |
| `edit_delete_messages.py` | Message ops | Message editing and deletion with EditContent/DeleteContent |
| `response_visibility.py` | Visibility | Control where AI responses are delivered per channel |
| `rich_content_buttons.py` | Rich content | Rich formatted messages with buttons, cards, quick replies |
| `composite_messages.py` | Content types | Multi-part messages with text, media, and location |
| `location_sharing.py` | Location | Geographic location sharing between channels |
| `room_lifecycle.py` | Room mgmt | Room creation, pausing, closing with timers |
| `background_agent_task.py` | Delegation | Background task delegation with `kit.delegate()` |
| `custom_identity_resolver.py` | Identity | Custom IdentityResolver for inbound message senders |
| `identity_verification.py` | Identity | Verify an identified sender: a held question answered once they prove who they are (a link to a PIN page, a code replied in the conversation), an advisor ending it (mock providers, no API key) |
| `rate_limiting.py` | Rate limiting | A binding's RateLimit paces delivery; inbound rate limiting drops a flood |
| `circuit_breaker_retry.py` | Resilience | A binding's RetryPolicy and the channel's circuit breaker, with its framework events |
| `postgres_store.py` | Storage | PostgreSQL storage backend for production |
| `store_filtered_count.py` | Storage | Exact event counts under the filter a page would use |
| `delivery_backend.py` | Delivery | Persistent delivery with InMemoryDeliveryBackend |
| `delivery_redis.py` | Delivery | Redis-backed persistent distributed delivery |
| `turns_redis.py` | Turn backend | An agent's turns in a second process over Redis; the executor killed mid-answer, another takes over |
| `turn_error_classes.py` | Turn backend | An application's error crosses the turn backend as its own class once declared (`error_classes`), as a `RemoteTurnError` keeping its attributes and its `ProviderError` base otherwise |
| `telemetry_console.py` | Telemetry | Console telemetry provider for span timing |
| `telemetry_otel.py` | Telemetry | OpenTelemetry integration |
| `telemetry_pyroscope.py` | Profiling | Continuous CPU profiling with Pyroscope |
| `aicoustics_denoiser.py` | Denoising | AICoustics Quail denoising with RMS stats |
| `dpdfnet_denoiser.py` | Denoising | DPDFNet (or GTCRN) streaming denoiser on a WAV file, with timing and noise-floor figures |
| `test_rnnoise_live.py` | Denoising | RNNoise noise reduction live testing |

## Shared Helpers

The `shared/` directory provides reusable utilities for examples:

| Helper | Description |
|--------|-------------|
| `setup_logging(name)` | Standard logging configuration |
| `require_env(*names)` | Validate required environment variables |
| `run_until_stopped(kit, cleanup=fn)` | Graceful shutdown with signal handling |
| `setup_console(kit)` | Optional console dashboard (`CONSOLE=1`) |
| `build_pipeline(...)` | Audio pipeline assembly from env vars |
| `build_aec(rate, block_ms)` | AEC provider factory (`AEC=webrtc\|speex\|0`) |
| `build_vad(rate)` | VAD provider factory (`VAD=energy\|silero\|ten\|0`) |
| `build_denoiser(rate)` | Denoiser factory (`DENOISE=webrtc\|rnnoise\|sherpa\|dpdfnet\|0`; DPDFNet denoises at its model's rate only) |
| `build_turn_detector()` | Turn detector factory (`TURN_DETECTOR=smart-turn\|0`) |
| `build_debug_taps()` | Debug audio taps (`DEBUG_AUDIO=1`) |
| `auto_select_provider(env, label)` | Interactive provider selection (OpenAI/Gemini) |
| `os_info()` | OS-specific info for system prompts |
| `log_tool_call(event)` | Format and log tool calls in hooks |
