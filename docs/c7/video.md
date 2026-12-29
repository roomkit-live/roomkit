# Video

Real-time video channels with pluggable processing pipelines, vision AI, bridging, recording, and avatar output.

## Video Channels

| Channel | ChannelType | Use Case |
|---------|-------------|----------|
| `VideoChannel` | `VIDEO` | Video-only transport (webcam, screen, WebSocket, WebRTC) |
| `AudioVideoChannel` | `AUDIO_VIDEO` | Combined A/V backends (SIP, RTP, FastRTC); extends `VoiceChannel` |
| `RealtimeAudioVideoChannel` | `REALTIME_AUDIO_VIDEO` | Speech-to-speech AI with video (e.g. Anam avatar); extends `RealtimeVoiceChannel` |

```python
from roomkit import RoomKit, VideoChannel
from roomkit.video import MockVisionProvider, VideoPipelineConfig
from roomkit_providers.video import LocalVideoBackend

kit = RoomKit()
video = VideoChannel(
    "video-main",
    backend=LocalVideoBackend(device=0, fps=30, width=640, height=480),
    pipeline=VideoPipelineConfig(vision=MockVisionProvider()),
    vision_interval_ms=2000,    # vision analysis throttle
    bridge=True,                # optional: or VideoBridgeConfig
)
kit.register_channel(video)

@kit.on("video_vision_result")
async def on_vision(event):
    print(event.data["description"], event.data.get("labels"))

session = await kit.join("webcam-demo", "video-main", participant_id="local-user")
await video.backend.start_capture(session)   # LocalVideoBackend-specific
# ... later
await kit.leave(session)
```

`AudioVideoChannel` adds `video_pipeline=`, `vision=`, `vision_interval_ms=`, `avatar=`, `avatar_encoder=`, `video_bridge=` to the `VoiceChannel` kwargs; its `backend` must implement both `VoiceBackend` and `VideoBackend`. `RealtimeAudioVideoChannel` adds `video_pipeline=`, `vision=`, `vision_interval_ms=`; its provider must implement `RealtimeAudioVideoProvider.on_video()`.

## VideoFrame

Inbound frames are `VideoFrame` dataclasses: `data: bytes`, `codec="h264"`, `width=640`, `height=480`, `timestamp_ms`, `keyframe=False`, `sequence`, `metadata`. Encoded codecs: `h264`, `vp8`, `vp9`, `av1`; raw: `raw_rgb24`, `raw_bgr24`, `raw_yuv420p`, `raw_nv12` (`is_encoded`/`is_raw` properties). Outbound streaming uses `VideoChunk` (encoded only).

## Video Pipeline

Inbound order: `[Decoder] -> [Resizer] -> [Transforms...] -> [Filters...] -> taps/bridge/vision`. All stages optional; decoder, resizer, and vision are singular, transforms and filters are chained lists. Vision runs async on its own throttled schedule; the rest is synchronous per-frame.

```python
from roomkit_providers.video import PyAVVideoDecoder
from roomkit_providers.video import PyAVVideoResizer

pipeline = VideoPipelineConfig(
    decoder=PyAVVideoDecoder(output_format="rgb24"),
    resizer=PyAVVideoResizer(width=640, height=480, keep_aspect=True),
    transforms=[], filters=[], vision=vision,
    recorder=recorder,
    recording_config=VideoRecordingConfig(storage="./recordings", format="mp4",
                                          codec="auto", fps=15.0,
                                          encryption=my_cipher),
)
```

A session's recording is encrypted at rest (RFC §17.6) with `encryption=`, the same `RecordingEncryption` the audio and room recorders take (`from roomkit.voice.pipeline import RecordingEncryption`): each finished file, at `stop()` or `close()` and also when finishing it failed, goes through `encrypt_file()`, the result's `url` names the encrypted artifact and `metadata["encryption"]` the cipher; a file the cipher cannot encrypt is deleted. `storage_encrypted_at_rest=True` states that the storage encrypts: with no `encryption`, the file stays as written and `metadata["encryption"] == "storage"`. With neither, the file is stored unencrypted, as the video recorders do not refuse to start. An empty `storage` selects `./recordings`. A recording the recorder refuses to start, such as one whose `storage` contains `..` or is a URL, or whose `format` is no plain file extension (`mp4/../../x`) (`ValueError`), fails `kit.join()` before the session is bound.

| Stage | Role | Implementations |
|-------|------|-----------------|
| Decoder (`VideoDecoderProvider`) | Encoded → raw pixels; returns `None` until keyframe | `PyAVVideoDecoder`, mock |
| Resizer (`VideoResizerProvider`) | Downscale raw frames to fit target box | `PyAVVideoResizer`, mock |
| Transform (`VideoTransformProvider`) | Per-frame pixel modification (fast, sync) | `VideoEffectTransform(effect=...)`: grayscale, sepia, invert, blur, cartoon, edges, sketch, pixelate; mock |
| Filter (`VideoFilterProvider`) | Inspect/replace frames via `FilterContext` (latest vision result); emit `FilterEvent`s | `YOLODetectorFilter`, `WatermarkFilter`, `CensorVideoFilter`, `FaceTouchFilter` (MediaPipe), `OverlayFilter`, mocks |
| Vision (`VisionProvider`) | Async frame analysis → `VisionResult` | `OpenAIVision`, `GeminiVision`, mock |
| Recorder (`VideoRecorder`) | Tap every frame to file | `PyAVVideoRecorder`, `OpenCVVideoRecorder`, mock |
| Encoder (`VideoEncoderProvider`) | Outbound: raw → H.264 NALs (avatar path) | `PyAVVideoEncoder(width=512, height=512, fps=30, codec="libx264")` |

Import concrete filters, `VideoEffectTransform` and renderers from `roomkit_providers.video` (0.26.0 or later). `YOLODetectorFilter(model="yolo26n.pt", confidence=0.5, classes=None, every_n_frames=1, draw_boxes=False)` supplies object labels. Place `CensorVideoFilter(blocked_labels, replacement="black", grace_frames=0)` after it to blank matching frames. `FaceTouchFilter` emits `face_touch` events.

Keep `Overlay`, `OverlayPosition`, `OverlayFilter`, `OverlayRenderer`, `MockOverlayRenderer` and `SubtitleManager` in `roomkit.video.pipeline.overlay`. Import `TextOverlayRenderer`, `ImageOverlayRenderer`, `RichOverlayRenderer` and `subtitle_overlay` from `roomkit_providers.video`. Use one overlay filter per room and pass `room_id=` to scope transcription hooks.

## Video Backends

Import `SIPVideoBackend` and `RTPVideoBackend` from `roomkit_providers.voice`.
Each provides audio and video on one call.

`VideoBackend` ABC: `connect()`, `accept()`, `disconnect()`, `send_video()`, `send_video_sync()`, `request_keyframe()`, `set_video_passthrough()`; callbacks `on_video_received`, `on_session_ready`, `on_client_disconnected`; `capabilities` flags: `SIMULCAST`, `SVC`, `SCREEN_SHARE`, `RECORDING`, `BANDWIDTH_ESTIMATION`.

| Backend | Class | Extra |
|---------|-------|-------|
| WebSocket | `WebSocketVideoBackend` | `roomkit-providers[websocket-video]>=0.27.0` |
| WebRTC | `FastRTCVideoBackend` (combined A/V) | `roomkit-providers[fastrtc]` |
| RTP | `RTPVideoBackend` (combined A/V) | `roomkit-providers[rtp]` |
| SIP | `SIPVideoBackend` (combined A/V) | `roomkit-providers[sip]` |
| Webcam | `LocalVideoBackend(device=0, fps=30, width=640, height=480)` | `roomkit-providers[local-video]>=0.25.0` |
| Screen | `ScreenCaptureBackend(monitor=1, region=None, fps=5, scale=1.0, diff_threshold=0.0)` | `roomkit-providers[screen-capture]>=0.25.0` |
| Mock | `MockVideoBackend` | built-in |

Import `WebSocketVideoBackend` and `mount_websocket_video` from `roomkit_providers.video`. The backend mounts on FastAPI via `mount_websocket_video(app, backend, path=...)` and auto-creates sessions via `set_session_factory()`. Each backend has a `get_*` lazy loader in `roomkit.video` (e.g. `get_sip_video_backend()`).

The combined A/V backends are `AudioVideoBackend`s: voice backends whose calls may carry video (RFC §12.8.3). Their own `on_session_ready` / `on_client_disconnected` report every call, audio-only ones included; the video of a call is served by the `backend.video` facet, a `VideoBackend` whose sessions carry the call's id (`backend.video.on_video_received(cb)`, `backend.video.get_session(call_id)`, `VideoChannel("cam", backend=backend.video)`). `AudioVideoChannel` reads it there and fires `ON_VIDEO_SESSION_STARTED` / `ENDED` once per call with video. The video methods once on the backend itself (`get_video_session()`, `on_video_received()`, `send_video()`…) were removed in 0.123.0: call them on `backend.video` (`get_video_session()`, `list_video_sessions()` and `video_capabilities` are `get_session()`, `list_sessions()` and `capabilities` there).

## Vision Providers

```python
from roomkit_providers.vision.openai import OpenAIVision, OpenAIVisionConfig

# Defaults target Ollama: base_url="http://localhost:11434/v1", model="qwen3.5"
vision = OpenAIVision(OpenAIVisionConfig(
    api_key="sk-...", base_url="https://api.openai.com/v1",
    model="gpt-6.2-sol", detail="low", max_tokens=25000,
))  # transport=httpx2.AsyncBaseTransport: every request goes through it, for a
    # policy on a user-named base_url (as on OpenAI)
# GeminiVision(GeminiVisionConfig(api_key="AIza...", model="gemini-3.8-flash"))
```

On OpenAI's own endpoint `OpenAIVision` sends the cap as `max_completion_tokens` from GPT-4.1 and on the o-series, and leaves the temperature out from GPT-5 and on the o-series, as `OpenAIConfig` profiles those models; another server gets `max_tokens` and `temperature` as set. A reasoning model counts its reasoning in the cap, and an answer cut before any visible output is empty: OpenAI suggests reserving 25,000 tokens to start with.

`await provider.analyze_frame(frame, prompt=None)` returns `VisionResult(description, labels, confidence, faces, text, metadata)` — `text` is OCR, `faces` are `FaceDetection` boxes. Results are cached per session (`channel.get_last_vision_result(session_id)`), emitted as `video_vision_result` framework events, and read by every `AIChannel` of the room in its turn's notes as a `<vision>` block (its system prompt and binding never change with the camera; the view ends with its video session, and with a result the provider returns with an empty description, which is not published). For realtime voice, `setup_realtime_vision(kit, room_id, voice_channel_id)` injects the same block via `inject_text(silent=True)`.

For on-demand descriptions, install `roomkit-tools>=0.9.0` and the capture
backend for your device. The SDK extras `roomkit[local-video]` and
`roomkit[screen-capture]` include both. The chat receives a text description.

```python
from roomkit_tools.roomkit.vision import DescribeScreenTool, DescribeWebcamTool, ListWebcamsTool
```

Use `roomkit[screen-input]` for optional mouse and keyboard control with
`roomkit_tools.roomkit.vision.ScreenInputTools`. The previous tool imports
from `roomkit.video` and `roomkit.video.vision` emit a `FutureWarning`.

## Video Hook Triggers

| Trigger | Fires When | Execution |
|---------|-----------|-----------|
| `ON_VIDEO_SESSION_STARTED` | Backend signals video path live and session bound | async |
| `ON_VIDEO_SESSION_ENDED` | Session unbound / client disconnected | async |
| `ON_VISION_RESULT` | Vision analysis completed (`VisionEvent`) — can block or modify the description | sync |
| `ON_VIDEO_DETECTION` | Pipeline filter emitted a detection (`VideoDetectionEvent`: `kind`, `labels`, `confidence`, `metadata`) | async |
| `BEFORE_BRIDGE_VIDEO` | Frame about to be bridge-forwarded (`BridgeVideoEvent`); `HookResult.block()` drops it | sync |
| `ON_SCREEN_SHARE_STARTED` / `STOPPED` | ConferenceChannel: `SCREEN_SHARE`-kind track published/unpublished | async |
| `ON_VIDEO_TRACK_ADDED` / `REMOVED` | Reserved — defined in `HookTrigger`, not yet fired by built-in channels | — |

## Video Bridge

`bridge=True` (or `VideoBridgeConfig(enabled=True, max_participants=10, forwarding_strategy="forward", keyframe_interval_s=5.0)`) forwards frames between sessions in the same room for human-to-human video, requesting keyframes (PLI) from sources periodically and when receivers join. `channel.set_bridge_filter(fn)` installs a synchronous per-frame filter `(source_session, frame) -> frame | None` — the fast-path alternative to `BEFORE_BRIDGE_VIDEO`.

## Avatars

Use `AvatarProvider` and `MockAvatarProvider` from `roomkit.video.avatar` on `AudioVideoChannel`. Import `MuseTalkAvatarProvider` (local GPU) and `WebSocketAvatarProvider` (remote inference) from `roomkit_providers.video` in 0.27.0 or later. Install the `musetalk` extra and prepare the MuseTalk v1.5 checkout, inference dependencies and weights for local inference. Center the face on OpenCV 5. Use the `websocket-avatar` extra for remote animation. Pair with `avatar_encoder=PyAVVideoEncoder(...)` for RTP/SIP output. For cloud avatars, use `roomkit_providers.anam.AnamAvatarProvider` with external TTS or `AnamRealtimeProvider` on a `RealtimeAudioVideoChannel`.

## Optional Extras

`roomkit-providers[video]>=0.24.0` (PyAV stages: av, numpy) · `roomkit-providers[local-video]>=0.26.0` (webcam, OpenCV recorder, effects and text) · `roomkit-providers[screen-capture]>=0.25.0` (mss) · `[screen-input]` (pyautogui) · `roomkit-providers[yolo]` (Ultralytics) · `roomkit-providers[mediapipe]` · `roomkit-providers[video-overlay]` (Pillow) · `roomkit-providers[fastrtc]`/`roomkit-providers[rtp]`/`roomkit-providers[sip]`/`roomkit-providers[anam]>=0.23.0` (transports / cloud avatar).
