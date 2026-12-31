"""The deprecated names are a migration path, not a requirement for native users."""

from __future__ import annotations

import importlib
import importlib.util
import subprocess
import sys
import warnings
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("package", "old", "module", "new"),
    [
        ("roomkit.providers.buzz", "BuzzAgent", "buzz.agent", "BuzzAgent"),
        ("roomkit.providers.buzz", "BuzzAgentStopCause", "buzz.agent", "BuzzAgentStopCause"),
        ("roomkit.providers.sms", "extract_sms_meta", "sms", "extract_sms_meta"),
        ("roomkit.providers.telegram", "TelegramConfig", "telegram.botapi", "TelegramConfig"),
        ("roomkit.providers.teams", "TeamsConfig", "teams.botframework", "TeamsConfig"),
        ("roomkit.providers.teams", "TeamsMember", "teams", "TeamsMember"),
        (
            "roomkit.providers.teams",
            "InMemoryConversationReferenceStore",
            "teams",
            "InMemoryConversationReferenceStore",
        ),
        (
            "roomkit.providers.teams",
            "ConversationReferenceStore",
            "teams",
            "ConversationReferenceStore",
        ),
        ("roomkit", "RoomKitConsole", "console", "RoomKitConsole"),
        ("roomkit.console", "RoomKitConsole", "console", "RoomKitConsole"),
        ("roomkit.console", "terminal_input", "console", "terminal_input"),
        ("roomkit.console", "terminal_select", "console", "terminal_select"),
        ("roomkit.console", "Choice", "console", "Choice"),
        ("roomkit", "LiveKitConferenceBackend", "conference", "LiveKitConferenceBackend"),
        ("roomkit", "LiveKitConfig", "conference", "LiveKitConfig"),
        (
            "roomkit.conference",
            "LiveKitConferenceBackend",
            "conference",
            "LiveKitConferenceBackend",
        ),
        ("roomkit.conference", "LiveKitConfig", "conference", "LiveKitConfig"),
        (
            "roomkit.conference.livekit",
            "LiveKitConferenceBackend",
            "conference",
            "LiveKitConferenceBackend",
        ),
        ("roomkit.conference.livekit", "LiveKitConfig", "conference", "LiveKitConfig"),
        (
            "roomkit.conference.livekit",
            "VoicePublicationError",
            "conference",
            "VoicePublicationError",
        ),
        ("roomkit.sources", "SSESource", "sources", "SSESource"),
        ("roomkit.sources", "WebSocketSource", "sources", "WebSocketSource"),
        ("roomkit.sources.sse", "SSESource", "sources.sse", "SSESource"),
        ("roomkit.sources.sse", "default_json_parser", "sources.sse", "default_json_parser"),
        ("roomkit.sources.websocket", "WebSocketSource", "sources.websocket", "WebSocketSource"),
        (
            "roomkit.sources.websocket",
            "default_json_parser",
            "sources.websocket",
            "default_json_parser",
        ),
        (
            "roomkit.voice.realtime",
            "WebSocketRealtimeTransport",
            "voice",
            "WebSocketRealtimeTransport",
        ),
        (
            "roomkit.voice.realtime.ws_transport",
            "WebSocketRealtimeTransport",
            "voice",
            "WebSocketRealtimeTransport",
        ),
        ("roomkit.video", "WebSocketAvatarProvider", "video", "WebSocketAvatarProvider"),
        ("roomkit.video.avatar", "WebSocketAvatarProvider", "video", "WebSocketAvatarProvider"),
        ("roomkit.video.avatar", "MuseTalkAvatarProvider", "video", "MuseTalkAvatarProvider"),
        (
            "roomkit.video.avatar.websocket",
            "WebSocketAvatarProvider",
            "video",
            "WebSocketAvatarProvider",
        ),
        (
            "roomkit.video.avatar.musetalk",
            "MuseTalkAvatarProvider",
            "video",
            "MuseTalkAvatarProvider",
        ),
        (
            "roomkit.video.pipeline.filter.mediapipe_face_touch",
            "FaceTouchConfig",
            "video",
            "FaceTouchConfig",
        ),
        (
            "roomkit.video.pipeline.filter.mediapipe_face_touch",
            "FaceTouchFilter",
            "video",
            "FaceTouchFilter",
        ),
        (
            "roomkit.video.pipeline.filter.mediapipe_face_touch",
            "FaceTouchSensitivity",
            "video",
            "FaceTouchSensitivity",
        ),
        ("roomkit.video.pipeline.filter.mediapipe_face_touch", "FaceZone", "video", "FaceZone"),
        (
            "roomkit.video.pipeline.filter.yolo",
            "YOLODetectorFilter",
            "video",
            "YOLODetectorFilter",
        ),
        (
            "roomkit.video.pipeline.filter.censor",
            "CensorVideoFilter",
            "video",
            "CensorVideoFilter",
        ),
        ("roomkit.video.pipeline.filter.watermark", "WatermarkFilter", "video", "WatermarkFilter"),
        (
            "roomkit.video.pipeline.transform.effects",
            "VideoEffectTransform",
            "video",
            "VideoEffectTransform",
        ),
        (
            "roomkit.video.pipeline.overlay.image",
            "ImageOverlayRenderer",
            "video",
            "ImageOverlayRenderer",
        ),
        (
            "roomkit.video.pipeline.overlay.rich",
            "RichOverlayRenderer",
            "video",
            "RichOverlayRenderer",
        ),
        (
            "roomkit.video.pipeline.overlay.text",
            "TextOverlayRenderer",
            "video",
            "TextOverlayRenderer",
        ),
        (
            "roomkit.video.pipeline.overlay.subtitle",
            "subtitle_overlay",
            "video",
            "subtitle_overlay",
        ),
        ("roomkit.video.pipeline.filter", "FaceTouchConfig", "video", "FaceTouchConfig"),
        ("roomkit.video.pipeline.filter", "FaceTouchFilter", "video", "FaceTouchFilter"),
        ("roomkit.video.pipeline.filter", "FaceTouchSensitivity", "video", "FaceTouchSensitivity"),
        ("roomkit.video.pipeline.filter", "FaceZone", "video", "FaceZone"),
        ("roomkit.video.pipeline.filter", "YOLODetectorFilter", "video", "YOLODetectorFilter"),
        ("roomkit.video.pipeline.filter", "WatermarkFilter", "video", "WatermarkFilter"),
        (
            "roomkit.video.pipeline.overlay",
            "ImageOverlayRenderer",
            "video",
            "ImageOverlayRenderer",
        ),
        ("roomkit.video.pipeline.overlay", "RichOverlayRenderer", "video", "RichOverlayRenderer"),
        ("roomkit.video.pipeline.overlay", "TextOverlayRenderer", "video", "TextOverlayRenderer"),
        ("roomkit.video.pipeline.overlay", "subtitle_overlay", "video", "subtitle_overlay"),
        (
            "roomkit.video.pipeline.transform",
            "VideoEffectTransform",
            "video",
            "VideoEffectTransform",
        ),
        ("roomkit.video.pipeline", "FaceTouchConfig", "video", "FaceTouchConfig"),
        ("roomkit.video.pipeline", "FaceTouchFilter", "video", "FaceTouchFilter"),
        ("roomkit.video.pipeline", "FaceTouchSensitivity", "video", "FaceTouchSensitivity"),
        ("roomkit.video.pipeline", "FaceZone", "video", "FaceZone"),
        ("roomkit.video.pipeline", "YOLODetectorFilter", "video", "YOLODetectorFilter"),
        ("roomkit.video.pipeline", "CensorVideoFilter", "video", "CensorVideoFilter"),
        ("roomkit.video.pipeline", "WatermarkFilter", "video", "WatermarkFilter"),
        ("roomkit.video.pipeline", "VideoEffectTransform", "video", "VideoEffectTransform"),
        ("roomkit", "FaceTouchConfig", "video", "FaceTouchConfig"),
        ("roomkit", "FaceTouchFilter", "video", "FaceTouchFilter"),
        ("roomkit", "FaceTouchSensitivity", "video", "FaceTouchSensitivity"),
        ("roomkit", "FaceZone", "video", "FaceZone"),
        ("roomkit.video.backends", "WebSocketVideoBackend", "video", "WebSocketVideoBackend"),
        (
            "roomkit.video.backends.websocket",
            "WebSocketVideoBackend",
            "video",
            "WebSocketVideoBackend",
        ),
        ("roomkit.video.backends", "mount_websocket_video", "video", "mount_websocket_video"),
        (
            "roomkit.video.backends.websocket",
            "mount_websocket_video",
            "video",
            "mount_websocket_video",
        ),
        ("roomkit.video.backends", "LocalVideoBackend", "video", "LocalVideoBackend"),
        ("roomkit.video.backends.local", "LocalVideoBackend", "video", "LocalVideoBackend"),
        ("roomkit.video.backends", "ScreenCaptureBackend", "video", "ScreenCaptureBackend"),
        ("roomkit.video.backends.screen", "ScreenCaptureBackend", "video", "ScreenCaptureBackend"),
        ("roomkit.video.pipeline.encoder.pyav", "PyAVVideoEncoder", "video", "PyAVVideoEncoder"),
        ("roomkit.video.pipeline.encoder", "PyAVVideoEncoder", "video", "PyAVVideoEncoder"),
        ("roomkit.video.pipeline.decoder.pyav", "PyAVVideoDecoder", "video", "PyAVVideoDecoder"),
        ("roomkit.video.pipeline.decoder", "PyAVVideoDecoder", "video", "PyAVVideoDecoder"),
        ("roomkit.video.pipeline.resizer.pyav", "PyAVVideoResizer", "video", "PyAVVideoResizer"),
        ("roomkit.video.pipeline.resizer", "PyAVVideoResizer", "video", "PyAVVideoResizer"),
        ("roomkit.video.recorder.pyav", "PyAVVideoRecorder", "video", "PyAVVideoRecorder"),
        ("roomkit.video.recorder", "PyAVVideoRecorder", "video", "PyAVVideoRecorder"),
        ("roomkit.video.recorder.opencv", "OpenCVVideoRecorder", "video", "OpenCVVideoRecorder"),
        ("roomkit.video.recorder", "OpenCVVideoRecorder", "video", "OpenCVVideoRecorder"),
        ("roomkit.recorder.pyav", "PyAVMediaRecorder", "video", "PyAVMediaRecorder"),
        ("roomkit.recorder", "PyAVMediaRecorder", "video", "PyAVMediaRecorder"),
        (
            "roomkit.voice.realtime.rime",
            "RimeRealtimeConfig",
            "realtime.rime",
            "RimeRealtimeConfig",
        ),
        ("roomkit.voice.realtime", "RimeRealtimeConfig", "realtime.rime", "RimeRealtimeConfig"),
        (
            "roomkit.voice.realtime.rime",
            "RimeRealtimeProvider",
            "realtime.rime",
            "RimeRealtimeProvider",
        ),
        (
            "roomkit.voice.realtime",
            "RimeRealtimeProvider",
            "realtime.rime",
            "RimeRealtimeProvider",
        ),
        (
            "roomkit.providers.personaplex.config",
            "PersonaPlexConfig",
            "realtime.personaplex",
            "PersonaPlexConfig",
        ),
        (
            "roomkit.providers.personaplex",
            "PersonaPlexConfig",
            "realtime.personaplex",
            "PersonaPlexConfig",
        ),
        (
            "roomkit.providers.personaplex.realtime",
            "PersonaPlexRealtimeProvider",
            "realtime.personaplex",
            "PersonaPlexRealtimeProvider",
        ),
        (
            "roomkit.providers.personaplex",
            "PersonaPlexRealtimeProvider",
            "realtime.personaplex",
            "PersonaPlexRealtimeProvider",
        ),
        ("roomkit.providers.anam.config", "AnamConfig", "anam", "AnamConfig"),
        ("roomkit.providers.anam", "AnamConfig", "anam", "AnamConfig"),
        ("roomkit.providers.anam.avatar", "AnamAvatarProvider", "anam", "AnamAvatarProvider"),
        ("roomkit.providers.anam", "AnamAvatarProvider", "anam", "AnamAvatarProvider"),
        (
            "roomkit.providers.anam.realtime",
            "AnamRealtimeProvider",
            "anam",
            "AnamRealtimeProvider",
        ),
        ("roomkit.providers.anam", "AnamRealtimeProvider", "anam", "AnamRealtimeProvider"),
        (
            "roomkit.providers.deepgram",
            "DeepgramAgentConfig",
            "realtime.deepgram",
            "DeepgramAgentConfig",
        ),
        (
            "roomkit.providers.deepgram",
            "DeepgramAgentProvider",
            "realtime.deepgram",
            "DeepgramAgentProvider",
        ),
        (
            "roomkit.providers.elevenlabs",
            "ElevenLabsRealtimeConfig",
            "realtime.elevenlabs",
            "ElevenLabsRealtimeConfig",
        ),
        (
            "roomkit.providers.elevenlabs",
            "ElevenLabsRealtimeProvider",
            "realtime.elevenlabs",
            "ElevenLabsRealtimeProvider",
        ),
        (
            "roomkit.providers.gemini",
            "GeminiLiveProvider",
            "realtime.gemini",
            "GeminiLiveProvider",
        ),
        (
            "roomkit.providers.openai",
            "OpenAIRealtimeProvider",
            "realtime.openai",
            "OpenAIRealtimeProvider",
        ),
        (
            "roomkit.providers.openai",
            "OpenAILiveProvider",
            "realtime.openai_live",
            "OpenAILiveProvider",
        ),
        ("roomkit.providers.openai", "HostedReasoning", "realtime.openai_live", "HostedReasoning"),
        (
            "roomkit.providers.openai",
            "IntegratorReasoning",
            "realtime.openai_live",
            "IntegratorReasoning",
        ),
        (
            "roomkit.providers.openai",
            "LiveDelegationPolicy",
            "realtime.openai_live",
            "LiveDelegationPolicy",
        ),
        ("roomkit.providers.xai", "XAIRealtimeProvider", "realtime.xai", "XAIRealtimeProvider"),
        ("roomkit.providers.xai", "XAIRealtimeConfig", "realtime.xai", "XAIRealtimeConfig"),
        ("roomkit.voice.realtime", "QwenLiveProvider", "realtime.qwen", "QwenLiveProvider"),
        ("roomkit.voice.realtime", "QwenLiveConfig", "realtime.qwen", "QwenLiveConfig"),
        ("roomkit", "OpenAIClassifier", "classifiers.openai", "OpenAIClassifier"),
        ("roomkit.voice.tts", "Qwen3TTSConfig", "tts.qwen3", "Qwen3TTSConfig"),
        ("roomkit.voice.tts", "Qwen3TTSProvider", "tts.qwen3", "Qwen3TTSProvider"),
        ("roomkit.voice.tts", "Qwen3VoiceCloneConfig", "tts.qwen3", "VoiceCloneConfig"),
        ("roomkit.voice.tts.qwen3", "Qwen3TTSConfig", "tts.qwen3", "Qwen3TTSConfig"),
        ("roomkit.voice.tts.qwen3", "Qwen3TTSProvider", "tts.qwen3", "Qwen3TTSProvider"),
        ("roomkit.voice.tts.qwen3", "VoiceCloneConfig", "tts.qwen3", "VoiceCloneConfig"),
        ("roomkit.voice.tts", "VUI_TAGS", "tts.vui", "VUI_TAGS"),
        ("roomkit.voice.tts", "VuiTTSConfig", "tts.vui", "VuiTTSConfig"),
        ("roomkit.voice.tts", "VuiTTSProvider", "tts.vui", "VuiTTSProvider"),
        ("roomkit.voice.tts", "VuiVoice", "tts.vui", "VuiVoice"),
        ("roomkit.voice.tts.vui", "VUI_TAGS", "tts.vui", "VUI_TAGS"),
        ("roomkit.voice.tts.vui", "VuiTTSConfig", "tts.vui", "VuiTTSConfig"),
        ("roomkit.voice.tts.vui", "VuiTTSProvider", "tts.vui", "VuiTTSProvider"),
        ("roomkit.voice.tts.vui", "VuiVoice", "tts.vui", "VuiVoice"),
        ("roomkit.voice.tts", "NeuTTSConfig", "tts.neutts", "NeuTTSConfig"),
        ("roomkit.voice.tts", "NeuTTSProvider", "tts.neutts", "NeuTTSProvider"),
        ("roomkit.voice.tts.neutts", "NeuTTSConfig", "tts.neutts", "NeuTTSConfig"),
        ("roomkit.voice.tts.neutts", "NeuTTSProvider", "tts.neutts", "NeuTTSProvider"),
        ("roomkit.voice.tts", "AzureSpeechTTSConfig", "tts.azure_speech", "AzureSpeechTTSConfig"),
        (
            "roomkit.voice.tts",
            "AzureSpeechTTSProvider",
            "tts.azure_speech",
            "AzureSpeechTTSProvider",
        ),
        (
            "roomkit.voice.tts.azure_speech",
            "AzureSpeechTTSConfig",
            "tts.azure_speech",
            "AzureSpeechTTSConfig",
        ),
        (
            "roomkit.voice.tts.azure_speech",
            "AzureSpeechTTSProvider",
            "tts.azure_speech",
            "AzureSpeechTTSProvider",
        ),
        ("roomkit.voice.tts", "FluxionsTTSConfig", "tts.fluxions", "FluxionsTTSConfig"),
        ("roomkit.voice.tts", "FluxionsTTSProvider", "tts.fluxions", "FluxionsTTSProvider"),
        ("roomkit.voice.tts.fluxions", "FluxionsTTSConfig", "tts.fluxions", "FluxionsTTSConfig"),
        (
            "roomkit.voice.tts.fluxions",
            "FluxionsTTSProvider",
            "tts.fluxions",
            "FluxionsTTSProvider",
        ),
        ("roomkit.voice.tts", "VoxtralTTSConfig", "tts.voxtral", "VoxtralTTSConfig"),
        ("roomkit.voice.tts", "VoxtralTTSProvider", "tts.voxtral", "VoxtralTTSProvider"),
        ("roomkit.voice.tts.voxtral", "VoxtralTTSConfig", "tts.voxtral", "VoxtralTTSConfig"),
        ("roomkit.voice.tts.voxtral", "VoxtralTTSProvider", "tts.voxtral", "VoxtralTTSProvider"),
        ("roomkit.voice.tts", "RimeTTSConfig", "tts.rime", "RimeTTSConfig"),
        ("roomkit.voice.tts", "RimeTTSProvider", "tts.rime", "RimeTTSProvider"),
        ("roomkit.voice.tts.rime", "RimeTTSConfig", "tts.rime", "RimeTTSConfig"),
        ("roomkit.voice.tts.rime", "RimeTTSProvider", "tts.rime", "RimeTTSProvider"),
        ("roomkit.voice.tts", "GrokTTSConfig", "tts.grok", "GrokTTSConfig"),
        ("roomkit.voice.tts", "GrokTTSProvider", "tts.grok", "GrokTTSProvider"),
        ("roomkit.voice.tts.grok", "GrokTTSConfig", "tts.grok", "GrokTTSConfig"),
        ("roomkit.voice.tts.grok", "GrokTTSProvider", "tts.grok", "GrokTTSProvider"),
        ("roomkit.voice.tts", "PocketTTSConfig", "tts.pocket", "PocketTTSConfig"),
        ("roomkit.voice.tts", "PocketTTSProvider", "tts.pocket", "PocketTTSProvider"),
        ("roomkit.voice.tts.pocket", "PocketTTSConfig", "tts.pocket", "PocketTTSConfig"),
        ("roomkit.voice.tts.pocket", "PocketTTSProvider", "tts.pocket", "PocketTTSProvider"),
        ("roomkit.voice.tts", "SherpaOnnxTTSConfig", "tts.sherpa_onnx", "SherpaOnnxTTSConfig"),
        ("roomkit.voice.tts", "SherpaOnnxTTSProvider", "tts.sherpa_onnx", "SherpaOnnxTTSProvider"),
        (
            "roomkit.voice.tts.sherpa_onnx",
            "SherpaOnnxTTSConfig",
            "tts.sherpa_onnx",
            "SherpaOnnxTTSConfig",
        ),
        (
            "roomkit.voice.tts.sherpa_onnx",
            "SherpaOnnxTTSProvider",
            "tts.sherpa_onnx",
            "SherpaOnnxTTSProvider",
        ),
        ("roomkit.voice.tts", "ElevenLabsConfig", "tts.elevenlabs", "ElevenLabsConfig"),
        ("roomkit.voice.tts", "ElevenLabsTTSProvider", "tts.elevenlabs", "ElevenLabsTTSProvider"),
        ("roomkit.voice.tts.elevenlabs", "ElevenLabsConfig", "tts.elevenlabs", "ElevenLabsConfig"),
        (
            "roomkit.voice.tts.elevenlabs",
            "ElevenLabsTTSProvider",
            "tts.elevenlabs",
            "ElevenLabsTTSProvider",
        ),
        ("roomkit.voice.tts", "GradiumTTSConfig", "tts.gradium", "GradiumTTSConfig"),
        ("roomkit.voice.tts", "GradiumTTSProvider", "tts.gradium", "GradiumTTSProvider"),
        ("roomkit.voice.tts", "GradiumDialogueEvent", "tts.gradium", "GradiumDialogueEvent"),
        ("roomkit.voice.tts.gradium", "GradiumTTSConfig", "tts.gradium", "GradiumTTSConfig"),
        ("roomkit.voice.tts.gradium", "GradiumTTSProvider", "tts.gradium", "GradiumTTSProvider"),
        (
            "roomkit.voice.tts.gradium",
            "GradiumDialogueEvent",
            "tts.gradium",
            "GradiumDialogueEvent",
        ),
        ("roomkit.voice.tts", "FishAudioTTSConfig", "tts.fish_audio", "FishAudioTTSConfig"),
        ("roomkit.voice.tts", "FishAudioTTSProvider", "tts.fish_audio", "FishAudioTTSProvider"),
        (
            "roomkit.voice.tts.fish_audio",
            "FishAudioTTSConfig",
            "tts.fish_audio",
            "FishAudioTTSConfig",
        ),
        (
            "roomkit.voice.tts.fish_audio",
            "FishAudioTTSProvider",
            "tts.fish_audio",
            "FishAudioTTSProvider",
        ),
        ("roomkit.voice.tts", "GeminiTTSConfig", "tts.gemini", "GeminiTTSConfig"),
        ("roomkit.voice.tts", "GeminiTTSProvider", "tts.gemini", "GeminiTTSProvider"),
        ("roomkit.voice.tts.gemini", "GeminiTTSConfig", "tts.gemini", "GeminiTTSConfig"),
        ("roomkit.voice.tts.gemini", "GeminiTTSProvider", "tts.gemini", "GeminiTTSProvider"),
        (
            "roomkit.voice.tts",
            "GeminiVoiceLibraryConfig",
            "tts.gemini_library",
            "GeminiVoiceLibraryConfig",
        ),
        ("roomkit.voice.tts", "GeminiVoiceLibrary", "tts.gemini_library", "GeminiVoiceLibrary"),
        ("roomkit.voice.tts", "CONSENT_STATEMENTS", "tts.gemini_library", "CONSENT_STATEMENTS"),
        (
            "roomkit.voice.tts.gemini_library",
            "GeminiVoiceLibraryConfig",
            "tts.gemini_library",
            "GeminiVoiceLibraryConfig",
        ),
        (
            "roomkit.voice.tts.gemini_library",
            "GeminiVoiceLibrary",
            "tts.gemini_library",
            "GeminiVoiceLibrary",
        ),
        (
            "roomkit.voice.tts.gemini_library",
            "CONSENT_STATEMENTS",
            "tts.gemini_library",
            "CONSENT_STATEMENTS",
        ),
        ("roomkit.voice.tts", "PhononTTSConfig", "tts.phonon", "PhononTTSConfig"),
        ("roomkit.voice.tts", "PhononTTSProvider", "tts.phonon", "PhononTTSProvider"),
        ("roomkit.voice.tts.phonon", "PhononTTSConfig", "tts.phonon", "PhononTTSConfig"),
        ("roomkit.voice.tts.phonon", "PhononTTSProvider", "tts.phonon", "PhononTTSProvider"),
        ("roomkit.voice.stt", "GeminiSTTConfig", "stt.gemini", "GeminiSTTConfig"),
        ("roomkit.voice.stt", "GeminiSTTProvider", "stt.gemini", "GeminiSTTProvider"),
        ("roomkit.voice.stt", "GeminiTranscribeConfig", "stt.gemini", "GeminiTranscribeConfig"),
        (
            "roomkit.voice.stt",
            "GeminiTranscribeProvider",
            "stt.gemini",
            "GeminiTranscribeProvider",
        ),
        ("roomkit.voice.stt", "GeminiTranscript", "stt.gemini", "GeminiTranscript"),
        ("roomkit.voice.stt", "GeminiTranscriptSegment", "stt.gemini", "GeminiTranscriptSegment"),
        ("roomkit.voice.stt", "GeminiTranscriptWord", "stt.gemini", "GeminiTranscriptWord"),
        ("roomkit.voice.stt.gemini", "GeminiSTTConfig", "stt.gemini", "GeminiSTTConfig"),
        ("roomkit.voice.stt.gemini", "GeminiSTTProvider", "stt.gemini", "GeminiSTTProvider"),
        ("roomkit.voice.stt.gemini", "Transcript", "stt.gemini", "GeminiTranscript"),
        ("roomkit.voice.stt.gemini", "TranscriptSegment", "stt.gemini", "GeminiTranscriptSegment"),
        ("roomkit.voice.stt.gemini", "TranscriptWord", "stt.gemini", "GeminiTranscriptWord"),
        (
            "roomkit.voice.stt.gemini_transcribe",
            "GeminiTranscribeConfig",
            "stt.gemini",
            "GeminiTranscribeConfig",
        ),
        (
            "roomkit.voice.stt.gemini_transcribe",
            "GeminiTranscribeProvider",
            "stt.gemini",
            "GeminiTranscribeProvider",
        ),
        ("roomkit.voice.stt.gemini_transcript", "Transcript", "stt.gemini", "GeminiTranscript"),
        (
            "roomkit.voice.stt.gemini_transcript",
            "TranscriptSegment",
            "stt.gemini",
            "GeminiTranscriptSegment",
        ),
        (
            "roomkit.voice.stt.gemini_transcript",
            "TranscriptWord",
            "stt.gemini",
            "GeminiTranscriptWord",
        ),
        ("roomkit.voice.stt", "AzureMAISTTConfig", "stt.azure_mai", "AzureMAISTTConfig"),
        ("roomkit.voice.stt", "AzureMAISTTProvider", "stt.azure_mai", "AzureMAISTTProvider"),
        ("roomkit.voice.stt", "AzureMAISTTError", "stt", "STTError"),
        ("roomkit.voice.stt.azure_mai", "AzureMAISTTConfig", "stt.azure_mai", "AzureMAISTTConfig"),
        (
            "roomkit.voice.stt.azure_mai",
            "AzureMAISTTProvider",
            "stt.azure_mai",
            "AzureMAISTTProvider",
        ),
        ("roomkit.voice.stt.azure_mai", "AzureMAISTTError", "stt", "STTError"),
        ("roomkit.voice.stt.azure_mai_protocol", "AzureMAISTTError", "stt", "STTError"),
        ("roomkit.voice.stt", "RimeSTTConfig", "stt.rime", "RimeSTTConfig"),
        ("roomkit.voice.stt", "RimeSTTProvider", "stt.rime", "RimeSTTProvider"),
        ("roomkit.voice.stt", "RimeSTTError", "stt", "STTError"),
        ("roomkit.voice.stt.rime", "RimeSTTConfig", "stt.rime", "RimeSTTConfig"),
        ("roomkit.voice.stt.rime", "RimeSTTProvider", "stt.rime", "RimeSTTProvider"),
        ("roomkit.voice.stt.rime", "RimeSTTError", "stt", "STTError"),
        ("roomkit.voice.stt", "VoxtralSTTConfig", "stt.voxtral", "VoxtralSTTConfig"),
        ("roomkit.voice.stt", "VoxtralSTTProvider", "stt.voxtral", "VoxtralSTTProvider"),
        ("roomkit.voice.stt", "VoxtralTurnDetection", "stt.voxtral", "VoxtralTurnDetection"),
        ("roomkit.voice.stt", "VoxtralSTTError", "stt", "STTError"),
        ("roomkit.voice.stt.voxtral", "VoxtralSTTConfig", "stt.voxtral", "VoxtralSTTConfig"),
        ("roomkit.voice.stt.voxtral", "VoxtralSTTProvider", "stt.voxtral", "VoxtralSTTProvider"),
        (
            "roomkit.voice.stt.voxtral",
            "VoxtralTurnDetection",
            "stt.voxtral",
            "VoxtralTurnDetection",
        ),
        ("roomkit.voice.stt.voxtral", "VoxtralSTTError", "stt", "STTError"),
        (
            "roomkit.voice.stt.voxtral_config",
            "VoxtralSTTConfig",
            "stt.voxtral",
            "VoxtralSTTConfig",
        ),
        (
            "roomkit.voice.stt.voxtral_config",
            "VoxtralTurnDetection",
            "stt.voxtral",
            "VoxtralTurnDetection",
        ),
        ("roomkit.voice.stt.voxtral_protocol", "VoxtralSTTError", "stt", "STTError"),
        ("roomkit.voice.stt", "GradiumSTTConfig", "stt.gradium", "GradiumSTTConfig"),
        ("roomkit.voice.stt", "GradiumSTTProvider", "stt.gradium", "GradiumSTTProvider"),
        ("roomkit.voice.stt", "Qwen3ASRConfig", "stt.sherpa_onnx", "SherpaOnnxSTTConfig"),
        ("roomkit.voice.stt", "Qwen3ASRProvider", "stt.sherpa_onnx", "SherpaOnnxSTTProvider"),
        ("roomkit.voice.stt.qwen3", "Qwen3ASRConfig", "stt.sherpa_onnx", "SherpaOnnxSTTConfig"),
        (
            "roomkit.voice.stt.qwen3",
            "Qwen3ASRProvider",
            "stt.sherpa_onnx",
            "SherpaOnnxSTTProvider",
        ),
        ("roomkit.voice.stt", "SherpaOnnxSTTConfig", "stt.sherpa_onnx", "SherpaOnnxSTTConfig"),
        ("roomkit.voice.stt", "SherpaOnnxSTTProvider", "stt.sherpa_onnx", "SherpaOnnxSTTProvider"),
        ("roomkit.voice.stt.gradium", "GradiumSTTConfig", "stt.gradium", "GradiumSTTConfig"),
        ("roomkit.voice.stt.gradium", "GradiumSTTProvider", "stt.gradium", "GradiumSTTProvider"),
        (
            "roomkit.voice.stt.sherpa_onnx",
            "SherpaOnnxSTTConfig",
            "stt.sherpa_onnx",
            "SherpaOnnxSTTConfig",
        ),
        (
            "roomkit.voice.stt.sherpa_onnx",
            "SherpaOnnxSTTProvider",
            "stt.sherpa_onnx",
            "SherpaOnnxSTTProvider",
        ),
        ("roomkit.voice.stt", "DeepgramConfig", "stt.deepgram", "DeepgramSTTConfig"),
        ("roomkit.voice.stt", "DeepgramSTTProvider", "stt.deepgram", "DeepgramSTTProvider"),
        ("roomkit.voice.stt.deepgram", "DeepgramConfig", "stt.deepgram", "DeepgramSTTConfig"),
        (
            "roomkit.voice.stt.deepgram",
            "DeepgramSTTProvider",
            "stt.deepgram",
            "DeepgramSTTProvider",
        ),
        ("roomkit.voice.stt", "MetaSTTConfig", "stt.meta", "MetaSttConfig"),
        ("roomkit.voice.stt", "MetaSTTProvider", "stt.meta", "MetaSttProvider"),
        ("roomkit.voice.stt", "MetaSTTError", "stt", "STTError"),
        ("roomkit.voice.stt.meta", "MetaSTTConfig", "stt.meta", "MetaSttConfig"),
        ("roomkit.voice.stt.meta", "MetaSTTProvider", "stt.meta", "MetaSttProvider"),
        ("roomkit.voice.stt.meta", "MetaSTTError", "stt", "STTError"),
        ("roomkit.voice.stt.meta_protocol", "MetaSTTError", "stt", "STTError"),
        ("roomkit", "SQLiteStore", "store", "SQLiteStore"),
        ("roomkit", "SQLiteSchemaError", "store", "SQLiteSchemaError"),
        ("roomkit.store", "SQLiteStore", "store", "SQLiteStore"),
        ("roomkit.store", "SQLiteSchemaError", "store", "SQLiteSchemaError"),
        ("roomkit.store.sqlite", "SQLiteStore", "store", "SQLiteStore"),
        ("roomkit.store.sqlite", "SQLiteSchemaError", "store", "SQLiteSchemaError"),
        ("roomkit", "RedisTurnBackend", "turns", "RedisTurnBackend"),
        ("roomkit.turns", "RedisTurnBackend", "turns", "RedisTurnBackend"),
        ("roomkit.delivery", "RedisDeliveryBackend", "delivery", "RedisDeliveryBackend"),
        ("roomkit.orchestration", "RedisStatusBackend", "orchestration", "RedisStatusBackend"),
        ("roomkit.realtime", "RedisRealtimeBackend", "realtime", "RedisRealtimeBackend"),
        ("roomkit.knowledge", "PostgresKnowledgeSource", "knowledge", "PostgresKnowledgeSource"),
        ("roomkit.store", "PostgresAdvisoryLockManager", "store", "PostgresAdvisoryLockManager"),
        ("roomkit.store", "PostgresSchemaError", "store", "PostgresSchemaError"),
        ("roomkit.store", "PostgresStore", "store", "PostgresStore"),
        ("roomkit.telemetry", "OpenTelemetryProvider", "telemetry", "OpenTelemetryProvider"),
        ("roomkit.telemetry", "PyroscopeProfiler", "telemetry", "PyroscopeProfiler"),
        ("roomkit.providers.openai", "OpenAIAIProvider", "llm.openai", "OpenAI"),
        (
            "roomkit.providers.twilio",
            "TwilioWhatsAppProvider",
            "whatsapp.twilio",
            "TwilioWhatsApp",
        ),
        ("roomkit.providers.http", "parse_http_webhook", "http.webhook", "parse_http_webhook"),
        ("roomkit.video", "GeminiVisionProvider", "vision.gemini", "GeminiVision"),
    ],
)
def test_migrated_export_names_the_replacement(
    package: str, old: str, module: str, new: str
) -> None:
    source = importlib.import_module(package)
    with pytest.warns(FutureWarning) as caught:
        exported = getattr(source, old)
    assert len(caught) == 1
    assert f"from roomkit_providers.{module} import {new}" in str(caught[0].message)
    assert "will be removed" in str(caught[0].message)
    assert Path(caught[0].filename) == Path(__file__)
    if old == "VUI_TAGS":
        assert isinstance(exported, tuple)
    elif old == "CONSENT_STATEMENTS":
        assert set(exported) >= {"en-US", "fr-CA", "fr-FR"}
    else:
        assert callable(exported)
    message = str(caught[0].message)
    if module == "anam":
        assert "roomkit-providers[anam]>=0.23.0" in message
    if old == "PersonaPlexRealtimeProvider":
        assert "roomkit-providers>=0.23.0" in message
        assert "PersonaPlexConfig(server_url=...)" in message
    elif module.startswith("realtime.") and old.endswith("Provider"):
        config = old.removesuffix("Provider") + "Config"
        minimum = "0.22.0" if module in {"realtime.elevenlabs", "realtime.deepgram"} else "0.21.0"
        if module == "realtime.rime":
            minimum = "0.23.0"
        assert f"roomkit-providers>={minimum}" in message
        arguments = (
            "api_key=..., agent_id=..." if module == "realtime.elevenlabs" else "api_key=..."
        )
        assert f"{config}({arguments})" in message
    if old == "Qwen3ASRConfig":
        assert "qwen3-asr-0.6b-int8" in message
    if (
        module in {"teams", "video"}
        or module.startswith("tts.")
        or old.startswith(
            (
                "AzureMAISTT",
                "MetaSTT",
                "DeepgramSTT",
                "GradiumSTT",
                "Qwen3ASR",
                "RimeSTT",
                "Voxtral",
            )
        )
    ):
        assert exported is getattr(importlib.import_module(f"roomkit_providers.{module}"), new)
    elif old.startswith("SQLite"):
        from roomkit_providers import store

        assert exported is getattr(store, new)
    elif old.startswith("Redis"):
        assert exported.__module__.startswith("roomkit_providers._shared.")
        assert "client=" in message
    elif old.startswith("Postgres") and old != "PostgresSchemaError":
        assert exported.__module__.startswith("roomkit_providers._shared.")
        assert "pool=" in message


def test_from_import_warns_once_and_keeps_its_type() -> None:
    with pytest.warns(FutureWarning) as caught:
        from roomkit.providers.openai import OpenAIConfig
    from roomkit_providers.llm.openai import OpenAIConfig as NativeConfig

    from roomkit.providers.openai.config import OpenAIConfig as Definition

    assert len(caught) == 1
    assert OpenAIConfig is Definition is NativeConfig


def test_shared_interfaces_and_mocks_are_not_deprecated() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from roomkit.classifiers import Classifier, MockClassifier
        from roomkit.providers.whatsapp import MockWhatsAppProvider, WhatsAppProvider

    assert issubclass(MockClassifier, Classifier)
    assert issubclass(MockWhatsAppProvider, WhatsAppProvider)


@pytest.mark.skipif(importlib.util.find_spec("roomkit_providers") is None, reason="optional wheel")
def test_native_entry_points_do_not_issue_migration_warnings() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from roomkit_providers.llm.openai import OpenAI, OpenAIConfig
        from roomkit_providers.whatsapp.twilio import TwilioConfig, TwilioWhatsApp

    assert all(callable(t) for t in (OpenAI, OpenAIConfig, TwilioConfig, TwilioWhatsApp))


@pytest.mark.parametrize("operation", ["classifier", "webhook"])
def test_outdated_binding_names_the_upgrade(
    monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    providers = pytest.importorskip("roomkit_providers")
    from roomkit.classifiers import OpenAIClassifier
    from roomkit.providers.http import HTTPProviderConfig, WebhookHTTPProvider

    monkeypatch.setattr(providers, "__version__", "0.5.0")
    with pytest.raises(ImportError, match=r"roomkit-providers>=0\.6\.0.*0\.5\.0"):
        if operation == "classifier":
            OpenAIClassifier(client=object())
        else:
            WebhookHTTPProvider(HTTPProviderConfig(webhook_url="https://93.184.216.34/hook"))


def test_teams_store_names_the_upgrade_before_importing_the_provider() -> None:
    code = """
import roomkit_providers
roomkit_providers.__version__ = "0.32.0"
from roomkit.providers.teams import TeamsConfig

try:
    from roomkit.providers.teams import InMemoryConversationReferenceStore
except ImportError as exc:
    assert "roomkit-providers>=0.33.0" in str(exc)
    assert "0.32.0" in str(exc)
else:
    raise AssertionError("The old provider has no Teams store")
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_vllm_factory_keeps_resolvable_type_hints() -> None:
    from typing import get_type_hints

    with pytest.warns(FutureWarning):
        from roomkit.providers.vllm import VLLMConfig, create_vllm_provider

    assert get_type_hints(create_vllm_provider)["config"] is VLLMConfig


def test_telemetry_uses_the_installed_provider_classes() -> None:
    from roomkit_providers.telemetry import OpenTelemetryProvider, PyroscopeProfiler

    telemetry = importlib.import_module("roomkit.telemetry")
    for provider in (OpenTelemetryProvider, PyroscopeProfiler):
        with pytest.warns(FutureWarning, match="roomkit_providers.telemetry") as caught:
            alias = getattr(telemetry, provider.__name__)
        assert len(caught) == 1
        assert alias is provider


def test_sqlite_is_required_only_when_requested() -> None:
    """A minimal installation keeps the in-memory store and explains the upgrade."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules["roomkit_providers"] = None
from roomkit import InMemoryStore, RoomKit
from roomkit.store import written
try:
    from roomkit import SQLiteStore
except ImportError as exc:
    assert "roomkit-providers>=0.7.0" in str(exc), exc
    assert "0.126.0" in str(exc), exc
else:
    raise AssertionError("loaded SQLite without the native package")
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("installed", [False, True])
def test_meta_stt_explains_missing_or_old_native_package(installed: bool) -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from types import ModuleType
if sys.argv[1] == "True":
    sys.modules["roomkit_providers.stt"] = ModuleType("roomkit_providers.stt")
else:
    sys.modules["roomkit_providers"] = None
from roomkit.voice.stt import MockSTTProvider
try:
    from roomkit.voice.stt import MetaSTTConfig
except ImportError as exc:
    assert "roomkit-providers>=0.8.0" in str(exc), exc
else:
    raise AssertionError("loaded Meta without the required native package")
""",
            str(installed),
        ],
        check=True,
    )


@pytest.mark.parametrize("installed", [False, True])
def test_deepgram_stt_requires_native_nova_options(installed: bool) -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from types import ModuleType

if sys.argv[1] == "True":
    old = ModuleType("roomkit_providers.stt.deepgram")
    old.DeepgramSTTConfig = type("DeepgramSTTConfig", (), {"model_fields": {"model": None}})
    old.DeepgramSTTProvider = object
    sys.modules[old.__name__] = old
else:
    sys.modules["roomkit_providers"] = None
from roomkit.voice.stt import MockSTTProvider
try:
    from roomkit.voice.stt import DeepgramConfig
except ImportError as exc:
    assert "roomkit-providers>=0.9.0" in str(exc), exc
else:
    raise AssertionError("loaded Deepgram without native Nova support")
""",
            str(installed),
        ],
        check=True,
    )


@pytest.mark.parametrize(
    ("module", "vendor", "version"),
    [
        ("azure_mai", "AzureMAI", "0.12.0"),
        ("rime", "Rime", "0.12.0"),
        ("voxtral", "Voxtral", "0.12.0"),
        ("gradium", "Gradium", "0.10.0"),
        ("sherpa_onnx", "SherpaOnnx", "0.11.0"),
    ],
)
@pytest.mark.parametrize("missing_package", [True, False])
def test_native_recognizer_is_required_only_on_use(
    module: str, vendor: str, version: str, missing_package: bool
) -> None:
    missing = "roomkit_providers" if missing_package else f"roomkit_providers.stt.{module}"
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
missing, vendor, version = sys.argv[1:]
sys.modules[missing] = None
from roomkit.voice import stt, tts
from roomkit.voice.stt import MockSTTProvider
assert tts.MockTTSProvider
if missing != "roomkit_providers":
    getattr(tts, "AzureSpeechTTSConfig" if vendor == "AzureMAI" else f"{vendor}TTSConfig")
try:
    getattr(stt, f"{vendor}STTProvider")
except ImportError as exc:
    assert f"roomkit-providers>={version}" in str(exc), exc
else:
    raise AssertionError(f"loaded {vendor} STT without the native recognizer")
""",
            missing,
            vendor,
            version,
        ],
        check=True,
    )


@pytest.mark.parametrize(
    ("vendor", "name"), [("azure_speech", "AzureSpeechTTSError"), ("voxtral", "VoxtralTTSError")]
)
def test_speech_failure_aliases(vendor: str, name: str) -> None:
    from roomkit.providers.ai import ProviderError

    for path in ("roomkit.voice.tts", f"roomkit.voice.tts.{vendor}"):
        with pytest.warns(FutureWarning, match="from roomkit.providers.ai import ProviderError"):
            assert getattr(importlib.import_module(path), name) is ProviderError


@pytest.mark.parametrize("vendor", ["deepgram", "elevenlabs"])
@pytest.mark.parametrize("installed", [False, True])
def test_voice_agents_explain_missing_or_old_package(vendor: str, installed: bool) -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib
import sys
from types import ModuleType

if sys.argv[2] == "True":
    name = "roomkit_providers.realtime._compat"
    sys.modules[name] = ModuleType(name)
    sys.modules[name].__path__ = []
else:
    sys.modules["roomkit_providers"] = None
from roomkit.voice.realtime import MockRealtimeProvider
try:
    importlib.import_module("roomkit.providers." + sys.argv[1])
except ImportError as exc:
    assert "roomkit-providers>=0.22.0" in str(exc), exc
else:
    raise AssertionError("loaded a hosted agent without its provider package")
""",
            vendor,
            str(installed),
        ],
        check=True,
    )


@pytest.mark.parametrize("installed", [False, True])
def test_video_stages_load_only_when_requested(installed: bool) -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from types import ModuleType
from unittest.mock import Mock
if sys.argv[1] == "True":
    sys.modules["roomkit_providers.video"] = ModuleType("roomkit_providers.video")
else:
    sys.modules["roomkit_providers"] = None

from roomkit import MockFaceTouchFilter
from roomkit.video.avatar import AvatarProvider, MockAvatarProvider
assert isinstance(MockAvatarProvider(), AvatarProvider)
for name, extra in [
    ("WebSocketAvatarProvider", "websocket-avatar"),
    ("WebSocketVideoBackend", "websocket-video"),
    ("MuseTalkAvatarProvider", "musetalk"),
]:
    try:
        path = "backends" if name.endswith("Backend") else "avatar"
        __import__("roomkit.video." + path, fromlist=[name])
    except ImportError as exc:
        assert f"roomkit-providers[{extra}]>=0.27.0" in str(exc), exc
    else:
        raise AssertionError(f"loaded {name} without the updated provider")
from roomkit.video.pipeline import VideoPipelineConfig
from roomkit.video.pipeline.overlay import MockOverlayRenderer, OverlayFilter, SubtitleManager

layer = OverlayFilter([MockOverlayRenderer()])
captions = SubtitleManager(Mock(), overlay_filter=layer)
captions.set_text("Hello")
VideoPipelineConfig(filters=[MockFaceTouchFilter(), layer])

for package, name, extra in [
    ("roomkit", "FaceTouchFilter", "[mediapipe]"),
    ("roomkit.video.pipeline", "YOLODetectorFilter", "[yolo]"),
    ("roomkit.video.pipeline", "CensorVideoFilter", ""),
    ("roomkit.video.pipeline.overlay", "subtitle_overlay", "[local-video]"),
]:
    try:
        __import__(package, fromlist=[name])
    except ImportError as exc:
        assert f"roomkit-providers{extra}>=0.26.0" in str(exc), exc
    else:
        raise AssertionError(f"loaded {name} without the updated provider")
""",
            str(installed),
        ],
        check=True,
    )


@pytest.mark.parametrize("installed", [False, True])
def test_streaming_adapters_load_only_when_requested(installed: bool) -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from types import ModuleType
if sys.argv[1] == "True":
    for module in ("conference", "sources", "voice"):
        name = "roomkit_providers." + module
        sys.modules[name] = ModuleType(name)
else:
    sys.modules["roomkit_providers"] = None

from roomkit.conference import MockConferenceBackend
from roomkit.sources import BaseSourceProvider
from roomkit.voice import VoiceSession

for module, name, extra in [
    ("roomkit", "LiveKitConferenceBackend", "[livekit]"),
    ("roomkit.conference", "LiveKitConfig", "[livekit]"),
    ("roomkit.sources", "SSESource", ""),
    ("roomkit.sources", "WebSocketSource", "[websocket]"),
    ("roomkit.voice.realtime", "WebSocketRealtimeTransport", "[websocket]"),
]:
    try:
        __import__(module, fromlist=[name])
    except ImportError as exc:
        assert f"roomkit-providers{extra}>=0.28.0" in str(exc), exc
    else:
        raise AssertionError(f"loaded {name} without the updated provider")
""",
            str(installed),
        ],
        check=True,
    )


@pytest.mark.parametrize("older_wheel", [False, True])
def test_classic_cli_needs_no_rendering_package(older_wheel: bool) -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from types import ModuleType
if sys.argv[1] == "True":
    old = ModuleType("roomkit_providers")
    old.__path__ = []
    sys.modules["roomkit_providers"] = old
else:
    sys.modules["roomkit_providers"] = None

from roomkit import CLIChannel, DiscussionConsole
from roomkit.console import AgentCard

CLIChannel("plain")
assert "roomkit_providers.console" not in sys.modules
for load in [
    lambda: CLIChannel("shell", console=True),
    lambda: CLIChannel("md", markdown=True),
    lambda: getattr(__import__("roomkit.console", fromlist=["RoomKitConsole"]), "RoomKitConsole"),
]:
    try:
        load()
    except ImportError as exc:
        assert "roomkit-providers[console]>=0.29.0" in str(exc), exc
    else:
        raise AssertionError("terminal renderer loaded without the updated provider")
""",
            str(older_wheel),
        ],
        check=True,
    )
