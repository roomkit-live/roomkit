"""RoomKit — A wake phrase you type, recognized on this machine, opens a call.

No model is trained and nothing is recorded: write any French phrase of two
words or more and say it. The microphone belongs to a ``LocalMicSource``, which
keeps the last seconds in memory. ``WakeWordListener`` listens to it between two
calls, and the session replays the audio from the phrase on, so "Salut Marcel,
quelle heure est-il ?" in one breath is answered at once.

Until the phrase is heard, no audio leaves the computer. The detector uses about
6 % of one core.

Requirements:
    pip install roomkit[realtime-gemini,local-audio,sherpa-onnx]
    python -m roomkit.local_models download zipformer-fr-kroko-2025-08-06
    (the weights are for noncommercial use)

Run with:
    GEMINI_API_KEY=... uv run python examples/wake_word.py

Environment variables:
    GEMINI_API_KEY      (required) Gemini API key
    GEMINI_MODEL        Model name (default: gemini-3.8-live)
    GEMINI_VOICE        Voice preset (default: Aoede)
    WAKE_PHRASES        Phrases to listen for, separated by commas
                        (default: salut marcel)
    MAX_DISTANCE        Accepted difference in sound, from 0 to 1. Raise it if
                        the phrase is missed (default: 0.125)

Say goodbye, or nothing for 20 seconds, to hang up and listen for the phrase
again. Press Ctrl+C to stop.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from shared import require_env, run_until_stopped, setup_logging

from roomkit import RealtimeVoiceChannel, RoomKit
from roomkit.providers.gemini import GeminiLiveProvider
from roomkit.voice import (
    LocalMicSource,
    SessionEnding,
    SherpaOnnxWakeWordConfig,
    SherpaOnnxWakeWordDetector,
    WakeWordListener,
)
from roomkit.voice.backends import LocalAudioBackend

logger = setup_logging("wake_word")

ROOM = "wake-word-demo"
SAMPLE_RATE = 24000  # Gemini speaks at 24 kHz; one rate for the whole chain

HANG_UP = {
    "name": "hang_up",
    "description": "End the call. Use it when the user says goodbye or needs nothing more.",
    "parameters": {"type": "object", "properties": {}},
}


async def main() -> None:
    api_key = require_env("GEMINI_API_KEY")["GEMINI_API_KEY"]

    # --- What recognizes the phrase, on this machine ------------------------
    phrases = os.environ.get("WAKE_PHRASES", "salut marcel").split(",")
    detector = SherpaOnnxWakeWordDetector.kroko_fr(
        phrases,
        SherpaOnnxWakeWordConfig(max_distance=float(os.environ.get("MAX_DISTANCE", "0.125"))),
    )

    # --- The microphone, shared by the listener and the calls ---------------
    mic = LocalMicSource(sample_rate=SAMPLE_RATE)
    mic.start()
    listener = WakeWordListener(mic, detector)

    kit = RoomKit()
    over = asyncio.Event()

    async def handle_tool(name: str, arguments: dict) -> str:
        for session in channel.get_room_sessions(ROOM):
            await channel.hang_up(session)
        return "The call ends once you have said goodbye, in a few words."

    @kit.on("voice_session_ended")
    async def on_ended(event) -> None:  # noqa: ANN001
        logger.info("Call over: %s", event.data.get("reason", "the connection closed"))
        over.set()

    channel = RealtimeVoiceChannel(
        "voice",
        provider=GeminiLiveProvider(
            api_key=api_key, model=os.environ.get("GEMINI_MODEL", "gemini-3.8-live")
        ),
        transport=LocalAudioBackend(
            source=mic, output_sample_rate=SAMPLE_RATE, mute_mic_during_playback=True
        ),
        system_prompt=(
            "Tu es un assistant vocal. L'appel commence par la phrase qui te réveille : "
            "n'en parle pas, réponds à la demande qui la suit, ou dis « oui ? » s'il n'y en a "
            "pas. Réponds en une ou deux phrases. Quand la personne dit au revoir, appelle "
            "hang_up."
        ),
        voice=os.environ.get("GEMINI_VOICE", "Aoede"),
        input_sample_rate=SAMPLE_RATE,
        tools=[HANG_UP],
        tool_handler=handle_tool,
        # A song or a television is heard too: it does not hold the call open.
        session_ending=SessionEnding(
            silence_seconds=20, unanswered_seconds=40, max_duration_seconds=900
        ),
    )
    kit.register_channel(channel)
    await kit.create_room(room_id=ROOM)
    await kit.attach_channel(ROOM, "voice")

    async def answer_calls() -> None:
        while True:
            logger.info("Listening for: %s", ", ".join(phrases))
            wake = await listener.listen()
            logger.info("Heard %r (confidence %.2f)", wake.phrase, wake.confidence or 0)

            over.clear()
            await channel.start_session(
                ROOM, "local-user", connection=None, metadata=wake.session_metadata()
            )
            await over.wait()

    calls = asyncio.create_task(answer_calls())

    def stopped(task: asyncio.Task[None]) -> None:
        if not task.cancelled() and (error := task.exception()):
            logger.error("No longer listening: %s", error)

    calls.add_done_callback(stopped)

    async def cleanup() -> None:
        calls.cancel()
        for session in channel.get_room_sessions(ROOM):
            await channel.end_session(session)
        mic.stop()  # the source's lifecycle is ours, not the backend's
        detector.close()

    await run_until_stopped(kit, cleanup=cleanup)


if __name__ == "__main__":
    asyncio.run(main())
