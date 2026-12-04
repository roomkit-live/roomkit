"""Anam avatar provider — lip-sync via Anam's audio passthrough mode.

Implements the :class:`AvatarProvider` ABC so Anam can be used as a
drop-in replacement for local avatar providers (MuseTalk, etc.) in
:class:`AudioVideoChannel` and :class:`RealtimeAVBridge`.

Anam renders a photorealistic lip-synced avatar in the cloud.  You
feed TTS audio via ``feed_audio()``, and video frames arrive
asynchronously via the internal consume loop.  Unlike local providers,
``feed_audio()`` does not return frames synchronously — instead,
frames are delivered to ``on_video`` callbacks.

Architecture::

    TTS audio → feed_audio(pcm) → Anam Cloud (passthrough)
                                       ↓
                                  face animation
                                       ↓
                             video frames → on_video callbacks

Requirements:
    pip install roomkit[anam]
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable, Coroutine
from typing import Any

from roomkit.core.task_utils import cancel_and_wait, log_task_exception
from roomkit.providers._url_refusal import masking_url_refusal_async
from roomkit.providers.anam.config import AnamConfig
from roomkit.video.avatar.base import AvatarProvider

logger = logging.getLogger("roomkit.providers.anam.avatar")

# Lazy-loaded optional deps
_anam_mod: Any = None


def _ensure_deps() -> None:
    global _anam_mod
    if _anam_mod is None:
        try:
            import anam

            _anam_mod = anam
        except ImportError as exc:
            msg = "anam SDK is required. Install with: pip install anam"
            raise ImportError(msg) from exc


class AnamAvatarProvider(AvatarProvider):
    """Cloud-based avatar using Anam's audio passthrough mode.

    Feed TTS audio via :meth:`feed_audio`, receive lip-synced video
    frames via :meth:`on_video` callbacks.  Implements
    :class:`AvatarProvider` for integration with
    :class:`AudioVideoChannel` and :class:`RealtimeAVBridge`.

    Unlike local avatar providers (MuseTalk), ``feed_audio()`` returns
    an empty list — video frames arrive asynchronously via callbacks
    because Anam processes audio in the cloud.

    Example::

        from roomkit.providers.anam import AnamAvatarProvider, AnamConfig

        avatar = AnamAvatarProvider(AnamConfig(
            api_key="...",
            avatar_id="...",
            enable_audio_passthrough=True,
        ))
        avatar.on_video(handle_video_frame)
        await avatar.start(b"")  # No reference image needed

        # Feed TTS audio (24kHz mono PCM recommended)
        avatar.feed_audio(pcm_chunk, sample_rate=24000)
        avatar.end_turn()  # Signal end of response

    Args:
        config: Anam configuration. ``enable_audio_passthrough``
            is forced to ``True`` regardless of config value.
        audio_sample_rate: Default sample rate for ``feed_audio``
            (default: 24000, recommended by Anam).
        audio_channels: Number of audio channels (default: 1).
        video_fps: Expected output frame rate (default: 25).
    """

    def __init__(
        self,
        config: AnamConfig,
        *,
        audio_sample_rate: int = 24000,
        audio_channels: int = 1,
        video_fps: int = 25,
    ) -> None:
        _ensure_deps()
        self._config = config
        self._audio_sample_rate = audio_sample_rate
        self._audio_channels = audio_channels
        self._video_fps = video_fps

        self._client: Any = None
        self._ctx: Any = None
        self._session: Any = None
        self._audio_stream: Any = None

        self._video_task: asyncio.Task[None] | None = None
        self._video_callbacks: list[Callable[..., Any]] = []
        self._started = False
        self._closed = False
        # start() and stop() one at a time: each awaits the session it opens
        # or closes, and a call between would open a second session or
        # leave one open.
        self._lifecycle = asyncio.Lock()
        # The loop start() ran on, which the session's SDK objects belong to:
        # audio fed from another thread is handed to it.
        self._home_loop: asyncio.AbstractEventLoop | None = None

    # -- AvatarProvider ABC implementation -------------------------------------

    @property
    def name(self) -> str:
        return "anam-cloud"

    @property
    def fps(self) -> int:
        return self._video_fps

    @property
    def is_started(self) -> bool:
        return self._started

    @property
    def is_async(self) -> bool:
        return True

    async def start(
        self,
        reference_image: bytes,
        *,
        width: int = 512,
        height: int = 512,
    ) -> None:
        """Connect to Anam in passthrough mode.

        The ``reference_image`` parameter is ignored — Anam uses the
        configured ``avatar_id`` for the face model. A call while started
        keeps the session: nothing it is given would change it. A call
        while another start() or a stop() runs waits for it to end.
        """
        async with self._lifecycle:
            await self._start()

    async def _start(self) -> None:
        if self._started:
            return
        _ensure_deps()
        self._home_loop = asyncio.get_running_loop()
        # A session a cancelled stop() left open is closed before another opens.
        await self._close_session()
        self._closed = False

        self._client = _anam_mod.AnamClient(
            api_key=self._config.api_key.get_secret_value(),
            persona_config=self._persona_config(),
        )

        self._ctx = self._client.connect()
        # The SDK opens its signalling WebSocket here, through websockets,
        # which reads a proxy from the environment.
        self._session = await asyncio.wait_for(
            masking_url_refusal_async(self._ctx.__aenter__),
            timeout=self._config.timeout,
        )

        self._audio_stream = self._session.create_agent_audio_input_stream(
            _anam_mod.AgentAudioInputConfig(
                sample_rate=self._audio_sample_rate,
                channels=self._audio_channels,
            )
        )

        self._video_task = asyncio.create_task(
            self._video_consume_loop(),
            name="anam_avatar_video",
        )
        self._started = True
        logger.info("Anam avatar started (passthrough, %dHz)", self._audio_sample_rate)

    def _persona_config(self) -> Any:
        """The SDK's persona configuration, in passthrough mode."""
        fields: dict[str, Any] = {"enable_audio_passthrough": True}
        for name in ("persona_id", "avatar_id", "avatar_model", "voice_id", "llm_id"):
            value = getattr(self._config, name)
            if value:
                fields[name] = value
        return _anam_mod.PersonaConfig(**fields)

    def feed_audio(
        self,
        pcm_data: bytes,
        sample_rate: int = 16000,
    ) -> list[Any]:
        """Feed a TTS audio chunk to Anam for lip-sync.

        Returns an empty list — video frames arrive asynchronously
        via :meth:`on_video` callbacks (cloud processing).

        Args:
            pcm_data: Raw PCM int16 LE audio bytes.
            sample_rate: Ignored (uses constructor's ``audio_sample_rate``).

        From any thread, as AudioVideoChannel's avatar worker feeds it: the
        send runs on the loop start() ran on. Nothing is sent once stop() has
        begun, even one cut short: its session is being closed.
        """
        self._send_to_session(lambda stream: stream.send_audio_chunk(pcm_data))
        return []

    def end_turn(self) -> None:
        """Signal end of a TTS response turn.

        Must be called when TTS finishes, otherwise the avatar
        freezes waiting for more audio. From any thread, as
        :meth:`feed_audio`.
        """
        self._send_to_session(lambda stream: stream.end_sequence())

    def flush(self) -> list[Any]:
        """Signal end of turn and return empty (frames arrive async)."""
        self.end_turn()
        return []

    async def stop(self) -> None:
        """Disconnect from Anam, once a start() under way has ended."""
        async with self._lifecycle:
            await self._stop()

    async def _stop(self) -> None:
        self._closed = True
        self._started = False
        await cancel_and_wait(self._video_task)
        await self._close_session()
        self._client = None
        logger.info("Anam avatar stopped")

    async def _close_session(self) -> None:
        """Close the SDK's connection, once: kept until its close has run, so
        that a close cancelled midway is done by the next start() or stop()
        rather than leaving the session open. A close that fails is logged,
        by its class alone (the SDK's words may carry the key), and the
        connection is dropped. The session and its audio input go with it."""
        ctx = self._ctx
        if ctx is None:
            return
        try:
            await ctx.__aexit__(None, None, None)
        except Exception as exc:
            logger.warning("Anam avatar: closing the session failed (%s)", type(exc).__name__)
        self._ctx = None
        self._session = None
        self._audio_stream = None

    # -- Audio hand-off --------------------------------------------------------

    def _send_to_session(self, send: Callable[[Any], Coroutine[Any, Any, Any]]) -> None:
        """Start *send* on the session's audio input, on the home loop. A
        caller on another thread hands it over, as pipeline callbacks go to
        their home loop (RMK-392): its thread runs no loop. The send is built
        on the loop, so a loop closed meanwhile leaves nothing unawaited."""
        loop = self._home_loop
        if not self._started or loop is None:
            return
        try:
            on_home_loop = asyncio.get_running_loop() is loop
        except RuntimeError:
            on_home_loop = False
        if on_home_loop:
            self._start_send(send)
            return
        with contextlib.suppress(RuntimeError):  # the loop has closed
            loop.call_soon_threadsafe(self._start_send, send)

    def _start_send(self, send: Callable[[Any], Coroutine[Any, Any, Any]]) -> None:
        """On the home loop: start *send*, unless stop() has begun since."""
        stream = self._audio_stream
        if not self._started or stream is None:
            return
        task = asyncio.get_running_loop().create_task(send(stream))
        task.add_done_callback(log_task_exception)

    # -- Video callbacks -------------------------------------------------------

    def on_video(self, callback: Callable[..., Any]) -> None:
        """Register a callback for lip-synced video frames.

        Args:
            callback: Called with a :class:`VideoFrame` for each
                avatar frame.
        """
        self._video_callbacks.append(callback)

    async def _video_consume_loop(self) -> None:
        """Consume video frames from Anam and fire callbacks."""
        if self._session is None:
            return
        try:
            async for av_frame in self._session.video_frames():
                if self._closed:
                    break
                from roomkit.providers.anam._convert import av_video_to_frame

                frame = av_video_to_frame(av_frame)
                for cb in self._video_callbacks:
                    try:
                        result = cb(frame)
                        if hasattr(result, "__await__"):
                            await result
                    except Exception:
                        logger.exception("Video callback error")
        except asyncio.CancelledError:
            raise
        except Exception:
            if not self._closed:
                logger.warning("Anam video stream ended unexpectedly")
