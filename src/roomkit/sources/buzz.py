"""Buzz (Nostr relay) event source for RoomKit.

Wraps a :class:`buzzkit.BuzzClient`: authenticates to the relay (NIP-42) and
streams one channel's messages into the inbound pipeline. The paired
:class:`~roomkit.providers.buzz.BuzzProvider` reuses the same client for
outbound sends, so a single Nostr identity serves both directions.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from roomkit.core.task_utils import cancel_and_wait
from roomkit.models.delivery import InboundMessage
from roomkit.models.event import TextContent
from roomkit.providers.buzz.config import BuzzConfig
from roomkit.providers.utils import (
    exception_text,
    without_urls_user_information,
    without_user_information,
)
from roomkit.sources.base import BaseSourceProvider, EmitCallback, SourceStatus

# Optional dependency --------------------------------------------------------
# ``buzzkit`` is a compiled wheel kept out of RoomKit's own dev/CI env. It is
# typed as Any (via the TYPE_CHECKING branch) so type-checking stays stable
# whether or not the package is resolvable; the runtime guard handles absence.
if TYPE_CHECKING:
    BuzzClient: Any = None
    parse_owner_command: Any = None
    verify_event: Any = None
    HAS_BUZZKIT = True
else:
    try:
        from buzzkit import BuzzClient, parse_owner_command, verify_event

        HAS_BUZZKIT = True
    except ImportError:
        BuzzClient = None
        parse_owner_command = None
        verify_event = None
        HAS_BUZZKIT = False

try:
    from websockets.exceptions import InvalidProxy, InvalidURI
except ImportError:  # websockets comes with buzzkit: without it, neither is raised
    InvalidProxy = None
    InvalidURI = None

logger = logging.getLogger("roomkit.sources.buzz")

# A parser maps a Nostr event (dict) + the agent's own pubkey hex to an
# InboundMessage, or None to skip the event.
BuzzMessageParser = Callable[[dict[str, Any], str | None], InboundMessage | None]

# Out-of-band event callback (reactions, deletions): receives a normalised
# dict and may be sync or async — matching how Discord and WhatsApp-personal
# surface reaction lifecycle events outside the message pipeline.
BuzzEventCallback = Callable[[dict[str, Any]], Awaitable[None] | None]

# Owner control command callback: receives the bare command name
# ("shutdown" | "cancel" | "rotate") and the raw Nostr event, may be sync or
# async. When provided it OWNS the response to every owner command —
# including "shutdown", for which the source otherwise stops itself.
BuzzOwnerCommandCallback = Callable[[str, dict[str, Any]], Awaitable[None] | None]

#: Nostr kind for Buzz channel chat messages.
KIND_STREAM_MESSAGE = 9
#: Nostr kind for NIP-25 reactions (content = emoji, ``e`` tag = target).
KIND_REACTION = 7
#: Nostr kind for NIP-09 deletions (Buzz uses it to retract reactions).
KIND_DELETION = 5

_INITIAL_BACKOFF = 1.0
_MAX_BACKOFF = 30.0
# A connection that lasted this long earns the first backoff step again;
# one that ends sooner (a relay that accepts the AUTH, then closes) keeps
# the backoff doubling, instead of being retried every second.
_LASTING_CONNECTION = _MAX_BACKOFF
# Presence heartbeat cadence. Relays at buzz >= 0.5.x hold presence for a 180 s
# TTL and expect a beat every 60 s; older relays used 90 s / 30 s. 30 s is the
# cadence buzzkit documents as safe on both when the relay version is unknown.
_PRESENCE_INTERVAL = 30.0
# WebSocket close code the relay sends on graceful restart (buzzkit >= 0.2.0
# exposes it as ``BuzzClient.close_code``): reconnect promptly, not an error.
_CLOSE_GRACEFUL_RESTART = 1012
# Close code Block's relay sends only when the community is deleted (policy
# violation, reason "community deleted"): there is nothing to reconnect to.
_CLOSE_COMMUNITY_DELETED = 1008
# urllib's words for a port that is no number, which it follows with the port.
_PORT_NOT_A_NUMBER = "Port could not be cast to integer value as"
# urllib's words for an authority NFKC turns a character of into a delimiter,
# which come after the authority itself.
_NFKC_REFUSED = " contains invalid characters under NFKC normalization"


def parse_buzz_event(
    event: dict[str, Any],
    channel_id: str,
    *,
    own_pubkey: str | None = None,
    ignore_own: bool = True,
) -> InboundMessage | None:
    """Convert a Nostr event dict into an :class:`InboundMessage`.

    Duck-typed on a plain dict so it can be unit-tested without a relay.
    Returns ``None`` to skip the agent's own events (echo guard) and events
    with no text content.
    """
    pubkey = str(event.get("pubkey", ""))
    if ignore_own and own_pubkey and pubkey == own_pubkey:
        return None
    text = event.get("content", "") or ""
    if not text:
        return None

    event_id = str(event.get("id", ""))
    tags = event.get("tags") or []
    relay_channel = next((t[1] for t in tags if len(t) >= 2 and t[0] == "h"), "")
    metadata: dict[str, Any] = {
        "nostr_event_id": event_id,
        "nostr_kind": event.get("kind"),
        # The Nostr timestamp (unix seconds) — lets apps tell live traffic
        # from relay-history replay (the relay replays recent stored events
        # on every subscribe; see examples/buzz_agent.py's echo guard).
        "nostr_created_at": int(event.get("created_at") or 0),
        "buzz_channel_id": relay_channel,
    }
    # NIP-10 threading: a direct reply carries one ["e", <root>, "", "reply"]
    # tag; a nested reply adds ["e", <root>, "", "root"] beside it. Either way
    # the thread ROOT is the "root"-marked id when present, else the "reply"
    # one — matching RoomKit's flat two-level model (thread_id = root, like
    # Slack's thread_ts).
    root_id = next((t[1] for t in tags if len(t) >= 4 and t[0] == "e" and t[3] == "root"), "")
    reply_id = next((t[1] for t in tags if len(t) >= 4 and t[0] == "e" and t[3] == "reply"), "")
    thread_root = root_id or reply_id
    if reply_id:
        metadata["nostr_reply_to"] = reply_id
    return InboundMessage(
        channel_id=channel_id,
        sender_id=pubkey,
        content=TextContent(body=text),
        external_id=event_id,
        idempotency_key=event_id,
        thread_id=thread_root or None,
        metadata=metadata,
    )


def default_message_parser(channel_id: str, *, ignore_own: bool = True) -> BuzzMessageParser:
    """Create a parser bound to ``channel_id`` and the ``ignore_own`` policy."""

    def parser(event: dict[str, Any], own_pubkey: str | None) -> InboundMessage | None:
        return parse_buzz_event(event, channel_id, own_pubkey=own_pubkey, ignore_own=ignore_own)

    return parser


def parse_buzz_reaction(event: dict[str, Any]) -> dict[str, Any] | None:
    """Normalise a kind-7 reaction or kind-5 deletion into a flat dict.

    Returns ``None`` for other kinds or a reaction with no target. The dict
    mirrors the Discord/WhatsApp-personal reaction shape: ``action`` is
    ``"add"`` (kind 7) or ``"remove"`` (kind 5 — Buzz retracts a reaction by
    deleting the reaction event, so ``reaction_event_id`` is what got removed
    and the emoji/target are unknown to the wire). A reaction's target is its
    last ``e`` tag, as NIP-25 and Block's relay read it.
    """
    kind = event.get("kind")
    tags = event.get("tags") or []
    targets = [t[1] for t in tags if len(t) >= 2 and t[0] == "e"]
    if not targets:
        return None
    if kind == KIND_REACTION and targets[-1]:
        return {
            "action": "add",
            "emoji": str(event.get("content", "") or ""),
            "user_id": str(event.get("pubkey", "")),
            "target_event_id": targets[-1],
            "reaction_event_id": str(event.get("id", "")),
        }
    if kind == KIND_DELETION and targets[0]:
        return {
            "action": "remove",
            "user_id": str(event.get("pubkey", "")),
            "reaction_event_id": targets[0],
        }
    return None


#: Nostr kind for Buzz huddle announcements ("a huddle just started here").
KIND_HUDDLE_STARTED = 48100


def huddle_announcement_parser(
    channel_id: str, *, started_after: int | None = None
) -> BuzzMessageParser:
    """Parser for huddle announcements (kind 48100).

    Emits one :class:`InboundMessage` per announcement with the ephemeral
    huddle id in ``metadata["ephemeral_channel_id"]``. Subscribe the source
    with ``kinds=[KIND_HUDDLE_STARTED]``.

    ``started_after`` (unix seconds) drops announcements replayed from relay
    history — the subscription replays recent events before EOSE, and a
    restarted agent must not chase long-dead huddles.
    """

    def parser(event: dict[str, Any], own_pubkey: str | None) -> InboundMessage | None:
        if event.get("kind") != KIND_HUDDLE_STARTED:
            return None
        if started_after is not None and int(event.get("created_at") or 0) < started_after:
            return None
        try:
            huddle_id = json.loads(event.get("content") or "{}")["ephemeral_channel_id"]
        except (json.JSONDecodeError, KeyError, TypeError):
            return None
        event_id = str(event.get("id", ""))
        return InboundMessage(
            channel_id=channel_id,
            sender_id=str(event.get("pubkey", "")),
            content=TextContent(body=f"huddle started: {huddle_id}"),
            external_id=event_id,
            idempotency_key=event_id,
            metadata={"ephemeral_channel_id": str(huddle_id)},
        )

    return parser


class BuzzRelaySource(BaseSourceProvider):
    """Persistent Buzz relay connection emitting one channel's messages.

    Owns the :class:`buzzkit.BuzzClient` and exposes it via :attr:`client` so
    the paired provider can send through the same identity. Subscribes to a
    single relay channel (``relay_channel_id``); register one source per Buzz
    channel and bind each to its RoomKit room.

    The relay is not trusted: every event it hands over is dropped, with a
    warning, unless its id and signature verify — before it can be a
    message, a reaction or an owner command.
    """

    def __init__(
        self,
        config: BuzzConfig,
        channel_id: str = "buzz",
        *,
        relay_channel_id: str,
        parser: BuzzMessageParser | None = None,
        kinds: list[int] | None = None,
        on_event: BuzzEventCallback | None = None,
        on_owner_command: BuzzOwnerCommandCallback | None = None,
    ) -> None:
        """``kinds`` selects the Nostr event kinds to subscribe to (default:
        chat messages, kind 9). Pass other kinds — e.g. huddle announcements,
        kind 48100 — together with a ``parser`` that knows how to convert
        them; the default parser only understands text messages.

        ``on_event`` surfaces reaction lifecycle events (kind 7 add, kind 5
        remove) as normalised dicts, outside the message pipeline — matching
        how Discord and WhatsApp-personal handle reactions. Providing it
        widens the default subscription to kinds 9, 7 and 5; requires a relay
        that scopes reactions to their target's channel (buzzkit>=0.2.0).

        ``on_owner_command`` receives the owner's control commands
        (``"shutdown"``, ``"cancel"``, ``"rotate"``) when
        ``config.obey_owner_commands`` is armed; when provided it owns the
        response to every command — including ``"shutdown"``, for which the
        source otherwise stops itself. See :class:`BuzzAgent`, which wires
        this to a whole-process graceful shutdown."""
        super().__init__()
        if not HAS_BUZZKIT:
            raise ImportError(
                "buzzkit is required for BuzzRelaySource. "
                "Install it with: pip install roomkit[buzz]"
            )
        self._config = config
        self._channel_id = channel_id
        self._relay_channel_id = relay_channel_id
        if kinds is None and on_event is not None:
            kinds = [KIND_STREAM_MESSAGE, KIND_REACTION, KIND_DELETION]
        self._kinds = kinds
        self._on_event = on_event
        self._on_owner_command = on_owner_command
        self._end_listener: Callable[[], None] | None = None
        # Set once stop() comes to close the client: a connection start()
        # opens after that (a stop during the opening handshake) is start()'s
        # to close.
        self._closed_by_stop = False
        self._owner_hex: str | None = None  # resolved at start()
        self._started_at: int = 0  # unix seconds, set at start(); the staleness gate
        self._parser = parser or default_message_parser(channel_id, ignore_own=config.ignore_own)
        self._client: Any = BuzzClient(
            config.relay_url,
            config.private_key.get_secret_value(),
            auth_tag=config.auth_tag,
        )

    @property
    def client(self) -> Any:
        """Expose the underlying BuzzClient for outbound use."""
        return self._client

    @property
    def channel_id(self) -> str:
        """The RoomKit channel id this source feeds (``attach_source`` key)."""
        return self._channel_id

    @property
    def on_owner_command(self) -> BuzzOwnerCommandCallback | None:
        """The owner-command callback; settable so a runner can take over."""
        return self._on_owner_command

    @on_owner_command.setter
    def on_owner_command(self, callback: BuzzOwnerCommandCallback | None) -> None:
        self._on_owner_command = callback

    @property
    def name(self) -> str:
        return f"buzz:{self._channel_id}"

    def _set_status(self, status: SourceStatus, error: str | None = None) -> None:
        """Set the status, unless a stop was asked: the stop's STOPPED is the
        last status a stopped source says, whatever its connection was doing
        (the AUTH, the join) when the stop came."""
        if self._should_stop() and status != SourceStatus.STOPPED:
            return
        super()._set_status(status, error)

    async def _join_channel(self) -> None:
        """Best-effort NIP-29 self-join so the agent is a channel member. A
        stop ends the wait for the relay's answer: the stop closes the
        socket, on which none comes."""
        joining = asyncio.ensure_future(self._client.join_channel(self._relay_channel_id))
        stopping = asyncio.ensure_future(self._stop_event.wait())
        try:
            await asyncio.wait({joining, stopping}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            # One teardown for both: a second cancellation of the caller
            # still waits for the join, which no one would read otherwise.
            await cancel_and_wait(stopping, joining, log_errors_to=logger)
        if self._should_stop() or joining.cancelled():
            # A join the stop's close failed is no failure to report.
            return
        try:
            result = joining.result()
        except Exception as exc:
            logger.warning("Buzz auto-join failed for %s: %s", self._relay_channel_id, exc)
            return
        if not result.get("accepted", False):
            logger.info(
                "Buzz auto-join not accepted for %s: %s",
                self._relay_channel_id,
                result.get("message", ""),
            )

    def _verified(self, event: Any) -> dict[str, Any] | None:
        """``event`` as NIP-01 writes it, if its id and Schnorr signature
        check out; ``None``, with a warning, if they do not.

        Whoever stands between the agent and its signers — the relay
        included — could otherwise put words in anyone's mouth, the owner's
        ``!shutdown`` among them; buzz-acp checks every event the same way.
        An event that does not parse as a Nostr event does not verify. The
        check reads hex in either case, so a genuine event's id, author and
        signature are given back in lowercase, the only form NIP-01 writes:
        the agent's own event echoed with its author upper-cased is still
        the agent's own.
        """
        try:
            genuine = isinstance(event, dict) and bool(verify_event(json.dumps(event)))
        except ValueError:
            genuine = False
        if genuine:
            hexes = {
                k: v.lower() for k in ("id", "pubkey", "sig") if isinstance(v := event.get(k), str)
            }
            return {**event, **hexes}
        logger.warning(
            "Buzz source %s: event %s does not verify, dropped",
            self._channel_id,
            str(event.get("id", ""))[:16] if isinstance(event, dict) else "",
        )
        return None

    async def _dispatch_reaction(self, event: dict[str, Any]) -> None:
        """Forward a reaction/deletion to ``on_event`` — never into the pipeline."""
        if self._on_event is None:
            return
        # The agent's own reactions echo back like any event; skip them under
        # the same policy as messages.
        if self._config.ignore_own and str(event.get("pubkey", "")) == self._client.pubkey_hex:
            return
        normalised = parse_buzz_reaction(event)
        if normalised is None:
            return
        normalised["channel_id"] = self._relay_channel_id
        try:
            result = self._on_event(normalised)
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.exception("Buzz on_event callback failed")

    def _resolve_owner(self) -> str | None:
        """The pubkey allowed to command this agent, or ``None`` (inert).

        The VERIFIED auth-tag attester wins (Schnorr-checked by buzzkit
        against the agent's own pubkey); ``config.owner_pubkey`` is the
        explicit fallback — the same order buzz-acp resolves its owner in.
        """
        if not self._config.obey_owner_commands:
            return None
        return self._client.verified_owner_hex or self._config.owner_pubkey

    async def _handle_owner_command(self, event: dict[str, Any]) -> bool:
        """Intercept an owner control command. ``True`` = consumed.

        A command from anyone but the proven owner is NOT consumed — it falls
        through to the parser as the regular message it is, exactly like
        buzz-acp treats a non-owner ``!shutdown``.
        """
        if self._owner_hex is None:
            return False
        command = parse_owner_command(event, self._client.pubkey_hex)
        if command is None or str(event.get("pubkey", "")) != self._owner_hex:
            return False
        # Staleness gate: the relay replays recent stored events on every
        # (re)subscribe, and an owner command is an imperative, not state — a
        # ``!shutdown`` issued before this source started must not kill the
        # fresh instance the owner just restarted (it would make every
        # restart die instantly until the command ages out of replay).
        # Commands issued *while disconnected* have created_at >= _started_at
        # and are still honored when the reconnect replays them. Stale ones
        # are consumed, not forwarded: replaying them into the pipeline would
        # have the AI answering old stop commands on every restart.
        if int(event.get("created_at") or 0) < self._started_at:
            logger.info(
                "Ignoring stale owner command !%s on %s (issued before this start)",
                command,
                self._channel_id,
            )
            return True
        logger.info(
            "Buzz owner command !%s on %s (owner %s…)",
            command,
            self._channel_id,
            self._owner_hex[:8],
        )
        if self._on_owner_command is not None:
            # The callback owns the response — shutdown included (BuzzAgent
            # turns it into a whole-process graceful stop).
            try:
                result = self._on_owner_command(command, event)
                if inspect.isawaitable(result):
                    await result
            except Exception:
                logger.exception("Buzz on_owner_command callback failed")
        elif command == "shutdown":
            # Default: stop this source — presence "offline", socket closed,
            # start() returns cleanly. The framework's auto_restart only
            # revives sources that RAISE, so an intentional stop is final.
            await self.stop()
        # "cancel"/"rotate" have no default action yet: consumed (owner
        # intent must never reach the AI), surfaced via the callback.
        return True

    async def _presence_loop(self) -> None:
        """Announce presence (kind 20001) on connect, then heartbeat within TTL."""
        while not self._should_stop():
            try:
                await self._client.publish_presence("online")
            except Exception as exc:
                if self._should_stop():
                    return
                # Presence is the only liveness signal a Buzz agent has: one
                # missed beat and the relay-side TTL lapses, showing the agent
                # offline while it still serves. Keep beating — if the socket
                # is truly dead the subscribe loop fails too, cancelling this
                # task and reconnecting, so retrying here cannot run away.
                logger.warning("Buzz presence publish failed (retrying next beat): %s", exc)
            await asyncio.sleep(_PRESENCE_INTERVAL)

    async def start(self, emit: EmitCallback) -> None:
        self._reset_stop()
        self._closed_by_stop = False
        self._set_status(SourceStatus.CONNECTING)
        self._started_at = int(time.time())
        self._owner_hex = self._resolve_owner()
        if self._owner_hex is not None:
            logger.info(
                "Buzz owner commands armed on %s (owner %s…)",
                self._channel_id,
                self._owner_hex[:8],
            )
        backoff = _INITIAL_BACKOFF
        while not self._should_stop():
            presence_task: asyncio.Task | None = None
            connected_at: float | None = None
            try:
                await self._client.connect()
                if self._should_stop():
                    break
                self._set_status(SourceStatus.CONNECTED)
                connected_at = time.monotonic()
                if self._config.auto_join:
                    await self._join_channel()
                if self._should_stop():
                    break
                if self._config.announce_presence:
                    presence_task = asyncio.create_task(self._presence_loop())
                async for event in self._client.subscribe_channel(
                    self._relay_channel_id, kinds=self._kinds
                ):
                    if self._should_stop():
                        break
                    event = self._verified(event)
                    if event is None:
                        continue
                    if event.get("kind") in (KIND_REACTION, KIND_DELETION):
                        await self._dispatch_reaction(event)
                        continue
                    if await self._handle_owner_command(event):
                        continue
                    parsed = self._parser(event, self._client.pubkey_hex)
                    if parsed is not None:
                        await emit(parsed)
                        self._record_message()
            except Exception as exc:
                self._report_failure(exc)
            finally:
                await cancel_and_wait(presence_task)
                close_code = getattr(self._client, "close_code", None)
                if not self._should_stop() or self._closed_by_stop:
                    # A stop closes the client itself, once its goodbye is
                    # said; a connection opened after that close is this
                    # loop's to close.
                    with contextlib.suppress(Exception):
                        await self._client.close()
            if self._should_stop():
                break
            if close_code == _CLOSE_COMMUNITY_DELETED:
                self._end_for_deleted_community()
                return
            self._set_status(SourceStatus.RECONNECTING)
            if close_code == _CLOSE_GRACEFUL_RESTART or _lasted(connected_at):
                backoff = _INITIAL_BACKOFF
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, _MAX_BACKOFF)
        self._set_status(SourceStatus.STOPPED)

    def _report_failure(self, exc: Exception) -> None:
        """Say why the connection ended, in the status and the log: nothing
        once a stop was asked, the stop having closed it; quietly on the
        relay's restart (close 1012); an error otherwise."""
        if self._should_stop():
            return
        if getattr(self._client, "close_code", None) == _CLOSE_GRACEFUL_RESTART:
            # Deliberate relay restart — replayed events are deduped by
            # id (idempotency_key), so reconnect promptly and quietly.
            logger.info(
                "Buzz source %s: relay restarting (close code 1012), reconnecting",
                self._channel_id,
            )
            return
        text = _failure_text(exc, self._config.relay_url)
        self._set_status(SourceStatus.ERROR, text)
        logger.warning("Buzz source %s error: %s", self._channel_id, text)

    def _end_for_deleted_community(self) -> None:
        """End the source, in error, when the relay closed with 1008: Block's
        relay sends it only once the community is deleted, so reconnecting
        would only be refused again, for ever."""
        logger.error(
            "Buzz source %s: the relay closed with 1008, the community is deleted; "
            "not reconnecting",
            self._channel_id,
        )
        self._set_status(SourceStatus.ERROR, "community deleted (close 1008)")
        if self._end_listener is not None:
            self._end_listener()

    def _watch_end(self, listener: Callable[[], None] | None) -> None:
        """Tell *listener* when ``start()`` ends without ``stop()`` having
        asked it to, in place of the one before; ``None`` tells no one.
        BuzzAgent listens: a kit takes such an end for a clean stop, and
        restarts nothing."""
        self._end_listener = listener

    async def stop(self) -> None:
        """Stop receiving and close the relay connection.

        The connection is closed here alone, once the goodbye is said, even
        when the stop is cancelled during it: ``start()`` leaves it to the
        stop, so as not to close it under the goodbye."""
        await super().stop()
        try:
            await self._say_goodbye()
        finally:
            self._closed_by_stop = True
            with contextlib.suppress(Exception):
                await self._client.close()
        logger.info("Buzz source %s stopped", self._channel_id)

    async def _say_goodbye(self) -> None:
        """Say the agent is offline, and leave the channel where configured,
        while the socket may still be up."""
        if self._config.announce_presence:
            # A deliberate stop flips the agent's dot to offline at once
            # instead of leaving it "online" until the relay-side presence
            # TTL lapses.
            with contextlib.suppress(Exception):
                await self._client.publish_presence("offline")
        if self._config.leave_on_stop:
            # Best-effort NIP-29 leave (kind 9022). Opt-in: see
            # ``BuzzConfig.leave_on_stop`` for the private-channel lockout
            # caveat.
            with contextlib.suppress(Exception):
                await self._client.leave_channel(self._relay_channel_id)


def _lasted(connected_at: float | None) -> bool:
    """Whether a connection made at ``connected_at`` (``None``: none was
    made) lasted long enough to start the backoff again."""
    return connected_at is not None and time.monotonic() - connected_at >= _LASTING_CONNECTION


def _failure_text(exc: Exception, relay_url: str) -> str:
    """The words of a failure, the user information of a URL left out:
    websockets repeats a proxy or a relay URL it refuses, and a redirect it
    will not follow, as written, a password among the rest, and urllib names
    the piece of the relay URL's password it reads as a port; the source's
    error is logged, and a host may show it."""
    if InvalidProxy is not None and isinstance(exc, InvalidProxy):
        text = f"{without_user_information(exc.proxy)} isn't a valid proxy: {exc.msg}"
    elif InvalidURI is not None and isinstance(exc, InvalidURI):
        text = f"{without_user_information(exc.uri)} isn't a valid URI: {exc.msg}"
    else:
        text = without_urls_user_information(exception_text(exc))
    return _without_urllib_refusal(text, relay_url)


def _without_urllib_refusal(text: str, relay_url: str) -> str:
    """*text* without the part of the relay URL urllib names when it
    refuses it.

    An unencoded ``/``, ``?`` or ``#`` in the password ends the URL's
    authority there for urllib, which then reads the piece of the password
    after its ``:`` as the port, and names it when it is no number: ``Port
    could not be cast to integer value as 'se'``. A character NFKC turns
    into a delimiter (a fullwidth at sign, U+FF20) makes it name the whole authority,
    the password with it. Only those messages, for the configured URL, are
    rewritten; a URL urllib reads is left alone.
    """
    try:
        _ = urlsplit(relay_url).port
    except ValueError as refused:
        named = str(refused)
        if named.startswith(_PORT_NOT_A_NUMBER):
            return text.replace(named, f"{_PORT_NOT_A_NUMBER} '***'")
        if named.startswith("netloc ") and named.endswith(_NFKC_REFUSED):
            return text.replace(named, f"netloc '***'{_NFKC_REFUSED}")
    return text
