"""Drive a real Discord gateway and bot against two loopback servers."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib import import_module
from typing import Any
from urllib.parse import urlsplit

from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosedError

from roomkit.providers.discord import DiscordBotProvider, DiscordConfig
from roomkit.sources import DiscordGatewaySource
from tests.test_providers.sms_wire import SMSWire

GUILD = "120"
BOT = "42"
CHAT = "999"


class DiscordWire:
    def __init__(self, rest: SMSWire, **options: Any) -> None:
        self.rest = rest
        self.source = DiscordGatewaySource(DiscordConfig(bot_token="test-only"), **options)
        self.bot = DiscordBotProvider(self.source)
        self.connected = asyncio.Event()
        self.received: asyncio.Queue[Any] = asyncio.Queue()
        self.socket: ServerConnection
        self.seq = 0

    async def dispatch(self, kind: str, **data: Any) -> None:
        self.seq += 1
        await self.socket.send(
            json.dumps({"op": 0, "s": self.seq, "t": kind, "d": data}, separators=(",", ":"))
        )

    async def serve_gateway(self, socket: ServerConnection) -> None:
        self.socket = socket
        await socket.send(json.dumps({"op": 10, "d": {"heartbeat_interval": 41250}}))
        try:
            await self.read_commands(socket)
        except ConnectionClosedError as exc:
            # Discord uses a private close code to keep a session resumable.
            if not exc.rcvd or exc.rcvd.code != 4000:
                raise

    async def read_commands(self, socket: ServerConnection) -> None:
        async for request in socket:
            opcode = json.loads(request)["op"]
            if opcode == 1:
                await socket.send('{"op":11}')
            if opcode == 2:
                await self.dispatch(
                    "READY",
                    v=10,
                    resume_gateway_url=f"ws://127.0.0.1:{socket.local_address[1]}",
                    session_id="local",
                    user={"id": BOT, "username": "bot", "bot": True},
                    guilds=[{"id": GUILD, "unavailable": True}],
                )
                await self.dispatch(
                    "GUILD_CREATE",
                    id=GUILD,
                    name="Room",
                    channels=[
                        {"id": CHAT, "type": 0, "name": "general"},
                        {"id": "998", "type": 4, "name": "category"},
                        {"id": "997", "type": 15, "name": "forum"},
                    ],
                )

    async def message(self, text: str) -> None:
        await self.dispatch(
            "MESSAGE_CREATE",
            id="123",
            channel_id=CHAT,
            guild_id=GUILD,
            author={"id": "77", "username": "alice", "bot": False},
            content=text,
            type=0,
            attachments=[],
            timestamp="2026-01-01T00:00:00+00:00",
        )

    def bind(self, port: int) -> None:
        # The replay binding replaces only the endpoints and timeouts.
        native = import_module("roomkit_providers._native")
        gateway = self.source._connection()
        bot = self.bot._bot()
        gateway._native, bot._native, _ = native._discord_replaying(
            gateway._native,
            f"ws://127.0.0.1:{port}",
            0.01,
            "127.0.0.1",
            urlsplit(self.rest.url).port,
            time.time(),
            2.0,
        )

    @asynccontextmanager
    async def listening(self) -> AsyncIterator[None]:
        async with serve(self.serve_gateway, "127.0.0.1", 0) as server:
            self.bind(server.sockets[0].getsockname()[1])
            yield

    @asynccontextmanager
    async def running(self) -> AsyncIterator[None]:
        async with self.listening():
            self.source._watch_status(
                lambda status: self.connected.set() if status == "connected" else None
            )
            task = asyncio.create_task(self.source.start(self.received.put))
            try:
                await asyncio.wait_for(self.connected.wait(), 4)
                yield
            finally:
                await self.source.stop()
                await asyncio.wait_for(task, 4)
                await self.bot.close()
