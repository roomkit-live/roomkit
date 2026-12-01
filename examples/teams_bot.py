"""Microsoft Teams bot example — receive and echo messages via Bot Framework.

Requires:
    pip install roomkit[teams] aiohttp

Password auth:
    TEAMS_APP_ID=... TEAMS_APP_PASSWORD=... python examples/teams_bot.py

Certificate auth:
    TEAMS_APP_ID=... \\
    TEAMS_CERT_THUMBPRINT=AABB... \\
    TEAMS_CERT_PRIVATE_KEY="$(cat key.pem)" \\
    python examples/teams_bot.py

    Optionally set TEAMS_CERT_PUBLIC for the x5c JWT header (cert rotation).

Environment variables:
    TEAMS_APP_ID            Azure Bot app (client) id (required)
    TEAMS_APP_PASSWORD      client secret (password auth)
    TEAMS_CERT_THUMBPRINT   certificate thumbprint (certificate auth)
    TEAMS_CERT_PRIVATE_KEY  PEM private key (certificate auth)
    TEAMS_CERT_PUBLIC       PEM public certificate, optional (certificate auth)
    TEAMS_TENANT_ID         Entra tenant id for a single-tenant bot (default: common)

Then expose the server via ngrok or similar and register the endpoint
(e.g. https://<host>/api/messages) in the Azure Bot configuration.
You can also test locally with the Bot Framework Emulator.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from aiohttp import web
from shared import require_env, run_until_stopped

from roomkit import (
    ChannelType,
    EventSource,
    HookExecution,
    HookTrigger,
    RoomEvent,
    RoomKit,
    TextContent,
)
from roomkit.channels import TeamsChannel
from roomkit.models import ChannelData
from roomkit.providers.teams import (
    BotFrameworkTeamsProvider,
    TeamsConfig,
    is_bot_added,
    parse_teams_activity,
    parse_teams_reactions,
    parse_teams_webhook,
)


async def main() -> None:
    env = require_env("TEAMS_APP_ID")
    app_id = env["TEAMS_APP_ID"]
    app_password = os.environ.get("TEAMS_APP_PASSWORD", "")
    tenant_id = os.environ.get("TEAMS_TENANT_ID", "common")
    cert_thumbprint = os.environ.get("TEAMS_CERT_THUMBPRINT", "")
    cert_private_key = os.environ.get("TEAMS_CERT_PRIVATE_KEY", "")
    cert_public = os.environ.get("TEAMS_CERT_PUBLIC", "")

    if cert_thumbprint and cert_private_key:
        # Certificate-based auth
        config_kwargs: dict[str, str] = {
            "app_id": app_id,
            "tenant_id": tenant_id,
            "certificate_thumbprint": cert_thumbprint,
            "certificate_private_key": cert_private_key,
        }
        if cert_public:
            config_kwargs["certificate_public"] = cert_public
        config = TeamsConfig(**config_kwargs)
        print("Using certificate-based authentication.")
    elif app_password:
        # Password auth
        config = TeamsConfig(app_id=app_id, app_password=app_password, tenant_id=tenant_id)
        print("Using password-based authentication.")
    else:
        print("Error: set TEAMS_APP_PASSWORD or TEAMS_CERT_THUMBPRINT + TEAMS_CERT_PRIVATE_KEY")
        sys.exit(1)
    provider = BotFrameworkTeamsProvider(config)

    # --- RoomKit setup -------------------------------------------------------
    kit = RoomKit()
    teams_ch = TeamsChannel("teams-main", provider=provider)
    kit.register_channel(teams_ch)

    # Echo hook — echo back when the bot is mentioned
    @kit.hook(HookTrigger.AFTER_BROADCAST, execution=HookExecution.ASYNC)
    async def on_message(event, context):  # noqa: ARG001
        body = getattr(event.content, "body", "")
        sender = (event.metadata or {}).get("sender_name") or event.source.participant_id
        mentioned = (event.metadata or {}).get("bot_mentioned", False)
        tag = " (@bot)" if mentioned else ""
        print(f"[{event.source.channel_id}] {sender}: {body}{tag}")

        # Echo back only when the bot is mentioned
        if mentioned and body:
            conv_id = (event.metadata or {}).get("conversation_id", "")
            if conv_id:
                # Reply in-thread when the inbound message has a thread/reply ID
                reply_to = (event.metadata or {}).get("reply_to_id", "") or (
                    event.channel_data.thread_id if event.channel_data else None
                )
                cd = ChannelData(thread_id=reply_to) if reply_to else ChannelData()

                reply = RoomEvent(
                    room_id=event.room_id,
                    source=EventSource(
                        channel_id="teams-main",
                        channel_type=ChannelType.TEAMS,
                    ),
                    content=TextContent(body=f"Echo: {body}"),
                    channel_data=cd,
                )
                result = await provider.send(reply, to=conv_id)
                print(f"  Echo sent: success={result.success} error={result.error}")

    # --- Helper: ensure a RoomKit room exists for a conversation -------------
    async def ensure_room(conv_id: str) -> str:
        """Create a RoomKit room for a Teams conversation if it doesn't exist."""
        room_id = f"teams-{conv_id}" if conv_id else "teams-default"
        rooms = await kit.store.list_rooms()
        if not any(r.id == room_id for r in rooms):
            await kit.create_room(room_id=room_id)
            await kit.attach_channel(
                room_id,
                "teams-main",
                metadata={"teams_conversation_id": conv_id},
            )
            print(f"  Created room: {room_id}")
        return room_id

    # --- Proactive 1:1 messaging ---------------------------------------------
    # To proactively message a user in a 1:1 chat, create a personal
    # conversation first.  The bot must be installed in the user's tenant.
    #
    # conv_id = await provider.create_personal_conversation(
    #     service_url="https://smba.trafficmanager.net/amer/",
    #     user_id="29:1abc-user-aad-id",
    #     tenant_id="your-tenant-id",          # optional, defaults to config
    # )
    # event = RoomEvent(
    #     room_id="notifications",
    #     source=EventSource(
    #         channel_id="teams-main",
    #         channel_type=ChannelType.TEAMS,
    #     ),
    #     content=TextContent(body="Hello! This is a proactive message."),
    # )
    # await provider.send(event, to=conv_id)

    # --- aiohttp webhook handler ---------------------------------------------
    async def handle_activity(payload: dict) -> None:
        """Handle one activity whose JWT has already been validated."""
        # Always save the conversation reference (needed for proactive sends)
        await provider.save_conversation_reference(payload)

        activity = parse_teams_activity(payload)
        activity_type = activity["activity_type"]
        conv_id = activity["conversation_id"]

        # --- Bot installed into a team/group/personal chat -------------------
        if is_bot_added(payload):
            room_id = await ensure_room(conv_id)
            conv_type = activity["conversation_type"]
            # The roster is read for the activity the bot received.
            members = await provider.list_members(payload, max_count=50)
            names = ", ".join(m.name for m in members)
            print(f"Bot added to {conv_type} conversation: {conv_id} -> room {room_id}")
            print(f"  Members: {names or '(none read)'}")
            return

        # --- Reactions -------------------------------------------------------
        if activity_type == "messageReaction":
            reactions = parse_teams_reactions(payload)
            for r in reactions:
                print(
                    f"  Reaction {r['action']}: {r['emoji']} "
                    f"by {r['sender_name']} on {r['target_activity_id']}"
                )
            return

        # --- Regular messages ------------------------------------------------
        if activity_type == "message":
            messages = parse_teams_webhook(payload, channel_id="teams-main")
            for inbound in messages:
                room_id = await ensure_room(conv_id)
                # One room per conversation, all on the same channel: name the
                # room, or the router refuses to guess once two rooms exist.
                result = await kit.process_inbound(inbound, room_id=room_id)
                print(f"  Processed: blocked={result.blocked}")

    async def handle_messages(request: web.Request) -> web.Response:
        body = await request.read()

        # Check the Bot Framework's token before trusting one byte of the body.
        # This endpoint is reachable by anyone who can resolve the host, and
        # every field the handler reads below comes from the request: the
        # sender, the conversation, the text, and the serviceUrl the bot later
        # sends its replies, and its own token, to. Skip this and the bot will
        # accept forged activities impersonating any Teams user.
        #
        # verify_signature checks the token as botbuilder's adapter does,
        # including that the token names the body's serviceUrl. It fetches
        # Microsoft's signing keys about once a day, so it runs off the loop.
        auth_header = request.headers.get("Authorization", "")
        if not await asyncio.to_thread(provider.verify_signature, body, auth_header):
            print("  Rejected unauthenticated activity")
            return web.Response(status=401)

        await handle_activity(json.loads(body))
        return web.Response(status=200)

    # --- Start server --------------------------------------------------------
    app = web.Application()
    app.router.add_post("/api/messages", handle_messages)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", 3978)
    print("Bot listening on http://0.0.0.0:3978/api/messages")
    await site.start()

    # Keep running until SIGINT/SIGTERM
    await run_until_stopped(kit, cleanup=runner.cleanup)


if __name__ == "__main__":
    asyncio.run(main())
