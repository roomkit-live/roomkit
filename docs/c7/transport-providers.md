# Transport Providers

Transport providers handle sending and receiving messages over external protocols. Each provider implements a channel-specific ABC.

## SMS

Install `pip install "roomkit-providers>=0.2.0"` for SMS and MMS delivery,
webhook parsing and verification. The SDK alone provides `SMSChannel`,
`SMSProvider`, `MockSMSProvider`, phone utilities and configuration validation.
Twilio WhatsApp and both RCS providers use the same optional package.

Existing imports such as `roomkit.providers.twilio.TwilioSMSProvider` and
`roomkit.providers.sms.extract_sms_meta` continue to work with the package
installed. A provider reads its settings at construction. Recreate it after
rotating credentials. The direct imports below serialize the entire event
to JSON. Keep application objects and binary metadata outside those events.

### Twilio

```python
from roomkit import RoomKit, SMSChannel
from roomkit_providers.sms.twilio import TwilioConfig, TwilioSMS

sms = SMSChannel("sms-twilio", provider=TwilioSMS(TwilioConfig(
    account_sid="AC...",
    auth_token="...",
    from_number="+15551234567",
)))

kit = RoomKit()
kit.register_channel(sms)
```

### Telnyx

```python
from roomkit_providers.sms.telnyx import TelnyxConfig, TelnyxSMS

sms = SMSChannel("sms-telnyx", provider=TelnyxSMS(TelnyxConfig(
    api_key="KEY...",
    from_number="+15551234567",
)))
```

### Sinch

```python
from roomkit_providers.sms.sinch import SinchConfig, SinchSMS

sms = SMSChannel("sms-sinch", provider=SinchSMS(SinchConfig(
    service_plan_id="...",
    api_token="...",
    from_number="+15551234567",
)))
```

### VoiceMeUp

```python
from roomkit_providers.sms.voicemeup import VoiceMeUpConfig, VoiceMeUpSMS

sms = SMSChannel("sms-vmu", provider=VoiceMeUpSMS(VoiceMeUpConfig(
    username="...",
    auth_token="...",
    from_number="+15551234567",
)))
```

### Text length

`SMSChannel` cuts a text to 1600 characters, a GSM-7 text's limit (RFC §6.6). A vendor counts an SMS in the encoding of the text it sends: GSM-7 septets, a character of the extension table (`€`, `[`, `]`, `{`, `}`, `|`, `~`, `^`, `\`, form feed) taking two, or UTF-16 code units once the text holds one character outside GSM-7 (an emoji, `ê`), an emoji taking two. Twilio and Telnyx take less than 1600 of some texts, so their provider cuts the text again, with the same `...`, to what its vendor takes:

| Provider | GSM-7 text | Other text |
|----------|------------|------------|
| `TwilioSMS` | 1600 septets | 1600 UTF-16 units |
| `TelnyxSMS` | 1530 septets | 670 UTF-16 units |

A cut to the units' limit that keeps only GSM-7 characters goes out in septets, so the text is cut to the septets' limit instead, before its first character outside GSM-7: `"a" * 1000 + "ê"` reaches Telnyx as `"a" * 1000 + "..."`. Twilio's API refuses a body past 1600 characters (`21617`), and `TwilioSMS` cuts an SMS in UCS-2 to 1600 units, as the API takes it; a carrier may still refuse a long UCS-2 SMS, which Twilio reports later (`30019`), once the send has succeeded. Telnyx refuses an SMS past the segments its destination takes (ten by default, up to 25 with some aggregators) unless its messaging profile turns on `auto_chunk_long_messages`, which splits it into several messages; `TelnyxSMS` sees neither, and cuts to ten segments all the same. An MMS (a message with media) is no SMS: `TwilioSMS` cuts its text to the 1600 characters Twilio takes, unsegmented, and `TelnyxSMS` sends it as the channel cut it, Telnyx documenting no limit for it.

Sinch and VoiceMeUp send the text as the channel cut it.

### Webhook Parsing

After verifying a webhook, parse it with the provider or use a common metadata reader.

```python
from roomkit_providers.sms.twilio import parse_twilio_webhook
from roomkit_providers.sms.telnyx import parse_telnyx_webhook
from roomkit_providers.sms.sinch import parse_sinch_webhook
# Use this adapter for split MMS with roomkit-providers 0.2.0 to keep
# phone numbers out of the logs. Call parse_inbound on the same instance.
from roomkit.providers.voicemeup import VoiceMeUpSMSProvider

# The generic reader takes a decoded payload and the provider name.
from roomkit_providers.sms import extract_sms_meta

meta = extract_sms_meta("twilio", payload)
await kit.process_webhook(meta, channel_id="sms-twilio")
```

## RCS

Install `pip install "roomkit-providers>=0.2.0"` for delivery, webhook parsing
and signature verification. The SDK provides `RCSChannel`, `RCSProvider`,
`MockRCSProvider` and configuration validation without the native package.

Existing imports from `roomkit.providers.twilio` and `roomkit.providers.telnyx`
still work. Create a new provider when credentials change. For new code, use
`TwilioRCS` from `roomkit_providers.rcs.twilio` or `TelnyxRCS` from
`roomkit_providers.rcs.telnyx`. Each module also exports the corresponding
configuration and webhook reader. Direct clients serialize the entire event
to JSON. Keep local objects out of event metadata.

```python
from roomkit import RCSChannel
from roomkit_providers.rcs.twilio import TwilioRCSConfig, TwilioRCS

rcs = RCSChannel("rcs-main", provider=TwilioRCS(TwilioRCSConfig(
    account_sid="AC...",
    auth_token="...",
    messaging_service_sid="MG...",  # Required for RCS (must be RCS-enabled)
)))
```

- Twilio uses the Messaging Service's fallback settings by default.
  Pass `fallback=False` for an RCS-only recipient (`rcs:` prefix).
  The immediate result reports RCS on acceptance. Check the status callback
  to determine the final delivery channel. Twilio has no capability lookup.
- Telnyx supports `check_capability(number)`. A refusal or connection failure
  returns `False`. Both fallback settings send the same request to
  `/v2/messages`. This endpoint cannot guarantee RCS-only delivery.
  On success, a missing `data.type` or the exact value `RCS` maps to RCS.
  Other values map to SMS with `fallback=True`.

`RCSChannel` cuts a text to 8000 characters. Twilio takes 1600 characters of a body and Telnyx 3072 of a text: `TwilioRCSProvider` and `TelnyxRCSProvider` cut a longer text to their vendor's limit, with RFC §6.6's `...`.

## Email

Install both delivery providers with `pip install "roomkit-providers>=0.2.0"`.
The SDK alone supports configuration validation and `MockEmailProvider`. Existing
applications can keep importing `SendGridConfig` and `SendGridProvider` from
`roomkit.providers.sendgrid`, or `ElasticEmailConfig` and `ElasticEmailProvider`
from `roomkit.providers.elasticemail`. Constructing either provider loads the
optional package. Each provider reads its configuration once. Create a new
provider when rotating a key or changing the sender.

### Elastic Email

```python
from roomkit import EmailChannel
from roomkit_providers.email.elasticemail import ElasticEmail, ElasticEmailConfig

email = EmailChannel("email-main", provider=ElasticEmail(ElasticEmailConfig(
    api_key="...",
    from_email="support@example.com",
    from_name="Support Team",
)))
```

### SendGrid

```python
from roomkit import EmailChannel
from roomkit_providers.email.sendgrid import SendGrid, SendGridConfig

email = EmailChannel("email-sg", provider=SendGrid(SendGridConfig(
    api_key="SG...",
    from_email="support@example.com",
)))
```

### Email bodies and attachments

- An event is one email, a composite's parts in order, one line of the plain text and one block of the HTML each. A text alone is sent as plain text. A rich text is its body in the HTML and its `plain_text`, when given, its line of the plain text, the HTML's alternative; a rich text without one is sent as HTML alone, none derived from its HTML.
- A media given by an http(s) link is written in the bodies, never downloaded: its URL in the text and, in the HTML, a picture shown by `<img src>` or another file linked. A `data:` URI's bytes are attached; a file without a name is attached as `attachment.<subtype>`. A caption goes before its media.
- SendGrid shows a `data:` picture in the HTML by its `cid:` (`disposition` `inline`, `content_id` `image-1`, ...). Elastic Email attaches it as any other file, since it documents no way to place an attached file in the HTML; a request that carries a file is sent as `multipart/form-data`.
- A reference (RFC §6.4) or a `data:` URI that does not decode is refused with `invalid_media`, and an event with nothing to send with `empty_message`, final, before any request.

## WhatsApp

### Business API (through Twilio)

```python
from roomkit import WhatsAppChannel
from roomkit.providers.twilio import TwilioConfig, TwilioWhatsAppProvider

config = TwilioConfig(account_sid="AC...", auth_token="...", from_number="+15145551234")
whatsapp = WhatsAppChannel("wa-business", provider=TwilioWhatsAppProvider(config))
```

`WhatsAppChannel` cuts a text to 4096 characters. `TwilioWhatsAppProvider` (`roomkit.providers.twilio`) sends through Twilio's Messages API, which takes 1600 characters of a body: it cuts a longer text to 1600, with RFC §6.6's `...`.

### Personal (neonize)

```python
from roomkit import WhatsAppPersonalChannel
from roomkit.providers.whatsapp import WhatsAppPersonalProvider

whatsapp = WhatsAppPersonalChannel("wa-personal", provider=WhatsAppPersonalProvider())
```

Requires `pip install roomkit[whatsapp-personal]`. Uses the neonize library for multidevice protocol with typing indicators, read receipts, and media handling.

- A `CompositeContent` is sent part by part, a message each, in order, each part as it is sent alone: a text, a rich text as its plain text, a picture, a video, a document with its caption, an audio file or a place. Inside a composite, a system message or a template goes as its text and a tool call is left out. A text is a message of its own, never a media's caption, as Telegram, Discord and Messenger send it. The result names the first message, and lists every one (`metadata["sent_message_ids"]`); `on_sent(event_id, wa_msg_id)` is called for each message sent, in order, also when the send fails part way; a failure once a message went out is final and names the messages sent.
- A media is sent from an http(s) link or a `data:` URI's bytes. A reference (RFC §6.4), an event with nothing to send (`empty_message`) and another content kind alone are refused, final, before any message.

## Facebook Messenger

Install `roomkit-providers>=0.2.0` for the Graph client and webhook parser.
Existing applications can keep importing `FacebookMessengerProvider` and
`parse_messenger_webhook` from `roomkit.providers.messenger`. The SDK alone
provides the channel, configuration, provider interface and mock.

```python
from roomkit import MessengerChannel
from roomkit_providers.messenger.facebook import FacebookMessenger, MessengerConfig

provider = FacebookMessenger(MessengerConfig(page_access_token="...", app_secret="..."))
messenger = MessengerChannel("messenger", provider=provider)
```

- Capabilities: text + rich + media + template, `max_length=2000`, buttons (3), quick replies. A Send API message carries a text or an attachment, never both: a `MediaContent` goes out as an attachment of the type its MIME type names (`image`, `video`, `audio`, else `file`), linked by its http(s) URL or, for a `data:` URI, its bytes uploaded as `filedata`, and its caption is the text message after it; a `CompositeContent` is sent part by part, in order. The result names the first message that Meta gives an id. A media Meta cannot be sent — a reference (RFC §6.4), a `data:` URI that does not decode, a media type holding a control character — is `invalid_media`, before any message is sent. The webhook's verify token is the application's: `MessengerConfig` takes none.

Check `provider.verify_signature(raw_body, signature)` against the original
bytes and the `X-Hub-Signature-256` header before decoding JSON. Reject an
invalid signature. Import `parse_messenger_webhook` from
`roomkit_providers.messenger.facebook` and call it with the decoded object
and channel ID. Each text event yields one `InboundMessage` in batch order.
Delivery receipts are skipped. Recreate the provider after rotating credentials.

## iMessage

```python
from roomkit import IMessageChannel
from roomkit.providers.imessage import MockIMessageProvider

imessage = IMessageChannel("support", provider=MockIMessageProvider())  # records sends in .sent
```

RoomKit ships no iMessage service: implement `IMessageProvider`
(`async send(event, to) -> ProviderResult`, where `to` is the chat's id and
success means the service accepted the message). `verify_signature` raises
`NotImplementedError` until you implement it, and `close()` releases the client.
Build each `InboundMessage` with the conversation in `metadata["chat_id"]` and
the author in `sender_id`, and refuse a message without a chat id: one author
can be in several chats. The chat id is kept as `imessage_chat_id` on the
binding; set it yourself to attach an existing conversation.

## Telegram

Install `roomkit-providers>=0.2.0` or use `pip install "roomkit[telegram]"`.
The SDK keeps the channel and mock. Existing applications can keep importing
`TelegramBotProvider`, `TelegramBotAPI` and the readers from
`roomkit.providers.telegram`. Create a new client when rotating the token.

```python
from roomkit import TelegramChannel
from roomkit_providers.telegram.botapi import TelegramBot, TelegramConfig

telegram = TelegramChannel("telegram", provider=TelegramBot(TelegramConfig(
    bot_token="123456:ABC-DEF...",
)))
```

Webhook parser: `parse_telegram_webhook(request_data, channel_id="telegram")` — returns `list[InboundMessage]`.

Inbound `external_id` and `idempotency_key` are `<chat_id>:<message_id>` because
Telegram message ids are chat-local. Malformed nested objects and invalid
coordinates are rejected at the webhook boundary.

- Inbound media (`photo`, `voice`, `audio`, `video_note`, `video`, `document`) parses to a `TextContent` whose body is the caption — empty when there is none, as on a voice note — plus `metadata["file_id"]` and `metadata["media_type"]`, and whichever of `duration`, `mime_type`, `file_name`, `file_size` Telegram sent.
- `parse_telegram_message(msg)` is the layer below: it reads a Telegram `message` into `TelegramMessageParts` (content, metadata, `message_id`, `sender_id`) and attributes nothing. `parse_telegram_webhook` is that function plus the ordinary attribution — the sender is `message.from.id`. Use the lower one when your identity model is not Telegram's (a one-bot-per-user deployment attributes a DM to the bot's owner), so that reading a `file_id` never costs you your identity model.
- Resolving that `file_id` to bytes belongs to the provider, which holds the bot token: `path = await provider.get_file(file_id)` then `data = await provider.download_file(path)`. Both return `None` on failure. The SDK adapter logs a warning without the URL, which embeds the token. Telegram caps Bot API downloads at 20 MB and refuses larger files at the `getFile` step; `metadata["file_size"]` tells you before you spend the call.
- RoomKit stops at the bytes — transcription and storage are the application's call.
- `parse_telegram_message` also gives `entities` (a caption's markup comes from `caption_entities`), `reply_to_message_id` and `media_group_id`. None of them reach the `InboundMessage` — `parse_telegram_webhook`'s metadata is unchanged.

`TelegramBot` (also available through the SDK adapter `TelegramBotProvider`) is `TelegramBotAPI` plus the rendering of a `RoomEvent`. The API half is the Bot API surface an application needs around its sends, so it never writes a second HTTP client for the same token:

```python
me = await provider.get_me()                       # metadata["result"] = the bot object
if not me.success:
    ...                                            # me.error, me.metadata["description"]
await provider.set_webhook(url, secret=secret, allowed_updates=["message", "callback_query"])
await provider.answer_callback_query(cq.id, "Approved.")
await provider.edit_message_text(chat, msg_id, "Approved", reply_markup={"inline_keyboard": []})
```

`send` renders a `RoomEvent`. A `CompositeContent` is sent part by part, in order, each part as it is sent alone: a text (Markdown rendered to entities, split past 4096 characters), a rich text with its inline keyboard, a picture, a document, a video, an audio file or a place. A text before a picture stays a message of its own, as a caption is capped at 1024 characters. The result names the first message; a failure once a message went out is final and names every message sent. With `rich_messages`, a text falls back to `sendMessage` only when Telegram refused its first Rich Message. A media linked by an http(s) URL is fetched by Telegram; a `data:` URI's bytes are uploaded, multipart, as the file of the method's field (`photo`, `document`, `audio`, `video`), under the media's `filename` or `attachment.<subtype>`, typed as the URI says, else as the media's `mime_type`, a caption with it. A media Telegram cannot be sent — a reference (RFC §6.4), a `data:` URI that does not decode, a media type holding a control character — is `invalid_media`, and an event with nothing to send `empty_message`, before any message.

Also `get_updates`, `delete_webhook`, `leave_chat`, `send_message` (plain text, no Markdown pass), `send_force_reply` (its `provider_message_id` is what a later reply is matched against), `send_chat_action` and `edit_message_reply_markup`. Every call answers with a `ProviderResult`: `telegram_<code>` / `http_<status>` / `timeout` / a safe transport exception class, and Telegram's own words under `metadata["description"]`. Transport errors never echo the token-bearing request URL.

Update reading is two levels. `parse_telegram_update(payload)` says which form arrived — a `message`, an `edited_message` (same shape, `edited=True`), or a `callback_query` parsed into a `TelegramCallback` (`id`, `data`, `sender_id`, `chat_id`, `message_id`, `message_text`). `callback_data` is posted by whoever pressed the button, so treat what it names as a claim to check.

`mentions_bot(msg, bot_username=..., bot_id=...)` says whether a group message addressed the bot — a reply to the bot, `bot_command`, `mention`, `text_mention`, or the handle as plain text. It gives the fact; whether that group answers only when addressed is your policy. `entity_text(text, entity)` slices by an entity's offsets, which count **UTF-16 code units** — a code-point slice returns the wrong substring as soon as an emoji precedes the mention.

## Discord

`DiscordGateway` receives messages over a persistent WebSocket. `DiscordBot`
uses the same session to send replies and reactions over the REST API.
Install `roomkit[discord]` or add `roomkit-providers>=0.2.0` to your RoomKit application.

Existing imports of `DiscordGatewaySource` and `DiscordBotProvider` remain available.
The SDK source's `client` property exposes the native gateway while active.
Migrate direct calls on `discord.Client` to `provider.send(event, to=channel_id)`
and `provider.send_reaction(channel_id, message_id, emoji)`. Custom parsers receive
a `DiscordMessage` view with the message fields the default parser uses.

```python
from roomkit import DiscordChannel, RoomKit
from roomkit_providers.discord.bot import DiscordBot, DiscordConfig, DiscordGateway

config = DiscordConfig(
    bot_token="...",               # SecretStr
    intents_message_content=True,  # privileged intent — enable in the Developer Portal
    ignore_bots=True,              # drop inbound messages authored by other bots
)
source = DiscordGateway(config, channel_id="discord-main")
provider = DiscordBot(source)

kit = RoomKit()
kit.register_channel(DiscordChannel("discord-main", provider=provider))
await kit.attach_source("discord-main", source, auto_restart=True)  # connects the gateway
```

Recreate the gateway and bot together after changing the token or intents. Restarting the same gateway reuses its original settings.

The Message Content intent is privileged: enable it under Bot > Privileged Gateway Intents in the Discord Developer Portal, or every inbound `message.content` arrives empty.

- Recipient key `discord_channel_id` resolves the target Discord channel snowflake at delivery time.
- Capabilities: text + rich + media, `max_length=2000`, threading and reactions. `RichContent` is sent as an embed; `MediaContent` with an http(s) URL rides in the message content after its caption (Discord auto-embeds), the caption cut with `...` so that caption, newline and URL fit Discord's 2000 characters, and left out where the URL leaves no room; a URL that alone passes 2000 characters is a failed result, `media_url_too_long`. A `data:` URI is decoded and uploaded as a file, its caption as the text. A `CompositeContent` is sent part by part, a message each, in order, each part as it is sent alone; the result names the first message, a reply (`channel_data.thread_id`) is the first message's, and a part Discord refuses ends the send with its failure. A composite whose media is `invalid_media` or `media_url_too_long` fails before any of its parts is sent.
- Threading: outbound `channel_data.thread_id` (a message snowflake) becomes a reply reference; inbound reply references become `InboundMessage.thread_id`.
- Inbound parsing: `parse_discord_message(message, channel_id, bot_user_id=..., ignore_bots=True)` returns `InboundMessage | None` — the bot's own messages (and other bots, by default) are dropped, so echo hooks never loop. Metadata carries `guild_id`, `channel_id`, `channel_name`, `author_name`, `author_bot`, `message_id`. Override via `DiscordGatewaySource(..., parser=...)`.
- Reactions: `provider.send_reaction(channel_id, message_id, emoji)` outbound; inbound reaction add/remove events reach the source's `on_event` callback as normalized dicts (`action`, `emoji`, `user_id`, `message_id`, `channel_id`) — outside the message pipeline.
- Testing: `MockDiscordProvider` records `sent` and `reactions` without the `roomkit-providers` dependency. ABC: `DiscordProvider`.

Runnable example: `roomkit-examples/python/messaging/discord_bot.py`.

## Buzz (Nostr)

Buzz (Block's Nostr-based team workspace) follows the same source + provider pairing: `BuzzRelaySource` owns a `buzzkit.BuzzClient` — NIP-42 authentication plus a realtime channel subscription — and `BuzzProvider` reuses that client for outbound sends over the relay's HTTP bridge, so one Nostr identity serves both directions.

```python
from roomkit import BuzzChannel, RoomKit
from roomkit.providers.buzz import BuzzConfig, BuzzProvider
from roomkit.sources import BuzzRelaySource

config = BuzzConfig(
    relay_url="wss://your-community.communities.buzz.xyz",
    private_key="nsec1...",   # agent's Nostr secret (nsec or hex) — signs events, authenticates (NIP-42)
    ignore_own=True,          # drop the agent's own events (echo guard)
    auto_join=True,           # NIP-29 self-join (kind 9000, role=bot) on connect
    announce_presence=True,   # kind 20001 "online" on connect + periodic heartbeat
    auth_tag=None,            # optional NIP-OA owner attestation (buzzkit.compute_auth_tag)
)
source = BuzzRelaySource(config, channel_id="buzz-main", relay_channel_id="<channel-uuid>")
provider = BuzzProvider(source)  # sends through the source's client

kit = RoomKit()
kit.register_channel(BuzzChannel("buzz-main", provider=provider))
await kit.create_room(room_id="buzz-room")
await kit.attach_channel("buzz-room", "buzz-main", metadata={"buzz_channel_id": "<channel-uuid>"})
await kit.attach_source("buzz-main", source, auto_restart=True)  # connects + subscribes
```

Requires `pip install roomkit[buzz]` (installs `buzzkit`, a compiled wheel kept out of the aggregate extras). Hosted Buzz communities are closed relays: the agent's key must be a member first — claim an invite once with `buzzkit`'s `claim_invite`, then copy the channel UUID from the Buzz app.

- Recipient key `buzz_channel_id` resolves the target Buzz relay channel UUID at delivery time. Each source subscribes to a single relay channel — register one source per Buzz channel and bind each to its room.
- Capabilities: text only, `max_length=16384` (code points: any text cut to it fits the relay's 65,536 bytes of UTF-8), threading and reactions advertised.
- Inbound parsing: `parse_buzz_event(event, channel_id, own_pubkey=..., ignore_own=True)` converts a kind-9 Nostr event dict to an `InboundMessage` — sender pubkey becomes `sender_id`, the Nostr event id becomes `external_id` and `idempotency_key`, metadata carries `nostr_event_id`, `nostr_kind`, `buzz_channel_id`. Subscribe to other event kinds with `BuzzRelaySource(..., kinds=[...], parser=...)`.
- `provider.send(event, to=channel_uuid)` publishes a kind-9 channel message signed with the agent's key; the returned `ProviderResult.provider_message_id` is the Nostr event id. HTTP-bridge sends succeed even while the inbound WebSocket is mid-reconnect; the source reconnects with exponential backoff (1 s doubling to a 30 s cap), back to 1 s only after a connection that lasted 30 s, so a relay that accepts the AUTH and then closes is not retried every second.
- Testing: `MockBuzzProvider` records `sent` without the `buzzkit` dependency. ABC: `BuzzRelayProvider`.
- Presence: with `announce_presence=True` the source publishes kind-20001 `"online"` on connect, heartbeats every 30 s (surviving transient publish failures), and publishes `"offline"` on a deliberate `stop()` so the agent's dot flips immediately instead of lapsing by relay TTL. A `stop()` during the connection ends it at once (the auto-join's answer is not waited for), and the source reports no status after the stop.
- Owner control commands (`buzzkit>=0.3.0`): with `obey_owner_commands=True` (default), a kind-9 message whose trimmed content is exactly `!shutdown` / `!cancel` / `!rotate`, mentioning the agent and authored by the **proven** owner — the NIP-OA auth tag's Schnorr-verified attester, else `BuzzConfig.owner_pubkey` — is consumed before the pipeline (the AI never answers its own stop command). `!shutdown` stops the source gracefully; all commands reach the optional `on_owner_command` callback, which takes over the response when provided. No provable owner, or a non-owner author → the message flows normally (fail-closed). Replay-safe: a command issued before the source started is stale (relays replay recent history on every subscribe) — consumed without action; one issued during a disconnection is honored when the reconnect replays it.
- The relay is not trusted: `BuzzRelaySource` checks every event it hands over (id and Schnorr signature, `buzzkit.verify_event`) and drops one that does not verify, with a warning, before it can be a message, a reaction or an owner command.
- Failed sends never raise: `ProviderResult.error` is `buzz_not_ready`, `empty_message`, the relay's reason for an event it does not accept (`not_accepted` when it gives none), the bridge's HTTP error, or a failed request's words (its type's name when it has none). A `channel_data.thread_id` that is not a 64-hex Nostr event id is no reply: the message is sent on its own.
- A relay close with code 1008 means the community was deleted: the source ends in error (`community deleted (close 1008)`) instead of reconnecting; 1012 (graceful restart) reconnects promptly. A reaction's target is its last `e` tag (NIP-25).
- Inbound metadata carries `nostr_created_at` (unix seconds, the Nostr timestamp) so apps can tell live traffic from relay-history replay — used by `roomkit-examples/python/messaging/buzz_agent.py`'s echo guard.

Runnable example: `roomkit-examples/python/messaging/buzz_bot.py`.

### BuzzAgent — the lifecycle runner

`BuzzAgent` (`roomkit.providers.buzz`) turns a configured RoomKit app into a first-class Buzz agent: it attaches the sources (taking over their `on_owner_command`), installs SIGTERM/SIGINT handlers, optionally arms an `exit_after_inactivity` bound (seconds; default off; reaper on its own timer), and exits every stop cause — owner `!shutdown`, signal, inactivity, a source that ended by itself (close 1008, community deleted) — through one graceful path: `kit.close()` (presence `offline`, sockets closed). `run()` is single-shot, consumes the kit, and returns a `BuzzAgentStopCause` (`owner_shutdown` / `signal` / `inactivity` / `source_ended`); exit the process with code 0 so supervisors never restart an intentional stop.

```python
from roomkit.providers.buzz import BuzzAgent, BuzzConfig

config = BuzzConfig.from_env()   # BUZZ_PRIVATE_KEY (or NOSTR_PRIVATE_KEY) / BUZZ_RELAY_URL / BUZZ_AUTH_TAG — fail-closed
agent = BuzzAgent(kit, [source], exit_after_inactivity=7200)
cause = await agent.run()        # blocks until the owner, a signal, or idleness stops it
```

Runnable example: `roomkit-examples/python/messaging/buzz_agent.py`.

Buzz huddles (live voice calls in ephemeral channels) are handled by the voice subsystem, not this transport: `BuzzHuddleBackend` (`roomkit.voice.backends`) is a `VoiceBackend` carrying huddle Opus audio for a `RealtimeVoiceChannel`, and `BuzzHuddleWatcher` owns the announcement-to-call lifecycle, watching the parent channel for kind-48100 announcements (`KIND_HUDDLE_STARTED` / `huddle_announcement_parser` in `roomkit.sources`) and bridging each huddle. See `roomkit-examples/python/voice/assistants/buzz_voice_agent.py`.

## Microsoft Teams

Install `roomkit[teams]` or add `roomkit-providers>=0.2.0` to your RoomKit application.
Existing `roomkit.providers.teams.BotFrameworkTeamsProvider` imports delegate to the same connector.
Use `MockTeamsProvider` from the SDK for tests that only record sends.

```python
import asyncio
import json
import os
from roomkit.channels import TeamsChannel
from roomkit_providers.teams.botframework import BotFrameworkTeams, TeamsConfig, parse_teams_webhook

provider = BotFrameworkTeams(TeamsConfig(
    app_id=os.environ["TEAMS_APP_ID"],
    app_password=os.environ["TEAMS_APP_PASSWORD"],
))
teams = TeamsChannel("teams", provider=provider)

async def receive(body: bytes, authorization: str):
    if not await asyncio.to_thread(provider.verify_signature, body, authorization):
        raise PermissionError("Invalid Teams activity")
    payload = json.loads(body)
    await provider.save_conversation_reference(payload)
    return parse_teams_webhook(payload, channel_id="teams")
```

Map a failed check to HTTP 401 before saving a reference or routing any messages.
The store holds the address used for later replies. Pass your own `conversation_store`
for persistent references. See `roomkit-examples/python/messaging/teams_bot.py`.

## HTTP (Generic Webhook)

Install `roomkit-providers>=0.2.0` for outbound delivery and inbound parsing.
The SDK still supplies the channel, `HTTPProvider` and `MockHTTPProvider`.
Existing imports from `roomkit.providers.http` remain available.

```python
from roomkit import HTTPChannel
from roomkit.providers.http import parse_http_webhook
from roomkit_providers.http.webhook import HTTPProviderConfig, WebhookHTTP

config = HTTPProviderConfig(webhook_url="https://api.example.com/messages")
http = HTTPChannel("webhook", provider=WebhookHTTP(config))
```

Attach the channel with `metadata={"recipient_id": "user-123"}`. Authenticate
incoming requests in your application before calling
`parse_http_webhook(payload, channel_id="webhook")`. The parser does not
authenticate the sender. Use the SDK reader with the 0.2.0 wheel to keep
large integers exact in metadata and the original request. Recreate the
provider after changing its endpoint or credentials.

The configuration rejects private, loopback, link-local, reserved and
multicast addresses. DNS can change after validation. To check the address
at connection time, keep the SDK adapter and supply your own
`httpx2.AsyncBaseTransport`. This also works with `httpx2.MockTransport`
in tests. Every POST then goes through that transport. A transport built
on `httpx` raises `TypeError`.

```python
from roomkit.providers.http import HTTPProviderConfig, WebhookHTTPProvider

config = HTTPProviderConfig(webhook_url="https://api.example.com/messages")
provider = WebhookHTTPProvider(config, transport=my_transport)
```

Override `build_payload(event, to, text)` to change the request body and
`build_headers(body)` to sign the serialized body. The default uses the
configured headers and adds `X-RoomKit-Signature` (HMAC-SHA256) when
`secret` is set.

```python
class SlackWebhook(WebhookHTTP):
    def build_payload(self, event, to, text):
        return {"text": text}
```

## WebSocket

WebSocket channels don't use a provider — they handle connections directly:

```python
from roomkit import WebSocketChannel

ws = WebSocketChannel("ws-client")

# Register a connection — room_id says which conversation this socket is for
ws.register_connection("conn-1", on_receive_callback, room_id="room-1")

# In production, connect to the framework
await kit.connect_websocket("ws-client", "conn-1", send_fn, room_id="room-1")
await kit.disconnect_websocket("ws-client", "conn-1")
```

One channel instance can serve several rooms, so a connection has to say which
one it belongs to: the channel delivers a room's events only to the
connections registered for it. A client holding several conversations open on
one socket subscribes to the extra rooms rather than opening more sockets:

```python
kit.subscribe_websocket("ws-client", "conn-1", "room-2")
kit.unsubscribe_websocket("ws-client", "conn-1", "room-2")
```

`connect_websocket(..., organization_id=...)` reads the room with the
organization first (RFC §17.2): another organization's room raises
`RoomNotFoundError`, no connection is registered and no `channel_connected`
event is emitted.

The channel's own registry is synchronous and reads no room.
`register_connection(..., organization_id=...)` registers the connection for
the organization: a room of another organization, or of none, delivers
nothing to it, streamed or not, whatever it is subscribed to.
`subscribe()`, `unsubscribe()`, `unregister_connection()`,
`kit.subscribe_websocket()`, `kit.unsubscribe_websocket()` and
`kit.disconnect_websocket()` take `organization_id=` too, and a scoped call
on a connection that is not registered for that organization (another's,
an unscoped one, none) raises `ValueError` and changes nothing, as does a
scoped `register_connection()` of an id another organization holds. Unset,
the calls act as before. A registration that changes the organization of an
id still known, to none included, drops the rooms it was subscribed to, and
a connection evicted after repeated send failures is forgotten as
`unregister_connection()` forgets it. A stream under way sends only to the
registrations present when it started: an id registered again since, a
reconnection of the same organization included, gets neither the rest of
it nor its `stream_end`.

Connection ids are one namespace for every organization: generate them on
the host server (a UUID per socket), never take one a client chose. A
refused registration tells that an id is taken, as a refused room id does;
an id no client can choose tells nothing.

## Phone Number Utilities

```python
from roomkit.providers.sms import is_valid_phone, normalize_phone

is_valid_phone("+15551234567")   # True
normalize_phone("555-123-4567")  # "+15551234567"
```

## Delivery Status Tracking

Track delivery status for sent messages:

```python
from roomkit import DeliveryStatus

@kit.on_delivery_status
async def track_delivery(status: DeliveryStatus) -> None:
    if status.status == "failed":
        print(f"Message {status.message_id} failed: {status.error_message}")

# Process status webhooks from providers
await kit.process_delivery_status(status)
```

A send that can go out as several messages answers with its first message's id as `provider_message_id`, and every id sent, in order, in `metadata["sent_message_ids"]`: when it goes out whole, one message or many, and when it fails after a message went out. These are a Telegram text around a large code block, or a composite; a VoiceMeUp SMS in segments; a Messenger media and its caption, or a composite; a Discord composite; and a WhatsApp personal composite. A status webhook names each message by its own id.
