"""Microsoft Teams provider using the Bot Framework SDK."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, cast

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import RoomEvent
from roomkit.providers.http_errors import final_refusal
from roomkit.providers.teams.base import TeamsProvider
from roomkit.providers.teams.config import TeamsConfig
from roomkit.providers.teams.conversation_store import (
    ConversationReferenceStore,
    InMemoryConversationReferenceStore,
)
from roomkit.providers.teams.models import TeamsMember
from roomkit.providers.utils import extract_event_text as _extract_event_text

if TYPE_CHECKING:
    from botbuilder.core import BotFrameworkAdapter, TurnContext
    from botbuilder.schema import ConversationParameters

logger = logging.getLogger("roomkit.providers.teams")


class BotFrameworkTeamsProvider(TeamsProvider):
    """Send messages via the Microsoft Bot Framework SDK."""

    def __init__(
        self,
        config: TeamsConfig,
        *,
        conversation_store: ConversationReferenceStore | None = None,
    ) -> None:
        try:
            from botbuilder.core import BotFrameworkAdapter, BotFrameworkAdapterSettings
        except ImportError as exc:
            raise ImportError(
                "botbuilder-core is required for BotFrameworkTeamsProvider. "
                "Install it with: pip install roomkit[teams]"
            ) from exc

        self._config = config

        if config.uses_certificate_auth:
            from botframework.connector.auth import CertificateAppCredentials

            cert_kwargs: dict[str, Any] = {
                "app_id": config.app_id,
                "certificate_thumbprint": config.certificate_thumbprint,
                "certificate_private_key": config.certificate_private_key.get_secret_value(),  # ty: ignore[unresolved-attribute]
            }
            if config.tenant_id != "common":
                cert_kwargs["channel_auth_tenant"] = config.tenant_id
            if config.certificate_public:
                cert_kwargs["certificate_public"] = config.certificate_public

            credentials = CertificateAppCredentials(**cert_kwargs)
            settings = BotFrameworkAdapterSettings(  # nosec B106  # empty password intentional: cert auth used
                app_id=config.app_id,
                app_password="",
                app_credentials=credentials,
            )
        else:
            settings_kwargs: dict[str, Any] = {
                "app_id": config.app_id,
                "app_password": config.app_password.get_secret_value(),  # ty: ignore[unresolved-attribute]
            }
            if config.tenant_id != "common":
                settings_kwargs["channel_auth_tenant"] = config.tenant_id
            settings = BotFrameworkAdapterSettings(**settings_kwargs)

        self._adapter: BotFrameworkAdapter | None = BotFrameworkAdapter(settings)
        self._conversation_store: ConversationReferenceStore | None = (
            conversation_store or InMemoryConversationReferenceStore()
        )

    def _require_adapter(self) -> BotFrameworkAdapter:
        """Return the live adapter or raise if the provider has been closed."""
        if self._adapter is None:
            raise RuntimeError("BotFrameworkTeamsProvider has been closed")
        return self._adapter

    @property
    def conversation_store(self) -> ConversationReferenceStore:
        """The conversation reference store."""
        if self._conversation_store is None:
            raise RuntimeError("BotFrameworkTeamsProvider has been closed")
        return self._conversation_store

    async def get_member(
        self,
        activity: dict[str, Any],
        member_id: str,
    ) -> TeamsMember | None:
        """Read one member of the conversation an activity came from.

        Asks the activity's ``serviceUrl``, with this bot's credentials,
        through :meth:`TeamsInfo.get_member`: the team's roster when the
        activity names its team (``channelData.team``), else the
        conversation's, so personal, ``groupChat`` and ``channel``
        conversations alike.

        Args:
            activity: An activity :meth:`verify_signature` accepted, as the
                request body's JSON: its ``serviceUrl`` receives this bot's
                token.
            member_id: The member's Teams user id.

        Returns:
            The member, or None when the roster has none or the call fails.
        """
        from botbuilder.core.teams import TeamsInfo

        turn = await self._turn(activity)
        try:
            account = await TeamsInfo.get_member(turn, member_id)
        except Exception:
            logger.exception("Teams roster get_member failed: member=%s", member_id)
            return None
        if account is None:
            return None
        return _account_to_member(account)

    async def list_members(
        self,
        activity: dict[str, Any],
        *,
        max_count: int | None = None,
    ) -> list[TeamsMember]:
        """List the members of the conversation an activity came from.

        Reads the roster :meth:`get_member` reads, page by page.

        Args:
            activity: An activity :meth:`verify_signature` accepted, as the
                request body's JSON: its ``serviceUrl`` receives this bot's
                token.
            max_count: The most members to return; None reads every page.

        Returns:
            The members read, up to ``max_count``; when a page fails, those
            read before it.
        """
        from botbuilder.core.teams import TeamsInfo

        turn = await self._turn(activity)
        members: list[TeamsMember] = []
        continuation: str | None = None
        try:
            while True:
                # botbuilder's signature mistypes continuation_token as `str` (accepts
                # None) and the return as `List[...]` when it's a single object.
                page = cast(
                    "Any",
                    await TeamsInfo.get_paged_members(
                        turn,
                        continuation_token=continuation,  # ty: ignore[invalid-argument-type]
                    ),
                )
                for account in page.members or []:
                    members.append(_account_to_member(account))
                    if max_count is not None and len(members) >= max_count:
                        return members
                continuation = page.continuation_token
                if not continuation:
                    break
        except Exception:
            logger.exception("Teams roster list_members failed")
            return members
        return members

    async def _turn(self, activity: dict[str, Any]) -> TurnContext:
        """A botbuilder turn on ``activity``, holding what TeamsInfo reads: the
        activity, and a connector client for its ``serviceUrl`` with this
        bot's credentials."""
        from botbuilder.core import BotAdapter, TurnContext
        from botbuilder.schema import Activity

        adapter = self._require_adapter()
        parsed = Activity().deserialize(activity)
        turn = TurnContext(adapter, parsed)
        turn.turn_state[
            BotAdapter.BOT_CONNECTOR_CLIENT_KEY
        ] = await adapter.create_connector_client(parsed.service_url)
        return turn

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        text = self._extract_text(event)
        if not text:
            return final_refusal("empty_message", result_cls=ProviderResult)

        ref = await self.conversation_store.get(to)
        if ref is None:
            # A retry would meet the same unknown conversation.
            return final_refusal(
                "no_conversation_reference",
                {"conversation_id": to},
                result_cls=ProviderResult,
            )

        try:
            from botbuilder.schema import Activity, ConversationReference

            conv_ref = ConversationReference().deserialize(ref)
            message_id: str | None = None
            thread_id = event.channel_data.thread_id if event.channel_data else None

            async def _send_callback(turn_context: TurnContext) -> None:
                nonlocal message_id
                if thread_id:
                    # botbuilder sends a reply to the turn's activity, its id
                    # as replyToId: the thread's first message, not the
                    # continuation's random id.
                    turn_context.activity.id = thread_id
                response = await turn_context.send_activity(Activity(type="message", text=text))
                if response and response.id:
                    message_id = response.id

            t0 = time.monotonic()
            await self._require_adapter().continue_conversation(
                conv_ref,
                _send_callback,
                self._config.app_id,
            )
            send_ms = (time.monotonic() - t0) * 1000

            from roomkit.telemetry.noop import NoopTelemetryProvider

            _tel = getattr(self, "_telemetry", None) or NoopTelemetryProvider()
            _tel.record_metric(
                "roomkit.delivery.send_ms",
                send_ms,
                unit="ms",
                attributes={"provider": "BotFrameworkTeamsProvider"},
            )
        except Exception as exc:
            return ProviderResult(success=False, error=str(exc))

        return ProviderResult(success=True, provider_message_id=message_id)

    async def save_conversation_reference(self, activity_dict: dict[str, Any]) -> None:
        """Extract and store a ConversationReference from an inbound Activity dict."""
        from botbuilder.core import TurnContext
        from botbuilder.schema import Activity

        activity = Activity().deserialize(activity_dict)
        ref = TurnContext.get_conversation_reference(activity)
        conv_id = activity_dict.get("conversation", {}).get("id", "")
        if conv_id:
            await self.conversation_store.save(conv_id, ref.serialize())

    async def create_personal_conversation(
        self,
        service_url: str,
        user_id: str,
        *,
        tenant_id: str | None = None,
    ) -> str:
        """Create a 1:1 personal conversation with a user and store its reference.

        Use this to proactively message a Teams user by their AAD/Teams ID,
        even if the user has never messaged the bot.  The bot must be installed
        in the user's tenant for this to succeed.

        Args:
            service_url: The Bot Framework service URL for the tenant
                (e.g. ``"https://smba.trafficmanager.net/amer/"``).
                Available from a prior ``conversationUpdate`` Activity or
                from :func:`parse_teams_activity`.
            user_id: The AAD object ID or Teams user ID of the target user
                (e.g. ``"29:1abc-user-aad-id"``).
            tenant_id: Azure AD tenant ID.  Falls back to
                :attr:`TeamsConfig.tenant_id` if not provided.

        Returns:
            The conversation ID for the newly created 1:1 conversation.
            This ID can be used as the ``to`` parameter in :meth:`send`.

        Raises:
            RuntimeError: If the conversation could not be created.
        """
        from botbuilder.schema import (
            ChannelAccount,
            ConversationAccount,
            ConversationParameters,
            ConversationReference,
        )

        tid = tenant_id or self._config.tenant_id

        params = ConversationParameters(
            is_group=False,
            members=[ChannelAccount(id=user_id)],
            tenant_id=tid,
            bot=ChannelAccount(id=self._config.app_id),
        )

        conv_id = await self._create_conversation(service_url, params)
        if not conv_id:
            msg = f"Failed to create personal conversation with user {user_id}"
            raise RuntimeError(msg)

        # Build and store a conversation reference so send() works immediately
        ref = ConversationReference(
            service_url=service_url,
            channel_id="msteams",
            conversation=ConversationAccount(id=conv_id, is_group=False),
            bot=ChannelAccount(id=self._config.app_id),
        )
        await self.conversation_store.save(conv_id, ref.serialize())

        return str(conv_id)

    async def create_channel_conversation(
        self,
        service_url: str,
        channel_id: str,
        *,
        tenant_id: str | None = None,
    ) -> str:
        """Create a conversation in a Teams channel and store its reference.

        Use this to proactively message a Teams channel the bot has been
        installed in, even if no user has messaged the bot in that channel yet.

        Args:
            service_url: The Bot Framework service URL for the team
                (e.g. ``"https://smba.trafficmanager.net/amer/"``).
                Available from a prior ``conversationUpdate`` Activity or
                from :func:`parse_teams_activity`.
            channel_id: The Teams channel ID
                (e.g. ``"19:abc123@thread.tacv2"``).
            tenant_id: Azure AD tenant ID.  Falls back to
                :attr:`TeamsConfig.tenant_id` if not provided.

        Returns:
            The conversation ID for the newly created conversation.
            This ID can be used as the ``to`` parameter in :meth:`send`.

        Raises:
            RuntimeError: If the conversation could not be created.
        """
        from botbuilder.schema import (
            Activity,
            ChannelAccount,
            ConversationAccount,
            ConversationParameters,
            ConversationReference,
        )

        tid = tenant_id or self._config.tenant_id

        params = ConversationParameters(
            is_group=True,
            channel_data={"channel": {"id": channel_id}},
            tenant_id=tid,
            bot=ChannelAccount(id=self._config.app_id),
            activity=Activity(type="message", text=""),
        )

        conv_id = await self._create_conversation(service_url, params)
        if not conv_id:
            msg = f"Failed to create conversation in channel {channel_id}"
            raise RuntimeError(msg)

        # Build and store a conversation reference so send() works immediately
        ref = ConversationReference(
            service_url=service_url,
            channel_id="msteams",
            conversation=ConversationAccount(id=conv_id, is_group=True),
            bot=ChannelAccount(id=self._config.app_id),
        )
        await self.conversation_store.save(conv_id, ref.serialize())

        return str(conv_id)

    async def _create_conversation(
        self, service_url: str, params: ConversationParameters
    ) -> str | None:
        """Create a Teams conversation at ``service_url``: the id of the
        conversation the connector made, which botbuilder hands to the turn
        it runs on it, not to its caller."""
        from botbuilder.schema import ConversationReference

        created: list[str | None] = []

        async def _created(turn_context: TurnContext) -> None:
            created.append(turn_context.activity.conversation.id)

        await self._require_adapter().create_conversation(
            ConversationReference(service_url=service_url, channel_id="msteams"),
            _created,
            params,
        )
        return created[0] if created else None

    def verify_signature(
        self,
        payload: bytes,
        signature: str,
    ) -> bool:
        """Verify the Bot Framework's bearer token on a request.

        Accepts what botbuilder's ``BotFrameworkAdapter`` accepts: a token
        from the Bot Framework channel or from the Emulator, for this bot's
        app id, signed with a key Microsoft publishes and endorses for the
        activity's channel, within five minutes of its times; never a
        skill's. A channel's token must name the ``serviceUrl`` the body
        carries: the provider sends its replies, and its own token, to the
        service URL a stored conversation reference holds.

        Args:
            payload: The raw request body: the activity's JSON.
            signature: The ``Authorization`` header value
                (``Bearer <token>``), or the bare token.

        Returns:
            True if the token authenticates this body for this bot.

        Raises:
            ValueError: If PyJWT is not installed.
        """
        try:
            from roomkit.providers.teams._auth import verify_token
        except ImportError as exc:
            raise ValueError(
                "PyJWT[crypto] is required for Teams JWT verification. "
                "Install it with: pip install 'PyJWT[crypto]'"
            ) from exc

        token = signature.removeprefix("Bearer ").strip()
        return bool(token) and verify_token(token, payload, self._config.app_id)

    @staticmethod
    def _extract_text(event: RoomEvent) -> str:
        return _extract_event_text(event)

    async def close(self) -> None:
        self._adapter = None
        self._conversation_store = None


def _account_to_member(account: Any) -> TeamsMember:
    """Map a Teams ChannelAccount / TeamsChannelAccount into a TeamsMember."""
    teams_id = str(getattr(account, "id", "") or "")
    name = str(getattr(account, "name", "") or "")
    aad = getattr(account, "aad_object_id", None)
    email = getattr(account, "email", None)
    upn = getattr(account, "user_principal_name", None)
    # The member's role in Teams (``userRole``), not the Bot Framework's
    # ``role`` of an account, which names a user or a bot.
    role = getattr(account, "user_role", None)
    return TeamsMember(
        teams_user_id=teams_id,
        aad_object_id=aad if aad else None,
        name=name,
        email=email if email else None,
        user_principal_name=upn if upn else None,
        role=role if role else None,
    )
