"""Microsoft Teams provider using the Bot Framework SDK."""

from __future__ import annotations

import json
import logging
import time
import urllib.request
from typing import TYPE_CHECKING, Any, cast

from roomkit.models.delivery import ProviderResult
from roomkit.models.event import RoomEvent
from roomkit.providers.teams.base import TeamsProvider
from roomkit.providers.teams.config import TeamsConfig
from roomkit.providers.teams.conversation_store import (
    ConversationReferenceStore,
    InMemoryConversationReferenceStore,
)
from roomkit.providers.teams.models import TeamsMember
from roomkit.providers.utils import extract_event_text as _extract_event_text

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from botbuilder.core import BotFrameworkAdapter, TurnContext

logger = logging.getLogger("roomkit.providers.teams")

# Where the Bot Framework publishes its OpenID configurations, each naming
# the JWKS (``jwks_uri``) that holds the keys its tokens are signed with.
_OPENID_CONFIGURATIONS = (
    "https://login.botframework.com/v1/.well-known/openidconfiguration",
    "https://login.microsoftonline.com/botframework.com/v2.0/.well-known/openid-configuration",
)

# The longest wait, in seconds, for one of those documents.
_METADATA_TIMEOUT = 10.0


def _fetch_json(url: str) -> Any:
    """The JSON document at ``url``: an OpenID configuration or a JWKS."""
    with urllib.request.urlopen(url, timeout=_METADATA_TIMEOUT) as response:  # nosec B310  # fixed https URLs, or the jwks_uri they name
        return json.load(response)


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
                cert_kwargs["public_certificate"] = config.certificate_public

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

    async def process_inbound(
        self,
        payload: dict[str, Any],
        auth_header: str,
        on_turn: Callable[[TurnContext], Awaitable[None]],
    ) -> None:
        """Validate the activity's JWT and dispatch ``on_turn`` with a TurnContext.

        Delegates to :meth:`BotFrameworkAdapter.process_activity`, which
        performs JWT validation, constructs a connector client for the
        activity's ``serviceUrl``, and invokes the callback inside a
        fully-populated turn.
        """
        from botbuilder.schema import Activity

        adapter = self._require_adapter()
        # ``BotFrameworkAdapter.parse_request`` accepts an ``Activity`` or an
        # aiohttp Request — never a raw dict. Deserialize here so callers can
        # hand us the JSON payload as the framework receives it on the wire.
        activity = Activity().deserialize(payload)
        try:
            await adapter.process_activity(activity, auth_header, on_turn)
        except PermissionError:
            raise
        except Exception as exc:
            # Bot Framework's auth failures surface as plain ``Exception``
            # subclasses; surface them as PermissionError so HTTP layers
            # can map cleanly to 401.
            message = str(exc).lower()
            if "unauthorized" in message or "auth" in message or "token" in message:
                raise PermissionError(str(exc)) from exc
            raise

    async def get_member(
        self,
        turn_context: TurnContext,
        member_id: str,
    ) -> TeamsMember | None:
        """Resolve a single member via the Teams roster API.

        Uses :meth:`TeamsInfo.get_member`, which falls back from the team-scoped
        endpoint to the conversation-scoped one — works for personal,
        ``groupChat``, and ``channel`` conversation types alike. The
        team-scoped :meth:`TeamsInfo.get_team_member` only handles activities
        inside a Teams team.
        """
        from botbuilder.core.teams import TeamsInfo

        try:
            account = await TeamsInfo.get_member(turn_context, member_id)
        except Exception:
            logger.exception("Teams roster get_member failed: member=%s", member_id)
            return None
        if account is None:
            return None
        return _account_to_member(account)

    async def list_members(
        self,
        turn_context: TurnContext,
        *,
        max_count: int | None = None,
    ) -> list[TeamsMember]:
        """List participants via paginated roster calls."""
        from botbuilder.core.teams import TeamsInfo

        members: list[TeamsMember] = []
        continuation: str | None = None
        try:
            while True:
                # botbuilder's signature mistypes continuation_token as `str` (accepts
                # None) and the return as `List[...]` when it's a single object.
                page = cast(
                    "Any",
                    await TeamsInfo.get_paged_members(
                        turn_context,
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

    async def send(self, event: RoomEvent, to: str) -> ProviderResult:
        text = self._extract_text(event)
        if not text:
            return ProviderResult(success=False, error="empty_message")

        ref = await self.conversation_store.get(to)
        if ref is None:
            return ProviderResult(
                success=False,
                error="no_conversation_reference",
                metadata={"conversation_id": to},
            )

        try:
            from botbuilder.schema import Activity, ConversationReference

            conv_ref = ConversationReference().deserialize(ref)
            message_id: str | None = None

            async def _send_callback(turn_context: TurnContext) -> None:
                nonlocal message_id
                activity_kwargs: dict[str, Any] = {"type": "message", "text": text}
                if event.channel_data and event.channel_data.thread_id:
                    activity_kwargs["reply_to_id"] = event.channel_data.thread_id
                response = await turn_context.send_activity(Activity(**activity_kwargs))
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

        response = await self._require_adapter().create_conversation(
            ConversationReference(service_url=service_url),
            params,  # ty: ignore[invalid-argument-type]
        )

        if not response or not response.id:
            msg = f"Failed to create personal conversation with user {user_id}"
            raise RuntimeError(msg)

        conv_id = response.id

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

        response = await self._require_adapter().create_conversation(
            ConversationReference(service_url=service_url),
            params,  # ty: ignore[invalid-argument-type]
        )

        if not response or not response.id:
            msg = f"Failed to create conversation in channel {channel_id}"
            raise RuntimeError(msg)

        conv_id = response.id

        # Build and store a conversation reference so send() works immediately
        ref = ConversationReference(
            service_url=service_url,
            channel_id="msteams",
            conversation={"id": conv_id, "isGroup": True},
            bot=ChannelAccount(id=self._config.app_id),
        )
        await self.conversation_store.save(conv_id, ref.serialize())

        return str(conv_id)

    def verify_signature(
        self,
        payload: bytes,
        signature: str,
    ) -> bool:
        """Verify a Bot Framework JWT bearer token.

        Validates the JWT from the ``Authorization: Bearer <token>`` header
        using Microsoft's OpenID Connect metadata and signing keys.

        Requires the ``PyJWT`` and ``cryptography`` packages::

            pip install PyJWT cryptography

        Args:
            payload: Raw request body bytes (unused — Bot Framework signs
                the token, not the payload).
            signature: The full ``Authorization`` header value, including
                the ``Bearer `` prefix, OR just the raw JWT token.

        Returns:
            True if the JWT is valid (signature, issuer, audience, expiry).

        Raises:
            ValueError: If required dependencies are missing.
        """
        try:
            import jwt
        except ImportError as exc:
            raise ValueError(
                "PyJWT[crypto] is required for Teams JWT verification. "
                "Install it with: pip install 'PyJWT[crypto]'"
            ) from exc

        token = signature.removeprefix("Bearer ").strip()
        if not token:
            return False
        try:
            key_id = jwt.get_unverified_header(token).get("kid")
        except jwt.PyJWTError:
            return False

        # Allowed issuers for Bot Framework v3.1 and v3.2
        allowed_issuers = {
            "https://api.botframework.com",
            "https://sts.windows.net/d6d49420-f39b-4df7-a1dc-d59a935871db/",
            "https://login.microsoftonline.com/d6d49420-f39b-4df7-a1dc-d59a935871db/v2.0",
            f"https://sts.windows.net/{self._config.tenant_id}/",
            f"https://login.microsoftonline.com/{self._config.tenant_id}/v2.0",
        }

        for openid_url in _OPENID_CONFIGURATIONS:
            try:
                # The keys are in the JWKS the configuration names, not in
                # the configuration itself.
                keys = jwt.PyJWKSet.from_dict(_fetch_json(_fetch_json(openid_url)["jwks_uri"]))
                signing_key = next(key for key in keys.keys if key.key_id == key_id)
                claims = jwt.decode(
                    token,
                    signing_key.key,
                    algorithms=["RS256"],
                    audience=self._config.app_id,
                    options={"verify_exp": True},
                )
                issuer = claims.get("iss", "")
                if issuer in allowed_issuers:
                    return True
            except Exception:  # nosec B112  # intentional: try next OpenID endpoint
                continue

        return False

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
    role = getattr(account, "role", None)
    return TeamsMember(
        teams_user_id=teams_id,
        aad_object_id=aad if aad else None,
        name=name,
        email=email if email else None,
        user_principal_name=upn if upn else None,
        role=role if role else None,
    )
