"""The messaging providers whose HTTP client RoomKit builds on httpx2, each
built as an integrator builds it, for the tests that walk all of them
(RMK-2376): the proxy environment they build under, and the transport
failures they turn into a result.

Each builds its client when it is built; ``close()`` closes it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from roomkit.providers.elasticemail import ElasticEmailConfig, ElasticEmailProvider
from roomkit.providers.http import HTTPProviderConfig, WebhookHTTPProvider
from roomkit.providers.messenger import FacebookMessengerProvider, MessengerConfig
from roomkit.providers.sendgrid import SendGridConfig, SendGridProvider
from roomkit.providers.sinch import SinchConfig, SinchSMSProvider
from roomkit.providers.telegram import TelegramBotProvider, TelegramConfig
from roomkit.providers.telnyx import (
    TelnyxConfig,
    TelnyxRCSConfig,
    TelnyxRCSProvider,
    TelnyxSMSProvider,
)
from roomkit.providers.twilio import (
    TwilioConfig,
    TwilioRCSConfig,
    TwilioRCSProvider,
    TwilioSMSProvider,
)
from roomkit.providers.voicemeup import VoiceMeUpConfig, VoiceMeUpSMSProvider

NUMBER = "+15550001111"

MESSAGING_PROVIDERS: dict[str, Callable[[], Any]] = {
    "twilio-sms": lambda: TwilioSMSProvider(
        TwilioConfig(account_sid="AC1", auth_token="t", from_number=NUMBER)
    ),
    "twilio-rcs": lambda: TwilioRCSProvider(
        TwilioRCSConfig(account_sid="AC1", auth_token="t", messaging_service_sid="MG1")
    ),
    "telnyx-sms": lambda: TelnyxSMSProvider(TelnyxConfig(api_key="k", from_number=NUMBER)),
    "telnyx-rcs": lambda: TelnyxRCSProvider(TelnyxRCSConfig(api_key="k", agent_id="agent")),
    "sinch-sms": lambda: SinchSMSProvider(
        SinchConfig(service_plan_id="sp", api_token="t", from_number=NUMBER)
    ),
    "voicemeup-sms": lambda: VoiceMeUpSMSProvider(
        VoiceMeUpConfig(username="u", auth_token="t", from_number=NUMBER)
    ),
    "sendgrid": lambda: SendGridProvider(SendGridConfig(api_key="k", from_email="a@example.com")),
    "elasticemail": lambda: ElasticEmailProvider(
        ElasticEmailConfig(api_key="k", from_email="a@example.com")
    ),
    "messenger": lambda: FacebookMessengerProvider(MessengerConfig(page_access_token="t")),
    "telegram": lambda: TelegramBotProvider(TelegramConfig(bot_token="t")),
    # A public address written as one: the config resolves a name, and the
    # tests run without a network.
    "webhook-http": lambda: WebhookHTTPProvider(
        HTTPProviderConfig(webhook_url="https://93.184.215.14/hook")
    ),
}
