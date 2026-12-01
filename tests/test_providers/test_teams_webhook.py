"""Tests for BotFrameworkTeamsProvider.verify_signature().

The provider accepts the requests botbuilder's ``BotFrameworkAdapter``
accepts: each expected verdict below is the adapter's own on the same token
and body (botbuilder-core 4.17.1, ``JwtTokenValidation.authenticate_request``).
"""

from __future__ import annotations

import io
import json
import sys
import time
import urllib.request
from typing import Any
from unittest.mock import MagicMock, patch

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

from roomkit.providers.teams import _auth
from roomkit.providers.teams.config import TeamsConfig


def _config(**overrides: Any) -> TeamsConfig:
    defaults: dict[str, Any] = {
        "app_id": "test-app-id",
        "app_password": "test-app-password",
    }
    defaults.update(overrides)
    return TeamsConfig(**defaults)


def _make_provider(config: TeamsConfig | None = None) -> Any:
    """Create a BotFrameworkTeamsProvider with mocked botbuilder dependency.

    The BotFrameworkTeamsProvider constructor imports from ``botbuilder.core``
    at runtime, so we patch those modules in ``sys.modules`` before importing
    the class.
    """
    cfg = config or _config()

    mock_core = MagicMock()
    mock_schema = MagicMock()

    with patch.dict(
        sys.modules,
        {
            "botbuilder": MagicMock(),
            "botbuilder.core": mock_core,
            "botbuilder.schema": mock_schema,
        },
    ):
        from roomkit.providers.teams.bot_framework import BotFrameworkTeamsProvider

        provider = BotFrameworkTeamsProvider(cfg)

    return provider


# Where the test's OpenID configurations say the signing keys are.
KEYS_URL = "https://login.botframework.com/v1/.well-known/keys"
SERVICE_URL = "https://smba.trafficmanager.net/amer/"
CHANNEL = "https://api.botframework.com"
EMULATOR = "https://sts.windows.net/d6d49420-f39b-4df7-a1dc-d59a935871db/"


@pytest.fixture(scope="module")
def signing_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


class Microsoft:
    """Microsoft's metadata, served with no network: every OpenID
    configuration names the JWKS (``jwks_uri``), which holds the key three
    times: k1 endorsed for msteams, k2 for webchat only, k3 with no
    endorsements. ``now`` is the check's clock, in seconds."""

    def __init__(self, signing_key: rsa.RSAPrivateKey) -> None:
        public = json.loads(RSAAlgorithm.to_jwk(signing_key.public_key()))
        self.jwks = {
            "keys": [
                {**public, "kid": "k1", "use": "sig", "endorsements": ["msteams"]},
                {**public, "kid": "k2", "use": "sig", "endorsements": ["webchat"]},
                {**public, "kid": "k3", "use": "sig"},
            ]
        }
        self.asked: list[str] = []
        self.now = 1000.0

    def urlopen(self, url: str, timeout: float | None = None) -> io.BytesIO:
        self.asked.append(url)
        configuration = {"issuer": "https://issuer.example", "jwks_uri": KEYS_URL}
        return io.BytesIO(json.dumps(self.jwks if url == KEYS_URL else configuration).encode())

    @property
    def key_fetches(self) -> int:
        return self.asked.count(KEYS_URL)


@pytest.fixture
def microsoft(monkeypatch: pytest.MonkeyPatch, signing_key: rsa.RSAPrivateKey) -> Microsoft:
    served = Microsoft(signing_key)
    monkeypatch.setattr(urllib.request, "urlopen", served.urlopen)
    monkeypatch.setattr(_auth, "_published", {})
    monkeypatch.setattr(_auth, "_clock", lambda: served.now)
    return served


def _token(key: rsa.RSAPrivateKey, kid: str = "k1", **claims: Any) -> str:
    body = {
        "iss": CHANNEL,
        "aud": "test-app-id",
        "exp": int(time.time()) + 600,
        "serviceurl": SERVICE_URL,
        **claims,
    }
    body = {name: value for name, value in body.items() if value is not None}
    return jwt.encode(body, key, algorithm="RS256", headers={"kid": kid})


def _emulator(**claims: Any) -> dict[str, Any]:
    """The claims of an Emulator's token for the bot."""
    return {"iss": EMULATOR, "serviceurl": None, "ver": "1.0", "appid": "test-app-id", **claims}


def _body(service_url: str = SERVICE_URL) -> bytes:
    activity = {"type": "message", "channelId": "msteams", "serviceUrl": service_url}
    return json.dumps(activity).encode()


NOW = int(time.time())
# (claims, signing key id, body's serviceUrl, the adapter's verdict)
ADAPTER_VERDICTS = {
    "channel-token": ({}, "k1", SERVICE_URL, True),
    "service-url-not-the-body's": ({}, "k1", "https://attacker.example/", False),
    "no-service-url-claim": ({"serviceurl": None}, "k1", SERVICE_URL, False),
    "key-endorsed-for-another-channel": ({}, "k2", SERVICE_URL, False),
    "key-without-endorsements": ({}, "k3", SERVICE_URL, True),
    "expired-within-the-clock-tolerance": ({"exp": NOW - 120}, "k1", SERVICE_URL, True),
    "expired": ({"exp": NOW - 600}, "k1", SERVICE_URL, False),
    "another-bot's-audience": ({"aud": "another-app"}, "k1", SERVICE_URL, False),
    "unknown-issuer": ({"iss": "https://issuer.example"}, "k1", SERVICE_URL, False),
    "issuer-of-the-configured-tenant": (
        {"iss": "https://sts.windows.net/tenant-1/"},
        "k1",
        SERVICE_URL,
        False,
    ),
    "channel-token-with-a-version": (
        {"ver": "1.0", "appid": "test-app-id"},
        "k1",
        SERVICE_URL,
        True,
    ),
    "skill-token": ({"ver": "1.0", "appid": "another-app"}, "k1", SERVICE_URL, False),
    "emulator-v1": (_emulator(), "k1", SERVICE_URL, True),
    "emulator-v1-without-audience": (_emulator(aud=None), "k1", SERVICE_URL, True),
    "emulator-v2": (_emulator(ver="2.0", appid=None, azp="test-app-id"), "k1", SERVICE_URL, True),
    "emulator-for-another-app": (_emulator(appid="another-app"), "k1", SERVICE_URL, False),
    "emulator-for-another-bot": (_emulator(aud="another-app"), "k1", SERVICE_URL, False),
    "emulator-anonymous-skill": (_emulator(appid="AnonymousSkill"), "k1", SERVICE_URL, False),
    "emulator-without-version": (_emulator(ver=None), "k1", SERVICE_URL, False),
    "emulator-unknown-version": (_emulator(ver="3.0"), "k1", SERVICE_URL, False),
    "emulator-key-endorsed-for-another-channel": (_emulator(), "k2", SERVICE_URL, False),
}


class TestTeamsSignatureVerification:
    """Tests for BotFrameworkTeamsProvider.verify_signature()."""

    # Before, the check read only the token's signature, issuer, audience
    # and expiry: it accepted a token whose service URL the body changed,
    # a key endorsed for another channel, a skill's token, an Emulator's
    # token for another app; it refused a token within the adapter's five
    # minutes of clock tolerance.
    @pytest.mark.usefixtures("microsoft")
    @pytest.mark.parametrize(
        ("claims", "kid", "service_url", "accepted"),
        ADAPTER_VERDICTS.values(),
        ids=ADAPTER_VERDICTS.keys(),
    )
    def test_a_request_is_accepted_as_the_bot_framework_adapter_accepts_it(
        self,
        signing_key: rsa.RSAPrivateKey,
        claims: dict[str, Any],
        kid: str,
        service_url: str,
        accepted: bool,
    ) -> None:
        provider = _make_provider(_config(tenant_id="tenant-1"))
        token = _token(signing_key, kid, **claims)

        assert provider.verify_signature(_body(service_url), f"Bearer {token}") is accepted

    @pytest.mark.usefixtures("microsoft")
    def test_a_bare_token_is_read_as_the_header(self, signing_key: rsa.RSAPrivateKey) -> None:
        provider = _make_provider()

        assert provider.verify_signature(_body(), _token(signing_key)) is True

    @pytest.mark.usefixtures("microsoft")
    @pytest.mark.parametrize("body", [b"not json", b"[]"], ids=["not-json", "not-an-object"])
    def test_a_body_that_holds_no_activity_is_refused(
        self, signing_key: rsa.RSAPrivateKey, body: bytes
    ) -> None:
        provider = _make_provider()

        assert provider.verify_signature(body, f"Bearer {_token(signing_key)}") is False

    @pytest.mark.usefixtures("microsoft")
    def test_a_token_signed_with_another_key_is_refused(self) -> None:
        provider = _make_provider()
        other = rsa.generate_private_key(public_exponent=65537, key_size=2048)

        assert provider.verify_signature(_body(), f"Bearer {_token(other)}") is False

    # Before, every check fetched the OpenID configuration and the JWKS.
    def test_the_keys_are_fetched_once_a_day(
        self, microsoft: Microsoft, signing_key: rsa.RSAPrivateKey
    ) -> None:
        provider = _make_provider()
        header = f"Bearer {_token(signing_key)}"

        assert provider.verify_signature(_body(), header) is True
        assert provider.verify_signature(_body(), header) is True
        assert microsoft.key_fetches == 1

        microsoft.now += _auth.KEYS_LIFETIME + 1
        assert provider.verify_signature(_body(), header) is True
        assert microsoft.key_fetches == 2

    def test_a_key_id_the_keys_lack_fetches_them_again_at_most_once_an_hour(
        self, microsoft: Microsoft, signing_key: rsa.RSAPrivateKey
    ) -> None:
        provider = _make_provider()
        unknown = f"Bearer {_token(signing_key, kid='k9')}"
        assert provider.verify_signature(_body(), f"Bearer {_token(signing_key)}") is True

        assert provider.verify_signature(_body(), unknown) is False
        assert microsoft.key_fetches == 1

        microsoft.now += _auth.UNKNOWN_KEY_RETRY + 1
        assert provider.verify_signature(_body(), unknown) is False
        assert microsoft.key_fetches == 2

    def test_verify_empty_token(self) -> None:
        provider = _make_provider()

        assert provider.verify_signature(_body(), "") is False

    def test_verify_invalid_jwt(self) -> None:
        provider = _make_provider()

        assert provider.verify_signature(_body(), "Bearer invalid.jwt.token") is False

    def test_verify_no_pyjwt(self, monkeypatch: pytest.MonkeyPatch) -> None:
        provider = _make_provider()
        # PyJWT missing: the check's module cannot load, which
        # verify_signature reports as ValueError.
        monkeypatch.delitem(sys.modules, "roomkit.providers.teams._auth", raising=False)
        monkeypatch.setitem(sys.modules, "jwt", None)

        with pytest.raises(ValueError, match="PyJWT"):
            provider.verify_signature(_body(), "Bearer some.jwt.token")
