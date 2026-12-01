"""Tests for BotFrameworkTeamsProvider.verify_signature()."""

from __future__ import annotations

import json
import sys
import time
from typing import Any
from unittest.mock import MagicMock, patch

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

from roomkit.providers.teams import bot_framework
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


# Where the test's metadata says the signing keys are.
KEYS_URL = "https://login.botframework.com/v1/.well-known/keys"


@pytest.fixture(scope="module")
def signing_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture
def microsoft(monkeypatch: pytest.MonkeyPatch, signing_key: rsa.RSAPrivateKey) -> None:
    """Microsoft's metadata, served with no network: each OpenID
    configuration names the JWKS (``jwks_uri``), which holds the key."""
    published = json.loads(RSAAlgorithm.to_jwk(signing_key.public_key()))
    published.update(kid="k1", use="sig")
    documents: dict[str, Any] = {
        url: {"issuer": "https://api.botframework.com", "jwks_uri": KEYS_URL}
        for url in bot_framework._OPENID_CONFIGURATIONS
    }
    documents[KEYS_URL] = {"keys": [published]}
    monkeypatch.setattr(bot_framework, "_fetch_json", documents.__getitem__)


def _token(key: rsa.RSAPrivateKey, **claims: Any) -> str:
    body = {
        "iss": "https://api.botframework.com",
        "aud": "test-app-id",
        "exp": int(time.time()) + 600,
        **claims,
    }
    return jwt.encode(body, key, algorithm="RS256", headers={"kid": "k1"})


class TestTeamsSignatureVerification:
    """Tests for BotFrameworkTeamsProvider.verify_signature()."""

    # A token signed with the key the configuration's JWKS publishes is
    # verified, from the header or bare. The keys were read from the
    # configuration itself, which holds none: every token was refused.
    @pytest.mark.usefixtures("microsoft")
    def test_a_token_signed_with_the_published_key_is_verified(
        self, signing_key: rsa.RSAPrivateKey
    ) -> None:
        provider = _make_provider()
        token = _token(signing_key)

        assert provider.verify_signature(b"ignored", f"Bearer {token}") is True
        assert provider.verify_signature(b"ignored", token) is True

    @pytest.mark.usefixtures("microsoft")
    @pytest.mark.parametrize(
        "claims",
        [
            {"aud": "another-app"},
            {"exp": int(time.time()) - 600},
            {"iss": "https://issuer.example"},
        ],
        ids=["another-audience", "expired", "unknown-issuer"],
    )
    def test_a_token_not_for_this_bot_is_refused(
        self, signing_key: rsa.RSAPrivateKey, claims: dict[str, Any]
    ) -> None:
        provider = _make_provider()

        assert (
            provider.verify_signature(b"ignored", f"Bearer {_token(signing_key, **claims)}")
            is False
        )

    @pytest.mark.usefixtures("microsoft")
    def test_a_token_signed_with_another_key_is_refused(self) -> None:
        provider = _make_provider()
        other = rsa.generate_private_key(public_exponent=65537, key_size=2048)

        assert provider.verify_signature(b"ignored", f"Bearer {_token(other)}") is False

    def test_verify_empty_token(self) -> None:
        provider = _make_provider()

        assert provider.verify_signature(b"ignored", "") is False

    def test_verify_invalid_jwt(self) -> None:
        provider = _make_provider()

        assert provider.verify_signature(b"ignored", "Bearer invalid.jwt.token") is False

    def test_verify_no_pyjwt(self) -> None:
        provider = _make_provider()

        # Setting a sys.modules entry to None causes ``import jwt`` to raise
        # ImportError, which verify_signature converts to ValueError.
        with patch.dict(sys.modules, {"jwt": None}), pytest.raises(ValueError, match="PyJWT"):
            provider.verify_signature(b"ignored", "Bearer some.jwt.token")
