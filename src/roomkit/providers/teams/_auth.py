"""The check of the bearer token on a request the Bot Framework sends a bot.

It accepts what botbuilder's ``BotFrameworkAdapter`` (4.17) accepts for a
bot on the public cloud with no skill: a token from the Bot Framework
channel or from the Emulator, signed with a key Microsoft publishes and
endorses for the activity's channel, within five minutes of its times. A
channel's token names the service URL its activity came from, and the body
must name the same: the provider sends its replies, and its own token, to
the service URL a conversation reference stores.
"""

from __future__ import annotations

import json
import math
import time
import urllib.request
from typing import Any

import jwt

# The Bot Framework channel's issuer, and the OpenID configuration naming its keys.
CHANNEL_ISSUER = "https://api.botframework.com"
CHANNEL_OPENID_CONFIGURATION = "https://login.botframework.com/v1/.well-known/openidconfiguration"

# The Emulator's issuers (the Azure AD tenants it gets tokens from), and the
# OpenID configuration naming their keys: botbuilder's lists.
EMULATOR_ISSUERS = frozenset(
    {
        "https://sts.windows.net/d6d49420-f39b-4df7-a1dc-d59a935871db/",
        "https://login.microsoftonline.com/d6d49420-f39b-4df7-a1dc-d59a935871db/v2.0",
        "https://sts.windows.net/f8cdef31-a31e-4b4a-93e4-5f571e91255a/",
        "https://login.microsoftonline.com/f8cdef31-a31e-4b4a-93e4-5f571e91255a/v2.0",
        "https://sts.windows.net/72f988bf-86f1-41af-91ab-2d7cd011db47/",
        "https://sts.windows.net/cab8a31a-1906-4287-a0d8-4eef66b95f6e/",
        "https://login.microsoftonline.us/cab8a31a-1906-4287-a0d8-4eef66b95f6e/v2.0",
        "https://login.microsoftonline.us/f8cdef31-a31e-4b4a-93e4-5f571e91255a/",
        "https://login.microsoftonline.us/f8cdef31-a31e-4b4a-93e4-5f571e91255a/v2.0",
    }
)
EMULATOR_OPENID_CONFIGURATION = (
    "https://login.microsoftonline.com/common/v2.0/.well-known/openid-configuration"
)

# The clock skew tolerated on a token's times, in seconds.
CLOCK_TOLERANCE = 300

# The longest wait, in seconds, for an OpenID configuration or a JWKS.
METADATA_TIMEOUT = 10.0

# How long fetched keys are kept, and how soon a key id they lack may fetch
# them again, in seconds: botbuilder's.
KEYS_LIFETIME = 24 * 3600.0
UNKNOWN_KEY_RETRY = 3600.0

# The keys each OpenID configuration named, with when they were fetched.
_published: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_clock = time.monotonic

# The app id a skill names when it calls with no credentials.
_ANONYMOUS_SKILL = "AnonymousSkill"


def _fetch_json(url: str) -> Any:
    """The JSON document at ``url``: an OpenID configuration or a JWKS."""
    with urllib.request.urlopen(url, timeout=METADATA_TIMEOUT) as response:  # nosec B310  # fixed https URLs, or the jwks_uri they name
        return json.load(response)


def verify_token(token: str, body: bytes, app_id: str) -> bool:
    """Whether ``token`` authenticates ``body`` as a request to the bot ``app_id``."""
    activity = _activity(body)
    try:
        unverified = jwt.decode(token, options={"verify_signature": False})
    except jwt.PyJWTError:
        return False
    if activity is None or _is_skill(unverified):
        return False
    issuer = unverified.get("iss")
    try:
        if issuer == CHANNEL_ISSUER:
            claims = _verified(token, CHANNEL_OPENID_CONFIGURATION, activity)
            return claims.get("aud") == app_id and claims.get("serviceurl") == activity.get(
                "serviceUrl"
            )
        if issuer in EMULATOR_ISSUERS:
            claims = _verified(token, EMULATOR_OPENID_CONFIGURATION, activity)
            return "ver" in claims and _caller(claims) == app_id
    # Whatever fails (the network, a document, a key, the token) refuses the
    # request: a check that cannot finish never accepts.
    except Exception:
        return False
    return False


def _activity(body: bytes) -> dict[str, Any] | None:
    """The activity the body holds, or None when it holds no JSON object."""
    try:
        activity = json.loads(body)
    except ValueError:
        return None
    return activity if isinstance(activity, dict) else None


def _verified(token: str, configuration: str, activity: dict[str, Any]) -> dict[str, Any]:
    """The token's claims, once its key, the key's endorsement, its
    signature and its times are checked; raises at the first that fails."""
    key = _signing_key(configuration, jwt.get_unverified_header(token).get("kid"))
    endorsements = key.get("endorsements")
    channel = activity.get("channelId")
    if endorsements and channel and channel not in endorsements:
        raise jwt.InvalidKeyError(f"the signing key is not endorsed for {channel!r}")
    return jwt.decode(
        token,
        jwt.PyJWK(key).key,
        algorithms=["RS256"],
        leeway=CLOCK_TOLERANCE,
        options={"verify_aud": False},
    )


def _signing_key(configuration: str, key_id: str | None) -> dict[str, Any]:
    """The published key ``key_id``, from the keys fetched within a day; a
    key id they lack fetches them again, at most once an hour."""
    fetched_at, keys = _published.get(configuration, (-math.inf, []))
    if _clock() - fetched_at > KEYS_LIFETIME:
        fetched_at, keys = _fetch_keys(configuration)
    key = _find(keys, key_id)
    if key is None and _clock() - fetched_at > UNKNOWN_KEY_RETRY:
        fetched_at, keys = _fetch_keys(configuration)
        key = _find(keys, key_id)
    if key is None:
        raise jwt.InvalidKeyError(f"no published key has the id {key_id!r}")
    return key


def _fetch_keys(configuration: str) -> tuple[float, list[dict[str, Any]]]:
    """The keys in the JWKS the configuration names, kept with the time."""
    keys = _fetch_json(_fetch_json(configuration)["jwks_uri"])["keys"]
    _published[configuration] = (_clock(), keys)
    return _published[configuration]


def _find(keys: list[dict[str, Any]], key_id: str | None) -> dict[str, Any] | None:
    """The key whose ``kid`` is ``key_id``; a token naming none has none."""
    if key_id is None:
        return None
    return next((key for key in keys if key.get("kid") == key_id), None)


def _caller(claims: dict[str, Any]) -> Any:
    """The app id that asked for the token: ``appid`` in a version 1.0
    token (or one with no version), ``azp`` in a 2.0 one, else None."""
    version = claims.get("ver")
    if not version or version == "1.0":
        return claims.get("appid")
    if version == "2.0":
        return claims.get("azp")
    return None


def _is_skill(claims: dict[str, Any]) -> bool:
    """Whether the token is a skill's (another bot calling this one), which
    botbuilder refuses when no claims validator is configured."""
    if claims.get("appid") == _ANONYMOUS_SKILL:
        return True
    audience = claims.get("aud")
    if "ver" not in claims or not audience or audience == CHANNEL_ISSUER:
        return False
    caller = _caller(claims)
    return bool(caller) and caller != audience
