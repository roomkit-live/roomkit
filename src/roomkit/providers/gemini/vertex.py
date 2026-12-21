"""Gemini chat in a configured Vertex AI project and region."""

from __future__ import annotations

import unicodedata

from pydantic import SecretStr, field_validator

from roomkit.providers._native_chat import NativeChatProvider
from roomkit.providers.gemini.ai import GeminiAIProvider
from roomkit.providers.gemini.config import GeminiConfig

_MAX_LABELS = 64
_MAX_LABEL_LENGTH = 63


_LETTER_CATEGORIES = frozenset({"Ll", "Lo"})
"""Lowercase letters and the caseless letters of scripts without case (CJK,
Arabic, Hebrew): what "lowercase letters, international characters allowed"
comes to. Uppercase, titlecase and modifier letters are out."""


def _label_letter(char: str) -> bool:
    return unicodedata.category(char) in _LETTER_CATEGORIES


def _label_char_ok(char: str) -> bool:
    """One character of a label key or value, by Google's rules: a lowercase
    letter in any script, a decimal digit, ``_`` or ``-``."""
    return char in "_-" or _label_letter(char) or unicodedata.category(char) == "Nd"


def _check_label(key: str, value: str) -> None:
    """Refuse a label Google would refuse, naming the key that is wrong."""
    if not 1 <= len(key) <= _MAX_LABEL_LENGTH:
        raise ValueError(f"label key {key!r}: 1 to {_MAX_LABEL_LENGTH} characters, got {len(key)}")
    if not _label_letter(key[0]):
        raise ValueError(f"label key {key!r} must start with a lowercase letter")
    if not all(_label_char_ok(c) for c in key):
        raise ValueError(
            f"label key {key!r}: only lowercase letters, digits, '_' and '-' are allowed"
        )
    if len(value) > _MAX_LABEL_LENGTH:
        raise ValueError(
            f"label {key!r}: value is {len(value)} characters, at most {_MAX_LABEL_LENGTH}"
        )
    if not all(_label_char_ok(c) for c in value):
        raise ValueError(
            f"label {key!r}: value {value!r} may only contain lowercase letters, "
            "digits, '_' and '-'"
        )


class GeminiVertexConfig(GeminiConfig):
    """Gemini-on-Vertex configuration.

    Subclasses :class:`GeminiConfig`, inheriting every generation field
    (``model``, ``max_tokens``, ``thinking_level``) so the two
    cannot drift. There is no API key on Vertex: the caller is authenticated
    either by an explicit service-account key or, failing that, by Application
    Default Credentials — the standard Google chain
    (``gcloud auth application-default login``, ``GOOGLE_APPLICATION_CREDENTIALS``,
    workload identity).
    """

    api_key: SecretStr | None = None
    """Optional and unused on Vertex — the identity comes from
    ``service_account_json`` or from ADC, never from a key on the request."""

    project: str
    """Google Cloud project id that hosts the Vertex AI API."""

    location: str
    """Vertex region — **required, no default**. Pin it to keep data in-region
    for residency (e.g. ``"northamerica-northeast1"`` for Montréal,
    ``"europe-west1"``). A default like ``"global"`` could route out of region
    and defeat the whole point, so the choice is made explicit."""

    service_account_json: SecretStr | None = None
    """A service-account key file's contents, as JSON, authenticating **as**
    that account instead of as the process.

    ADC answers "who is this machine", which is the wrong question wherever one
    deployment serves several projects: the ambient identity belongs to whoever
    runs the server, so a caller naming someone else's project gets
    ``PERMISSION_DENIED`` no matter what it puts in ``project``. Passing a key
    here makes the identity travel with the configuration, which is what lets
    one process serve one project per tenant.

    ``None`` keeps the ADC chain, which stays right for a single-project
    deployment and for local development."""

    impersonate_service_account: str | None = None
    """Email of a service account to **borrow** instead of holding its key.

    The identity a caller needs and the secret it holds are separate problems,
    and organizations increasingly forbid the second: Google enforces
    ``constraints/iam.disableServiceAccountKeyCreation`` by default on recent
    organizations, so a project owner cannot hand out a key even when willing.
    Here the owner instead grants this deployment's own identity
    ``roles/iam.serviceAccountTokenCreator`` on one of their service accounts,
    and Vertex is called as that account with short-lived tokens nobody ever
    downloads — revocable from their side, in one command, without telling us.

    Combines with the fields above rather than replacing them: the borrowing
    identity is ``service_account_json`` when set, otherwise ADC."""

    labels: dict[str, str] | None = None
    """Per-request labels for Google's billing report, e.g. ``{"tenant": "acme"}``.

    Vertex attaches them to every ``generateContent`` call and Cloud Billing
    groups the charges by them, which is how one project's Gemini spend is
    attributed to the tenants or partners it serves. Metadata only: no quota,
    no limit, no effect on the answer. The report runs 24 to 48 hours behind,
    so it is never a source of truth for what a caller consumed — meter that
    from the usage each response reports.

    Constant for the life of the provider, like ``project``: a provider serves
    one channel, a channel one agent, an agent one tenant. Google's label rules
    are enforced here so a bad label fails at configuration rather than on the
    first request: at most 64 labels; keys 1 to 63 characters starting with a
    lowercase letter, values 0 to 63; lowercase letters, digits, ``_`` and
    ``-`` only (international characters allowed). The Gemini Developer API
    refuses the field outright, which is why it lives on this config alone."""

    @field_validator("labels")
    @classmethod
    def _check_labels(cls, labels: dict[str, str] | None) -> dict[str, str] | None:
        if labels is None:
            return None
        if len(labels) > _MAX_LABELS:
            raise ValueError(
                f"labels: at most {_MAX_LABELS} labels per request, got {len(labels)}"
            )
        for key, value in labels.items():
            _check_label(key, value)
        return labels


class GeminiVertexProvider(GeminiAIProvider):
    """Use the native Vertex client with the Gemini model catalog."""

    def __init__(self, config: GeminiVertexConfig) -> None:
        NativeChatProvider.__init__(self, config, GeminiVertexConfig, "vertex", "GeminiVertex")
