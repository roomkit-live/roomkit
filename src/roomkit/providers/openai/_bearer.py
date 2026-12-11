"""The credential an OpenAI-compatible provider hands the SDK: its key, or a
host's source of renewable bearer tokens (``OpenAIConfig.token_source``).

The SDK asks a callable ``api_key`` before each try of each request, retries
included, and sends what it returns as the bearer token. ``BearerTokens`` is
that callable: it asks the host's source, refuses what is no token, or no
valid header value, before anything is sent, and keeps the tokens it handed
out so a failure never repeats one.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING

from roomkit.providers.ai.base import ProviderError

if TYPE_CHECKING:
    from roomkit.providers.openai.config import OpenAIConfig

REDACTED = "[***]"
"""What stands for a token in a failure."""

_SHORTEST_REDACTED = 8
"""Tokens shorter than this are not searched for in a failure: a short string
would blank ordinary words of the message, and no bearer token is that short."""

_TOKENS_KEPT = 8
"""The latest tokens a provider redacts: concurrent requests each hold one,
and a token older than these has long been replaced."""

_UNSENT_KEY = "unsent"
"""The SDK's key when a configured ``Authorization`` header replaces the token
and the config has no key: the SDK refuses a client without one, and the
header wins over it on every request."""

_GAVE_NOTHING = "the token source gave no token"

_NO_HEADER_VALUE = "the token source gave a token that is not a valid HTTP header value"


class BearerTokens:
    """A host's token source as the SDK's ``api_key``: asked before each try.

    A source that raises, or returns anything but a non-empty string, fails
    the request before it is sent, finally: a :class:`ProviderError` it raised
    keeps its words, any other failure reads as "the token source gave no
    token". So does a token that is no valid header value (one read from a
    file with its line break), its failure naming the fault, never the token.
    Each token handed out is kept (the latest few) for :meth:`redacted`.
    """

    def __init__(self, source: Callable[[], Awaitable[str]], *, provider: str) -> None:
        self._source = source
        self._provider = provider
        self._sent: deque[str] = deque(maxlen=_TOKENS_KEPT)

    async def __call__(self) -> str:
        try:
            token = await self._source()
        except ProviderError as exc:
            raise self._refusal(str(exc.args[0]) if exc.args else _GAVE_NOTHING) from exc
        except Exception as exc:
            raise self._refusal(_GAVE_NOTHING) from exc
        if not isinstance(token, str) or not token:
            raise self._refusal(_GAVE_NOTHING)
        fault = _header_fault(token)
        if fault is not None:
            raise self._refusal(f"{_NO_HEADER_VALUE}: {fault}")
        if token not in self._sent:
            self._sent.append(token)
        return token

    def _refusal(self, message: str) -> ProviderError:
        """A request that was never sent: final, and before the request."""
        return ProviderError(
            message,
            retryable=False,
            provider=self._provider,
            context_overflow=False,
            before_request=True,
        )

    def redacted(self, text: str) -> str:
        """*text* with every token handed out replaced by ``[***]``."""
        for token in sorted(self._sent, key=len, reverse=True):
            if len(token) >= _SHORTEST_REDACTED:
                text = text.replace(token, REDACTED)
        return text

    def held_in(self, error: BaseException) -> bool:
        """Whether *error*, or an exception its traceback shows (its causes,
        its contexts, those of a group), repeats a token handed out."""
        pending = [error]
        seen: set[int] = set()
        while pending:
            current = pending.pop()
            if id(current) in seen:
                continue
            seen.add(id(current))
            if any(self.redacted(text) != text for text in _shown_of(current)):
                return True
            pending.extend(_linked(current))
        return False

    def kept_out_of(self, error: ProviderError) -> bool:
        """Remove the tokens from *error*'s message, in place; whether there
        was one to remove."""
        if not error.args or not isinstance(error.args[0], str):
            return False
        message = self.redacted(error.args[0])
        if message == error.args[0]:
            return False
        error.args = (message, *error.args[1:])
        return True


def _header_fault(token: str) -> str | None:
    """What keeps *token* from being an HTTP header value, or ``None``: a
    value is visible ASCII, with spaces only inside it (RFC 9110 §5.5)."""
    if token != token.strip():
        return "it starts or ends with whitespace"
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in token):
        return "it holds a control character"
    if not token.isascii():
        return "it holds a character outside visible ASCII"
    return None


def _shown_of(error: BaseException) -> list[str]:
    """What a traceback or a log line shows of *error* itself."""
    notes = getattr(error, "__notes__", None)
    shown = [str(note) for note in notes] if isinstance(notes, list) else []
    return [str(error), repr(error), *shown]


def _linked(error: BaseException) -> list[BaseException]:
    """The exceptions chained to *error*, and those it groups."""
    linked = [link for link in (error.__cause__, error.__context__) if link is not None]
    if isinstance(error, BaseExceptionGroup):
        linked.extend(error.exceptions)
    return linked


def has_authorization(headers: Mapping[str, str] | None) -> bool:
    """Whether *headers* carry an ``Authorization`` header, in any case."""
    return any(name.lower() == "authorization" for name in headers or {})


def sdk_credential(
    config: OpenAIConfig, headers: Mapping[str, str] | None, *, provider: str
) -> tuple[str | BearerTokens, BearerTokens | None]:
    """The ``api_key`` the SDK client is built with, and the token source
    behind it when there is one.

    The config's token source, unless *headers* (the client's default
    headers) carry an ``Authorization``, which replaces any token: the source
    is then not asked. Else the config's key, never a fallback for a source
    that fails.
    """
    source = getattr(config, "token_source", None)
    if source is not None and not has_authorization(headers):
        tokens = BearerTokens(source, provider=provider)
        return tokens, tokens
    key = config.api_key
    return (key.get_secret_value() if key is not None else _UNSENT_KEY), None
