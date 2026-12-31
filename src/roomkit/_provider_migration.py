"""Keep old imports usable without loading optional providers on startup."""

from __future__ import annotations

import sys
import warnings
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any


def _connection_note(name: str) -> str:
    if name == "PersonaPlexRealtimeProvider":
        return (
            " Install roomkit-providers>=0.23.0 and pass "
            "PersonaPlexConfig(server_url=...) to the provider."
        )
    if name == "RimeRealtimeProvider":
        return (
            " Install roomkit-providers>=0.23.0 and pass "
            "RimeRealtimeConfig(api_key=...) to the provider."
        )
    if name in {"AnamConfig", "AnamAvatarProvider", "AnamRealtimeProvider"}:
        return " Install roomkit-providers[anam]>=0.23.0."
    if name in {"DeepgramAgentProvider", "ElevenLabsRealtimeProvider"}:
        config = name.removesuffix("Provider") + "Config"
        arguments = (
            "api_key=..., agent_id=..." if name == "ElevenLabsRealtimeProvider" else "api_key=..."
        )
        return (
            f" Install roomkit-providers>=0.22.0 and pass {config}({arguments}) to the provider."
        )
    if name in {
        "GeminiLiveProvider",
        "OpenAIRealtimeProvider",
        "OpenAILiveProvider",
        "XAIRealtimeProvider",
        "QwenLiveProvider",
    }:
        config = name.removesuffix("Provider") + "Config"
        return (
            f" Install roomkit-providers>=0.21.0 and pass {config}(api_key=...) to the provider."
        )
    if name == "Qwen3ASRConfig":
        return ' Select with SherpaOnnxSTTConfig.from_local_model("qwen3-asr-0.6b-int8").'
    if name in {
        "RedisDeliveryBackend",
        "RedisRealtimeBackend",
        "RedisStatusBackend",
        "RedisTurnBackend",
    }:
        return " Keep the old import while sharing a Redis connection via client=."
    if name in {"PostgresAdvisoryLockManager", "PostgresKnowledgeSource", "PostgresStore"}:
        return " Keep the old import while sharing an asyncpg pool via pool=."
    return ""


def deprecate_provider_exports(namespace: dict[str, Any], replacements: dict[str, str]) -> None:
    """Warn on public access to migrated names, including lazy exports.

    Warn before loading a lazy export so tools can report its replacement
    even when the optional package is missing.
    """
    package = namespace["__name__"]
    previous = namespace.get("__getattr__")
    bound = {name: namespace.pop(name) for name in replacements if name in namespace}

    def resolve(name: str) -> object:
        if target := replacements.get(name):
            # A from-import checks the attribute in importlib before reading it
            # in the application. Only the latter should produce a warning.
            caller = sys._getframe(1).f_globals.get("__name__", "")
            if caller.partition(".")[0] not in {"importlib", "roomkit", "roomkit_providers"}:
                owner = target.removesuffix(".available_models()")
                module, _, symbol = owner.rpartition(".")
                call = f" and call {symbol}.available_models()" if owner != target else ""
                warnings.warn(
                    f"{package}.{name} is deprecated and will be removed in a future release. "
                    f"Use 'from {module} import {symbol}'{call} instead.{_connection_note(name)}",
                    FutureWarning,
                    stacklevel=2,
                )
        if name in bound:
            return bound[name]
        if previous is not None:
            return previous(name)
        raise AttributeError(f"module {package!r} has no attribute {name!r}")

    namespace["__getattr__"] = resolve


def require_provider_adapters() -> None:
    """Check the installed binding only after loading an optional provider.

    Before 0.6, client= delegated back to RoomKit and webhooks did not
    accept transport=. Upgrading just the base SDK can leave that wheel in place.
    """
    from roomkit_providers import __version__

    major, minor, *_ = __version__.split(".")
    if (int(major), int(minor)) < (0, 6):
        raise ImportError(
            f"This operation requires roomkit-providers>=0.6.0 (installed {__version__}). "
            "Run python -m pip install --upgrade 'roomkit-providers>=0.6.0'."
        )


@contextmanager
def require_console_provider() -> Generator[None]:
    """Explain the optional terminal dependency without masking unrelated failures."""
    try:
        yield
    except ImportError as exc:
        module = exc.name or ""
        if module not in {
            "roomkit_providers",
            "roomkit_providers.console",
            "rich",
            "prompt_toolkit",
        } and not module.startswith("roomkit_providers.console."):
            raise
        raise ImportError(
            "Install 'roomkit-providers[console]>=0.29.0' for terminal rendering."
        ) from exc


@contextmanager
def require_voice_transport(extra: str = "") -> Generator[None]:
    """Report an absent or older provider without masking a broken driver."""
    try:
        yield
    except ImportError as exc:
        modules = {"roomkit_providers", "roomkit_providers.voice"}
        if extra == "fastrtc":
            modules.add("roomkit_providers.webrtc")
        if exc.name not in modules:
            raise
        minimum = "0.19.0" if extra == "fastrtc" else "0.17.0"
        package = "roomkit-providers" + (f"[{extra}]" if extra else "") + f">={minimum}"
        raise ImportError(
            f"This transport requires {package}. Run python -m pip install --upgrade '{package}'."
        ) from exc


@contextmanager
def require_realtime_client(minimum: str = "0.21.0") -> Generator[None]:
    """Only intercept a missing compatibility package or an outdated wheel."""
    try:
        yield
    except ModuleNotFoundError as exc:
        if exc.name not in {
            "roomkit_providers",
            "roomkit_providers.realtime",
            "roomkit_providers.realtime._compat",
            "roomkit_providers.realtime._compat.deepgram",
            "roomkit_providers.realtime._compat.elevenlabs",
            "roomkit_providers.realtime._compat.personaplex",
            "roomkit_providers.realtime._compat.rime",
            "roomkit_providers.anam",
        }:
            raise
        raise ImportError(
            f"Realtime speech requires roomkit-providers>={minimum}. "
            f"Run python -m pip install --upgrade 'roomkit-providers>={minimum}'."
        ) from exc


@contextmanager
def require_video_provider(extra: str, *, minimum: str = "0.24.0") -> Generator[None]:
    """Point video users at the matching extra when the adapter is missing."""
    try:
        yield
    except ImportError as exc:
        if exc.name not in {"roomkit_providers", "roomkit_providers.video"}:
            raise
        package = f"roomkit-providers[{extra}]" if extra else "roomkit-providers"
        raise ImportError(
            f"Video adapters require roomkit-providers>={minimum}. "
            f"Run python -m pip install --upgrade '{package}>={minimum}'."
        ) from exc


@contextmanager
def require_stream_provider(module: str, extra: str = "") -> Generator[None]:
    """Identify absent streaming adapters without hiding driver failures."""
    try:
        yield
    except ImportError as exc:
        package = "roomkit_providers"
        missing = {package, f"{package}.{module.split('.')[0]}", f"{package}.{module}"}
        if exc.name not in missing:
            raise
        dependency = "roomkit-providers" + (f"[{extra}]" if extra else "") + ">=0.28.0"
        raise ImportError(
            f"Requires {dependency}. Run python -m pip install --upgrade '{dependency}'."
        ) from exc


@contextmanager
def require_vendor_package(*, minimum: str = "0.32.0") -> Generator[None]:
    """Keep the optional package check local to concrete settings and clients."""
    message = (
        f"These settings and adapters require roomkit-providers>={minimum}. "
        f"Run python -m pip install --upgrade 'roomkit-providers>={minimum}'."
    )
    try:
        from roomkit_providers import __version__ as version
    except ImportError as exc:
        if exc.name != "roomkit_providers":
            raise
        raise ImportError(message) from exc
    if tuple(map(int, version.split(".")[:2])) < tuple(map(int, minimum.split(".")[:2])):
        raise ImportError(f"{message} Installed version: {version}.")
    yield
