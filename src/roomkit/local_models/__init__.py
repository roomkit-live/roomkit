"""Deprecated imports for roomkit_providers.local_models."""

from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports

try:
    from roomkit_providers.local_models import (
        KINDS,
        KITTEN_V08_VOICES,
        KOKORO_V1_VOICES,
        LOCAL_MODELS,
        MODELS_DIR_ENV,
        SHERPA_ONNX_DENOISER,
        SHERPA_ONNX_STT,
        SHERPA_ONNX_TTS,
        SHERPA_ONNX_VAD,
        SMART_TURN,
        FromLocalModel,
        LocalModel,
        ModelDownloadError,
        ModelFile,
        ModelNotDownloadedError,
        default_models_dir,
        download_local_model,
        find_local_model,
        is_downloaded,
        list_local_models,
        local_model_config,
        local_model_dir,
    )
except ModuleNotFoundError as exc:
    if exc.name not in {"roomkit_providers", "roomkit_providers.local_models"}:
        raise
    raise ModuleNotFoundError(
        "Local models require roomkit-providers>=0.31.0. "
        "Install it and switch to roomkit_providers.local_models.",
        name=exc.name,
    ) from exc

__all__ = [
    "KINDS",
    "KITTEN_V08_VOICES",
    "KOKORO_V1_VOICES",
    "LOCAL_MODELS",
    "MODELS_DIR_ENV",
    "SHERPA_ONNX_DENOISER",
    "SHERPA_ONNX_STT",
    "SHERPA_ONNX_TTS",
    "SHERPA_ONNX_VAD",
    "SMART_TURN",
    "FromLocalModel",
    "LocalModel",
    "ModelDownloadError",
    "ModelFile",
    "ModelNotDownloadedError",
    "default_models_dir",
    "download_local_model",
    "find_local_model",
    "is_downloaded",
    "list_local_models",
    "local_model_config",
    "local_model_dir",
]

_deprecate_provider_exports(
    globals(), {name: f"roomkit_providers.local_models.{name}" for name in __all__}
)
