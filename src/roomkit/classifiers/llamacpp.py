"""Managed System One classification with llama.cpp (RFC §6.8).

Install ``roomkit[llamacpp]`` to run a model through roomkit-providers.
The first question or :meth:`LlamaCppClassifier.start` loads the model.
Call :meth:`LlamaCppClassifier.close` to stop the local server.
"""

from __future__ import annotations

from collections.abc import Mapping
from importlib import import_module
from typing import Protocol

from roomkit.classifiers.base import Answers, Classifier, Question, State
from roomkit.providers._url_refusal import validate_environment_proxies
from roomkit.providers.llamacpp.config import LlamaCppConfig


class _ManagedClassifier(Protocol):
    async def start(self) -> None: ...
    async def classify(self, state: State, questions: Mapping[str, Question]) -> Answers: ...
    async def close(self) -> None: ...


class LlamaCppClassifier(Classifier):
    """Run a decision model locally through llama.cpp, with nothing to install or start.

    The model is a GGUF decision model llama.cpp serves on ``/v1/systemone``,
    LiquidAI's d1 among them. Some decision models (vllm-d3, laya, clef,
    d1-omni) read their whole prompt in one batch: give them a
    ``--ubatch-size`` and ``--batch-size`` that hold it, through
    ``extra_args``.

    Example::

        from roomkit import LlamaCppClassifier
        from roomkit.providers.llamacpp import LlamaCppConfig

        classifier = LlamaCppClassifier(LlamaCppConfig(model="LiquidAI/d1-2B-GGUF:Q8_0"))

    Args:
        config: The model and how to run it, as for ``LlamaCppAIProvider``;
            ``max_tokens`` and ``enable_thinking`` do not apply.
        timeout: Seconds a call may take once the server runs, before
            ``ClassifierError``. The start has its own, ``startup_timeout``.
    """

    def __init__(self, config: LlamaCppConfig, *, timeout: float = 30.0) -> None:
        validate_environment_proxies()
        path = "roomkit_providers.classifiers.llamacpp"
        try:
            module = import_module(path)
        except ModuleNotFoundError as exc:
            if exc.name not in {"roomkit_providers", "roomkit_providers.classifiers", path}:
                raise
            raise ImportError(
                "LlamaCppClassifier requires roomkit-providers. "
                "Install it with pip install roomkit[llamacpp]"
            ) from exc
        self._classifier: _ManagedClassifier = module.LlamaCppClassifier(config, timeout=timeout)

    async def start(self) -> None:
        """Load the model before the first question. Safe to call more than once."""
        validate_environment_proxies()
        await self._classifier.start()

    async def classify(self, state: State, questions: Mapping[str, Question]) -> Answers:
        return await self._classifier.classify(state, questions)

    async def close(self) -> None:
        """Stop the managed server."""
        await self._classifier.close()
