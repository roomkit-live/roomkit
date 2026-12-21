"""Classifiers: narrow, typed questions answered with probabilities (RFC §6.8)."""

from typing import TYPE_CHECKING

from roomkit._lazy import lazy_exports
from roomkit._provider_migration import deprecate_provider_exports as _deprecate_provider_exports
from roomkit.classifiers.base import (
    Answer,
    Answers,
    ChoiceAnswer,
    ChoiceQuestion,
    Classifier,
    ClassifierError,
    Question,
    ScoreAnswer,
    ScoreQuestion,
    State,
    YesNoAnswer,
    YesNoQuestion,
    check_answers,
)
from roomkit.classifiers.llm import LLMClassifier
from roomkit.classifiers.mock import MockClassifier

if TYPE_CHECKING:
    from roomkit.classifiers.gemini import GeminiClassifier
    from roomkit.classifiers.jev import JevClassifier
    from roomkit.classifiers.llamacpp import LlamaCppClassifier
    from roomkit.classifiers.openai import OpenAIClassifier
    from roomkit.classifiers.system_one import SystemOneClassifier
else:
    __getattr__ = lazy_exports(
        __name__,
        {
            "GeminiClassifier": "roomkit.classifiers.gemini",
            "JevClassifier": "roomkit.classifiers.jev",
            "LlamaCppClassifier": "roomkit.classifiers.llamacpp",
            "OpenAIClassifier": "roomkit.classifiers.openai",
            "SystemOneClassifier": "roomkit.classifiers.system_one",
        },
    )

__all__ = [
    "Answer",
    "Answers",
    "ChoiceAnswer",
    "ChoiceQuestion",
    "Classifier",
    "ClassifierError",
    "GeminiClassifier",
    "JevClassifier",
    "LLMClassifier",
    "LlamaCppClassifier",
    "MockClassifier",
    "OpenAIClassifier",
    "Question",
    "ScoreAnswer",
    "ScoreQuestion",
    "State",
    "SystemOneClassifier",
    "YesNoAnswer",
    "YesNoQuestion",
    "check_answers",
]

_deprecate_provider_exports(
    globals(),
    {
        "GeminiClassifier": "roomkit_providers.classifiers.gemini.GeminiClassifier",
        "JevClassifier": "roomkit_providers.classifiers.jev.JevClassifier",
        "LlamaCppClassifier": "roomkit_providers.classifiers.llamacpp.LlamaCppClassifier",
        "OpenAIClassifier": "roomkit_providers.classifiers.openai.OpenAIClassifier",
        "SystemOneClassifier": "roomkit_providers.classifiers.system_one.SystemOneClassifier",
    },
)
