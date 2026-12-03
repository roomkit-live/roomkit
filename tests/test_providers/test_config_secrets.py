"""A provider config never repeats its secret in the error that refuses it.

pydantic's ``ValidationError`` repeats the input it refused: a whole config's
input when a field is missing, a field's when its value is refused. A config
holding a secret would print it in clear in a log or a traceback, so each one
sets ``hide_input_in_errors``.

The configs are found, not listed: every roomkit module is imported, but one
whose optional dependency is absent, then every pydantic model of roomkit's
holding a secret is checked: a ``SecretStr``, ``SecretBytes`` or ``Secret[T]``
field, or a field holding a model that holds one. A config added later is
covered without a line here.
"""

from __future__ import annotations

import importlib
import pkgutil
import sys
import typing
from collections.abc import Iterator

import pytest
from pydantic import BaseModel, Secret, SecretBytes, SecretStr, ValidationError

import roomkit

_SECRET = "sk-never-printed"
_SECRET_TYPES = (SecretStr, SecretBytes, Secret)


def _holds_a_secret(annotation: object, seen: frozenset[type] = frozenset()) -> bool:
    """A secret type, a model with a field holding one, or a union, a
    container or an ``Annotated`` of either."""
    kind = typing.get_origin(annotation) or annotation
    if isinstance(kind, type) and issubclass(kind, _SECRET_TYPES):
        return True
    if isinstance(kind, type) and issubclass(kind, BaseModel) and kind not in seen:
        fields = kind.model_fields.values()
        if any(_holds_a_secret(field.annotation, seen | {kind}) for field in fields):
            return True
    return any(_holds_a_secret(argument, seen) for argument in typing.get_args(annotation))


def _secret_fields(model: type[BaseModel]) -> list[str]:
    return [n for n, f in model.model_fields.items() if _holds_a_secret(f.annotation)]


def _an_absent_dependency(error: BaseException | None) -> bool:
    """A module missing that is not roomkit's: an optional dependency."""
    if not isinstance(error, ModuleNotFoundError):
        return False
    return not (error.name or "").startswith("roomkit")


def _skip_a_package_missing_a_dependency(package: str) -> None:
    """``walk_packages`` calls this while the import of *package* fails."""
    error = sys.exc_info()[1]
    if not _an_absent_dependency(error):
        raise ImportError(f"{package} does not import") from error


def _import_every_module() -> None:
    for module in pkgutil.walk_packages(
        roomkit.__path__, "roomkit.", onerror=_skip_a_package_missing_a_dependency
    ):
        try:
            importlib.import_module(module.name)
        except ModuleNotFoundError as missing:
            if not _an_absent_dependency(missing):
                raise


def _models(base: type[BaseModel] = BaseModel) -> Iterator[type[BaseModel]]:
    for model in base.__subclasses__():
        yield model
        yield from _models(model)


def _configs_holding_a_secret() -> list[type[BaseModel]]:
    _import_every_module()
    found = {
        f"{model.__module__}.{model.__qualname__}": model
        for model in _models()
        if model.__module__.startswith("roomkit.") and _secret_fields(model)
    }
    return [found[path] for path in sorted(found)]


_CONFIGS = _configs_holding_a_secret()


def test_the_walk_finds_the_configs() -> None:
    """An empty walk would only skip the test below, which CI does not flag."""
    assert _CONFIGS


@pytest.mark.parametrize("config", _CONFIGS, ids=lambda c: c.__qualname__)
def test_a_refused_config_does_not_repeat_its_secret(config: type[BaseModel]) -> None:
    """A key written with a trailing comma (``api_key = os.environ["KEY"],``)
    is a tuple: its field refuses it, and any other required field left out
    is missing. Neither error repeats the key; both still name their field."""
    fields = _secret_fields(config)
    with pytest.raises(ValidationError) as refused:
        config.model_validate({field: (_SECRET,) for field in fields})

    assert _SECRET not in str(refused.value)
    assert _SECRET not in repr(refused.value)
    assert all(field in str(refused.value) for field in fields)
