"""Tests for the release-gate model catalog check (``scripts/check_models.py``).

The script is what stops a release shipping a stale catalog, so its own logic
has to be trustworthy — a check that cries wolf gets skipped, and one that
never fires is decoration. Every test here runs offline against a synthetic
upstream payload; the network path is exercised only through a stubbed opener.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from roomkit_providers.local_models import ModelFile, find_local_model

from roomkit.providers.ai.base import ModelInfo, ModelPricing

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_models.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_models", _SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    # Registered before exec: @dataclass resolves the string annotations that
    # `from __future__ import annotations` produces via sys.modules, and raises
    # on a module that isn't there yet.
    sys.modules["check_models"] = module
    spec.loader.exec_module(module)
    return module


check_models = _load_script()


def _upstream(
    model_id: str,
    *,
    context: int = 200_000,
    created: int = 1_000,
    pricing: dict[str, str] | None = None,
    output_modalities: list[str] | None = None,
) -> dict[str, Any]:
    """One upstream record, shaped like OpenRouter's ``/api/v1/models`` items."""
    record: dict[str, Any] = {
        "id": model_id,
        "name": model_id,
        "created": created,
        "context_length": context,
        "architecture": {
            "input_modalities": ["text"],
            "output_modalities": output_modalities or ["text"],
        },
    }
    if pricing is not None:
        record["pricing"] = pricing
    return record


def _priced(**rates: float) -> ModelPricing:
    """Short-hand: ``_priced(input=3.0)`` builds ``input_per_million=3.0``."""
    fields: dict[str, Any] = {f"{name}_per_million": value for name, value in rates.items()}
    return ModelPricing(verified=date(2026, 8, 5), **fields)


def _catalog(monkeypatch: pytest.MonkeyPatch, *models: ModelInfo) -> str:
    """Register a provider with an offline catalogue and return its import path."""
    name = f"_fake_catalog_{len(models)}_{id(models)}"
    module = ModuleType(name)

    class Provider:
        @staticmethod
        def available_models() -> list[ModelInfo]:
            return list(models)

    module.Provider = Provider  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, name, module)
    return name + ".Provider"


def _check(
    module_name: str,
    upstream: list[dict[str, Any]],
    *,
    track_new: bool = True,
    modality: str = "text",
    label: str = "fake",
) -> Any:
    catalog = check_models.Catalog(
        label=label,
        module=module_name,
        prefix="vendor/",
        track_new=track_new,
        modality=modality,
    )
    return check_models.check_catalog(catalog, upstream)


# --- id normalization ----------------------------------------------------------


def test_normalize_folds_vendor_punctuation() -> None:
    # Anthropic writes claude-opus-4-8; the mirror writes claude-opus-4.8.
    assert check_models.normalize("claude-opus-4-8") == check_models.normalize("claude-opus-4.8")


def test_is_alias_covers_latest_and_dated_snapshots() -> None:
    assert check_models.is_alias("mistral-large-latest")
    assert check_models.is_alias("claude-haiku-4-5-20251001")
    assert not check_models.is_alias("claude-opus-5")


def test_family_takes_the_leading_token() -> None:
    assert check_models.family("gemini-3.6-flash") == "gemini"
    assert check_models.family("gemma-4-31b-it") == "gemma"


# --- findings ------------------------------------------------------------------


def test_drift_reports_a_disagreeing_context_window(monkeypatch: pytest.MonkeyPatch) -> None:
    name = _catalog(monkeypatch, ModelInfo(id="acme-1", context_window=128_000))
    found = _check(name, [_upstream("vendor/acme-1", context=200_000)])
    assert found.drift and "128,000" in found.drift[0] and "200,000" in found.drift[0]


def test_matching_window_is_not_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    name = _catalog(monkeypatch, ModelInfo(id="acme-1", context_window=200_000))
    assert not _check(name, [_upstream("vendor/acme-1")]).errors


def test_unknown_window_is_never_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    # context_window=None means "unknown", which is a valid state, not a wrong one.
    name = _catalog(monkeypatch, ModelInfo(id="acme-1"))
    assert not _check(name, [_upstream("vendor/acme-1")]).drift


def test_missing_reports_a_newer_upstream_model_in_a_known_family(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = _catalog(monkeypatch, ModelInfo(id="acme-1", context_window=200_000))
    found = _check(
        name,
        [_upstream("vendor/acme-1", created=100), _upstream("vendor/acme-2", created=500)],
    )
    assert found.missing and "acme-2" in found.missing[0]


def test_missing_compares_recency_within_each_known_family(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A newer alpha model must not hide a missing beta model."""
    name = _catalog(
        monkeypatch,
        ModelInfo(id="alpha-2", context_window=200_000),
        ModelInfo(id="beta-1", context_window=200_000),
    )
    found = _check(
        name,
        [
            _upstream("vendor/alpha-2", created=600),
            _upstream("vendor/beta-1", created=100),
            _upstream("vendor/beta-2", created=500),
        ],
    )

    assert found.missing and "beta-2" in found.missing[0]


def test_missing_ignores_an_unrelated_family(monkeypatch: pytest.MonkeyPatch) -> None:
    # A vendor's open-weights line lives in the same namespace as its hosted
    # API models; only one of them belongs in the catalog.
    name = _catalog(monkeypatch, ModelInfo(id="acme-1", context_window=200_000))
    found = _check(
        name,
        [_upstream("vendor/acme-1", created=100), _upstream("vendor/other-9", created=500)],
    )
    assert not found.missing


def test_missing_ignores_older_upstream_models(monkeypatch: pytest.MonkeyPatch) -> None:
    # An id the catalog deliberately omits is only interesting if it postdates
    # everything the catalog knows — otherwise it was a judgement call.
    name = _catalog(monkeypatch, ModelInfo(id="acme-2", context_window=200_000))
    found = _check(
        name,
        [_upstream("vendor/acme-2", created=500), _upstream("vendor/acme-1", created=100)],
    )
    assert not found.missing


def test_missing_is_off_for_partial_catalogs(monkeypatch: pytest.MonkeyPatch) -> None:
    name = _catalog(monkeypatch, ModelInfo(id="acme-1", context_window=200_000))
    found = _check(
        name,
        [_upstream("vendor/acme-1", created=100), _upstream("vendor/acme-2", created=500)],
        track_new=False,
    )
    assert not found.missing


def test_routing_lane_suffixes_are_not_missing_models(monkeypatch: pytest.MonkeyPatch) -> None:
    name = _catalog(monkeypatch, ModelInfo(id="acme-1", context_window=200_000))
    found = _check(
        name,
        [_upstream("vendor/acme-1", created=100), _upstream("vendor/acme-1-fast", created=500)],
    )
    assert not found.missing


def test_gone_warns_on_an_id_upstream_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    name = _catalog(monkeypatch, ModelInfo(id="acme-1", context_window=200_000))
    found = _check(name, [_upstream("vendor/acme-9")])
    assert found.gone and "acme-1" in found.gone[0]
    # A candidate retirement is a warning, never a release blocker: a lagging
    # mirror looks exactly like a real removal.
    assert not found.errors


def test_gone_stays_quiet_for_deprecated_ids_and_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = _catalog(
        monkeypatch,
        ModelInfo(id="acme-old", deprecated=True),
        ModelInfo(id="acme-latest"),
        ModelInfo(id="acme-1-20250101"),
    )
    assert not _check(name, [_upstream("vendor/acme-9")]).gone


# --- prices --------------------------------------------------------------------


def test_price_reports_a_disagreeing_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    name = _catalog(
        monkeypatch,
        ModelInfo(id="acme-1", context_window=200_000, pricing=_priced(input=3.0, output=15.0)),
    )
    found = _check(
        name,
        [_upstream("vendor/acme-1", pricing={"prompt": "0.000003", "completion": "0.00001"})],
    )
    assert found.price and "output" in found.price[0]
    # A wrong rate bills the wrong amount: it blocks a release, like drift.
    assert found.errors


def test_matching_rates_are_not_a_finding(monkeypatch: pytest.MonkeyPatch) -> None:
    name = _catalog(
        monkeypatch,
        ModelInfo(
            id="acme-1",
            context_window=200_000,
            pricing=_priced(input=3.0, output=15.0, cache_read=0.3),
        ),
    )
    found = _check(
        name,
        [
            _upstream(
                "vendor/acme-1",
                pricing={
                    "prompt": "0.000003",
                    "completion": "0.000015",
                    "input_cache_read": "0.0000003",
                },
            )
        ],
    )
    assert not found.errors


def test_a_nonzero_rate_the_catalog_leaves_unset_is_a_finding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = _catalog(
        monkeypatch,
        ModelInfo(id="acme-1", context_window=200_000, pricing=_priced(input=1.5, output=7.5)),
    )
    found = _check(
        name,
        [
            _upstream(
                "vendor/acme-1",
                pricing={
                    "prompt": "0.0000015",
                    "completion": "0.0000075",
                    "input_cache_write": "0.0000000833",
                },
            )
        ],
    )
    assert found.price
    assert "has no cache write rate" in found.price[0]


def test_an_explicitly_uncomparable_rate_is_not_a_finding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        check_models.UNCOMPARABLE_PRICE_FIELDS,
        ("fake", "input_cache_write"),
        "different units",
    )
    name = _catalog(
        monkeypatch,
        ModelInfo(id="acme-1", context_window=200_000, pricing=_priced(input=1.5, output=7.5)),
    )
    found = _check(
        name,
        [
            _upstream(
                "vendor/acme-1",
                pricing={
                    "prompt": "0.0000015",
                    "completion": "0.0000075",
                    "input_cache_write": "0.0000000833",
                },
            )
        ],
    )
    assert not found.errors
    assert found.expected == 1


def test_a_deliberately_normalized_field_does_not_hide_other_rates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        check_models.PRICE_FIELD_DELIBERATE,
        ("fake", "acme-1", "input_cache_write"),
        "upstream quotes only a premium",
    )
    model = ModelInfo(
        id="acme-1",
        pricing=_priced(input=1.5, output=7.5, cache_write=1.6),
    )
    upstream = _upstream(
        "vendor/acme-1",
        pricing={
            "prompt": "0.0000015",
            "completion": "0.000008",
            "input_cache_write": "0.0000001",
        },
    )

    findings = check_models.price_findings("fake", model, upstream)

    assert len(findings) == 1
    assert "output" in findings[0]
    assert check_models.expected_price_divergences("fake", model, upstream) == 1


def test_a_rate_upstream_does_not_quote_is_not_compared(monkeypatch: pytest.MonkeyPatch) -> None:
    name = _catalog(
        monkeypatch,
        ModelInfo(id="acme-1", context_window=200_000, pricing=_priced(input=1.5, output=7.5)),
    )
    found = _check(name, [_upstream("vendor/acme-1", pricing={"prompt": "0.0000015"})])
    assert not found.errors


def test_an_unpriced_catalog_entry_is_not_a_price_finding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Completeness is the test suite's job (test_ai_models.py); this script
    # only judges the rates a catalog does state.
    name = _catalog(monkeypatch, ModelInfo(id="acme-1", context_window=200_000))
    found = _check(name, [_upstream("vendor/acme-1", pricing={"prompt": "0.000003"})])
    assert not found.price


# --- deliberate divergences ----------------------------------------------------


def test_deliberate_divergence_suppresses_drift_and_is_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(check_models.DELIBERATE, "acme-1", "roomkit sends no beta header")
    name = _catalog(monkeypatch, ModelInfo(id="acme-1", context_window=128_000))
    found = _check(name, [_upstream("vendor/acme-1", context=200_000)])
    assert not found.errors
    assert found.expected == 1


def test_mirror_only_slug_suppresses_missing_and_is_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(check_models.MIRROR_ONLY, "vendor/acme-2", "not a vendor id")
    name = _catalog(monkeypatch, ModelInfo(id="acme-1", context_window=200_000))
    found = _check(
        name,
        [_upstream("vendor/acme-1", created=100), _upstream("vendor/acme-2", created=500)],
    )
    assert not found.errors
    assert found.expected == 1


def test_price_deliberate_suppresses_a_rate_finding_and_is_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(check_models.PRICE_DELIBERATE, "acme-1", "mirror quotes the batch rate")
    name = _catalog(
        monkeypatch,
        ModelInfo(id="acme-1", context_window=200_000, pricing=_priced(input=2.0, output=12.0)),
    )
    found = _check(
        name,
        [_upstream("vendor/acme-1", pricing={"prompt": "0.000001", "completion": "0.000006"})],
    )
    assert not found.errors
    assert found.expected == 1


def test_a_deliberate_window_still_has_its_price_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The two diverge for unrelated reasons — suppressing the window must not
    # silence a wrong rate.
    monkeypatch.setitem(check_models.DELIBERATE, "acme-1", "roomkit sends no beta header")
    name = _catalog(
        monkeypatch,
        ModelInfo(id="acme-1", context_window=128_000, pricing=_priced(input=3.0, output=15.0)),
    )
    found = _check(
        name,
        [
            _upstream(
                "vendor/acme-1",
                context=1_000_000,
                pricing={"prompt": "0.000003", "completion": "0.00003"},
            )
        ],
    )
    assert not found.drift
    assert found.price and "output" in found.price[0]


def test_every_recorded_divergence_carries_a_reason() -> None:
    # An exception without a reason is indistinguishable from silencing an
    # inconvenient finding, so the reason is the price of the entry.
    for reason in (
        *check_models.DELIBERATE.values(),
        *check_models.MIRROR_ONLY.values(),
        *check_models.PRICE_DELIBERATE.values(),
    ):
        assert reason.strip()


# --- modality slicing ----------------------------------------------------------


def test_an_image_model_belongs_to_the_image_slice_only() -> None:
    """An image model narrates what it drew, so it advertises text output too."""
    record = _upstream("vendor/draw", output_modalities=["image", "text"])
    assert check_models.belongs_to(record, "image")
    # ...and must not be filed in the chat catalog, which would then report it
    # as an id it is missing.
    assert not check_models.belongs_to(record, "text")


def test_a_chat_model_belongs_to_the_text_slice_only() -> None:
    record = _upstream("vendor/chat")
    assert check_models.belongs_to(record, "text")
    assert not check_models.belongs_to(record, "image")


def test_an_image_catalog_ignores_the_vendors_chat_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the split, every chat model reads as missing from the image catalog."""
    name = _catalog(monkeypatch, ModelInfo(id="draw-1", pricing=_priced(input=1.0, output=2.0)))
    upstream = [
        _upstream("vendor/draw-1", created=10, output_modalities=["image", "text"]),
        _upstream("vendor/chat-9", created=99),
    ]
    found = _check(name, upstream, modality="image")
    assert found.errors == []
    assert found.gone == []


def test_a_text_catalog_ignores_the_vendors_image_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = _catalog(monkeypatch, ModelInfo(id="chat-1", pricing=_priced(input=1.0, output=2.0)))
    upstream = [
        _upstream("vendor/chat-1", created=10),
        _upstream("vendor/draw-9", created=99, output_modalities=["image", "text"]),
    ]
    found = _check(name, upstream)
    assert found.errors == []


def test_an_image_catalog_compares_the_image_rates(monkeypatch: pytest.MonkeyPatch) -> None:
    """The rate that prices the pixels is the one a text-only field set misses."""
    name = _catalog(
        monkeypatch,
        ModelInfo(
            id="draw-1",
            pricing=ModelPricing(
                input_per_million=2.0,
                output_per_million=12.0,
                image_output_per_million=120.0,
                verified=date(2026, 8, 7),
            ),
        ),
    )
    upstream = [
        _upstream(
            "vendor/draw-1",
            output_modalities=["image", "text"],
            pricing={
                "prompt": "0.000002",
                "completion": "0.000012",
                "image_output": "0.00009",  # upstream disagrees: $90/M, not $120/M
            },
        )
    ]
    found = _check(name, upstream, modality="image")
    assert any("image output" in finding for finding in found.price)


def test_an_unset_image_output_rate_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """A catalog silent on the pixels bills a generation as free."""
    name = _catalog(monkeypatch, ModelInfo(id="draw-1", pricing=_priced(input=2.0, output=12.0)))
    upstream = [
        _upstream(
            "vendor/draw-1",
            output_modalities=["image", "text"],
            pricing={"prompt": "0.000002", "completion": "0.000012", "image_output": "0.00012"},
        )
    ]
    found = _check(name, upstream, modality="image")
    assert any("no image output rate" in finding for finding in found.price)


def test_the_image_output_rate_is_not_checked_on_a_text_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A chat model's own price list has no pixels to quote."""
    name = _catalog(monkeypatch, ModelInfo(id="chat-1", pricing=_priced(input=2.0, output=12.0)))
    upstream = [
        _upstream(
            "vendor/chat-1",
            pricing={"prompt": "0.000002", "completion": "0.000012", "image_output": "0.00012"},
        )
    ]
    assert _check(name, upstream).price == []


def test_every_registered_catalog_names_a_known_modality() -> None:
    """A typo'd modality would silently compare a catalog against nothing."""
    assert {c.modality for c in check_models.CATALOGS} <= set(
        check_models._PRICE_FIELDS_BY_MODALITY
    )


def test_unmirrored_catalogs_carry_a_reason() -> None:
    """An entry here is a claim someone looked for a mirror, so it must say so."""
    assert check_models.UNMIRRORED_CATALOGS
    for label, reason in check_models.UNMIRRORED_CATALOGS.items():
        assert label not in {c.label for c in check_models.CATALOGS}
        assert len(reason) > 40


# --- local model downloads ----------------------------------------------------


def test_local_check_reads_each_release_once(monkeypatch: pytest.MonkeyPatch) -> None:
    kokoro = find_local_model("kokoro-int8-multi-lang-v1_0")
    piper = find_local_model("vits-piper-en_US-amy-low")
    whisper = find_local_model("whisper-tiny.en-int8")  # pinned Hugging Face commit
    monkeypatch.setattr(check_models, "list_local_models", lambda: [kokoro, piper, whisper])
    monkeypatch.setattr(sys, "argv", ["check_models.py", "--local-only"])
    fetched = []

    def fetch(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        fetched.append(request.full_url)
        assets = [
            {"name": file.name, "digest": f"sha256:{file.sha256}"}
            for file in (*kokoro.files, *piper.files)
        ]
        return io.BytesIO(json.dumps({"assets": assets}).encode())

    monkeypatch.setattr(check_models.urllib.request, "urlopen", fetch)
    assert check_models.main() == 0
    assert fetched == ["https://api.github.com/repos/k2-fsa/sherpa-onnx/releases/tags/tts-models"]


def test_release_reports_replaced_and_missing_files_even_if_another_source_is_down(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    kokoro = find_local_model("kokoro-int8-multi-lang-v1_0")
    parakeet = find_local_model("parakeet-tdt-0.6b-v3-int8")
    denoiser = find_local_model("gtcrn-simple")
    monkeypatch.setattr(check_models, "list_local_models", lambda: [denoiser, kokoro, parakeet])
    monkeypatch.setattr(sys, "argv", ["check_models.py"])
    changed = "a" * 64

    def fetch(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        if request.full_url.endswith("/tts-models"):
            asset = {"name": kokoro.files[0].name, "digest": f"sha256:{changed}"}
            return io.BytesIO(json.dumps({"assets": [asset]}).encode())
        if request.full_url.endswith("/asr-models"):
            return io.BytesIO(b'{"assets": []}')
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(check_models.urllib.request, "urlopen", fetch)
    assert check_models.main() == 1
    assert kokoro.name in caplog.text and kokoro.files[0].sha256 in caplog.text
    assert changed in caplog.text
    assert parakeet.name in caplog.text and "missing release asset" in caplog.text
    assert "speech-enhancement-models" in caplog.text


def test_small_asset_without_a_digest_is_hashed(monkeypatch: pytest.MonkeyPatch) -> None:
    data = b"small model"
    file = ModelFile("https://example.com/model.onnx", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(check_models.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(data))
    assert check_models._asset_sha256(file, {"size": len(data), "digest": None}) == file.sha256
    with pytest.raises(ValueError, match="expected"):
        check_models._asset_sha256(file, {"size": len(data) - 1})


@pytest.mark.parametrize("malformed", [False, True])
def test_unverifiable_release_warns_without_fetching_a_large_archive(
    monkeypatch: pytest.MonkeyPatch, malformed: bool
) -> None:
    parakeet = find_local_model("parakeet-tdt-0.6b-v3-int8")
    monkeypatch.setattr(check_models, "list_local_models", lambda: [parakeet])
    asset = {"name": parakeet.files[0].name, "size": 488_251_891, "digest": None}

    def fetch(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        assert request.full_url.startswith("https://api.github.com/")
        return io.BytesIO(b"{}" if malformed else json.dumps({"assets": [asset]}).encode())

    monkeypatch.setattr(check_models.urllib.request, "urlopen", fetch)
    assert check_models.check_local_models() == 2


# --- upstream fetch ------------------------------------------------------------


def test_fetch_keeps_every_model_that_declares_an_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both slices come from one request; ``belongs_to`` splits them afterwards."""
    payload = {
        "data": [
            _upstream("vendor/chat"),
            _upstream("vendor/draw", output_modalities=["image", "text"]),
            {"id": "vendor/mystery", "created": 1, "architecture": {}},
        ]
    }
    _stub_urlopen(monkeypatch, payload)
    assert [m["id"] for m in check_models.fetch_upstream()] == ["vendor/chat", "vendor/draw"]


def test_fetch_rejects_an_empty_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_urlopen(monkeypatch, {"data": []})
    with pytest.raises(ValueError):
        check_models.fetch_upstream()


def test_unreachable_upstream_exits_two_not_one(monkeypatch: pytest.MonkeyPatch) -> None:
    # Exit 2 is load-bearing: release.sh warns and continues on it, and blocks
    # only on 1. A network blip must not read as catalog drift.
    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(check_models.urllib.request, "urlopen", _boom)
    monkeypatch.setattr(sys, "argv", ["check_models.py"])
    assert check_models.main() == 2


def _stub_urlopen(monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any]) -> None:
    class _Response:
        def read(self) -> bytes:
            return json.dumps(payload).encode()

        def __enter__(self) -> _Response:
            return self

        def __exit__(self, *_exc: Any) -> None:
            return None

    monkeypatch.setattr(check_models.urllib.request, "urlopen", lambda *_a, **_k: _Response())
