"""Old imports forward to the native model registry and cache."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from roomkit_providers import local_models as native

import roomkit
from roomkit import local_models as legacy


@pytest.mark.parametrize("name", legacy.__all__)
def test_legacy_access_warns_and_shares_the_native_object(name: str) -> None:
    with pytest.warns(
        FutureWarning, match=rf"from roomkit_providers.local_models import {name}"
    ) as seen:
        assert getattr(legacy, name) is getattr(native, name)
    assert len(seen) == 1


@pytest.mark.parametrize(
    "name", ["LocalModel", "ModelDownloadError", "ModelFile", "ModelNotDownloadedError"]
)
def test_package_export_warns_once(name: str) -> None:
    with pytest.warns(
        FutureWarning, match=rf"from roomkit_providers.local_models import {name}"
    ) as seen:
        assert getattr(roomkit, name) is getattr(native, name)
    assert len(seen) == 1


def test_legacy_cli_keeps_cached_path_on_stdout(tmp_path: Path) -> None:
    model = native.find_local_model("ten-vad")
    folder = tmp_path / model.name
    folder.mkdir()
    (folder / ".roomkit-complete").write_text("".join(f"{item.sha256}\n" for item in model.files))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "roomkit.local_models",
            "path",
            "--models-dir",
            str(tmp_path),
            model.name,
        ],
        capture_output=True,
        check=True,
        text=True,
        timeout=20,
    )
    assert result.stdout.splitlines() == [str(folder)]
    assert "python -m roomkit_providers.local_models" in result.stderr
    assert result.stderr.count("FutureWarning") == 1
