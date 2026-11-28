"""A registry session's own directory: a host's skills written as the scenario
gives them, links included (README, "Local skills in a registry session")."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tests.conformance._calls import UnreadableError
from tests.conformance._skill_registry_shape import path_problem


class SessionFiles:
    """Each text a file and each ``{link: target}`` a symbolic link, under a
    directory removed once the session has run."""

    def __init__(self, files: Mapping[str, Any]) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="roomkit-conformance-local-skills-"))
        try:
            for name, content in files.items():
                target = self.root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(content, str):
                    target.write_bytes(content.encode("utf-8"))
                else:
                    os.symlink(content["link"], target)
            for name, content in files.items():
                if not isinstance(content, str) and not self._leads_inside(name):
                    raise UnreadableError(f"files.{name}: the link leads to nothing files wrote")
        except BaseException:
            self.close()
            raise

    def _leads_inside(self, name: str) -> bool:
        """Whether the link *name*, followed through every link on its way,
        leads to something written inside the session's directory."""
        try:
            resolved = (self.root / name).resolve(strict=True)
        except (OSError, RuntimeError):
            return False
        return self.root.resolve() in resolved.parents

    def path(self, name: str) -> Path:
        """The path *name* of the session's directory, which may not exist."""
        if problem := path_problem(name):
            raise UnreadableError(problem)
        return self.root / name

    def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)
