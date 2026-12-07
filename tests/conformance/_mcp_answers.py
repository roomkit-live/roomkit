"""The host's scripted answers to what an MCP server asks (RFC §21.2)."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
from collections.abc import Mapping
from typing import Any

from roomkit.tools import MCPAnswer, MCPQuestion


class ScriptedAnswers:
    """The provider's ``question_handler``: each question takes the next
    answer of the script, and is kept as the host was asked it."""

    def __init__(self, script: list[Mapping[str, Any]]) -> None:
        self._left = list(script)
        self._unscripted = 0
        self.questions: list[dict[str, Any]] = []

    async def __call__(self, question: MCPQuestion) -> MCPAnswer:
        self.questions.append(copy.deepcopy(dataclasses.asdict(question)))
        if not self._left:
            self._unscripted += 1
            return MCPAnswer.cancel()
        answer = self._left.pop(0)
        await asyncio.sleep(answer.get("after_ms", 0) / 1000)
        if answer["action"] == "accept":
            return MCPAnswer.accept(answer.get("content"))
        return MCPAnswer.decline() if answer["action"] == "decline" else MCPAnswer.cancel()

    @property
    def problems(self) -> list[str]:
        """What makes the script another than the questions asked."""
        found = []
        if self._left:
            found.append("MCP host has unconsumed scripted answers")
        if self._unscripted:
            found.append("MCP host was asked more than it has scripted answers for")
        return found
