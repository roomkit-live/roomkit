"""What a GPT-Live model is told of the backend it hands work to.

The live model holds no tools and never sees the backend's: it only knows
what its instructions say. Told nothing, it announces actions it never hands
over. This renders the section OpenAI's prompting guide gives for it, from
the session's tools and what the application adds.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

# A tool's line in the list: enough to recognize a request it serves. The
# backend reads the whole description.
_DESCRIPTION_LIMIT = 160

_PREAMBLE = "What precedes is who you are and how you sound. It never replaces the work below."

_USES_TOOLS = (
    "The user asks for something the backend tools do, or for what they can tell, "
    "even vaguely or in passing."
)

_NOT_DONE = "The user says that something has not happened. Delegate it again."

_CONVERSATION = "The user greets you or makes conversation."

_RULES = (
    "Only the backend acts: your words alone change nothing. Delegate to it before you say "
    "anything about the request, and never announce or confirm what you have not delegated. "
    "Delegate a vague request as it is, without asking for details: the backend chooses, or "
    "says what is missing. Do not guess the result while waiting."
)


@dataclass(frozen=True)
class LiveDelegationPolicy:
    """The delegation section added after a GPT-Live session's system prompt.

    Pass it to ``OpenAILiveProvider(delegation_policy=...)``. With no argument
    it lists the session's tools, each with the first sentence of its
    description, and follows them when they change during the session.

    Attributes:
        backend_tools: What the backend can do, one line each, in place of the
            list made from the session's tools. Group them when there are
            many ("Music: find and play anything, pause, skip").
        delegate_when: Requests to hand over, added to the built-in ones.
        do_not_delegate_when: Requests the live model answers itself, added
            to the built-in one.
        guidance: How to behave around the delegated work, added last.
    """

    backend_tools: Sequence[str] | None = None
    delegate_when: Sequence[str] = ()
    do_not_delegate_when: Sequence[str] = ()
    guidance: str | None = None

    def render(self, tools: Sequence[dict[str, Any]] = ()) -> str:
        """The section, for a session given *tools*."""
        listed = (
            [_tool_line(t) for t in tools] if self.backend_tools is None else self.backend_tools
        )
        uses_tools = [_USES_TOOLS] if listed else []
        sections = [
            _PREAMBLE,
            _section("Delegation policy:\nBackend tools:", listed)
            if listed
            else "Delegation policy:",
            _section(
                "Delegate to the backend when:", [*uses_tools, *self.delegate_when, _NOT_DONE]
            ),
            _section("Do not delegate when:", [_CONVERSATION, *self.do_not_delegate_when]),
            f"{_RULES} {self.guidance}" if self.guidance else _RULES,
        ]
        return "\n\n".join(sections)


def joined(system_prompt: str | None, policy: str) -> str:
    """A session's instructions: the application's prompt, then the policy."""
    return "\n\n".join(part for part in (system_prompt, policy) if part)


def _section(heading: str, lines: Sequence[str]) -> str:
    return "\n".join([heading, *(f"- {line}" for line in lines)])


def _tool_line(tool: dict[str, Any]) -> str:
    """A tool's name and the first sentence of its description, on one line:
    a description, which may be an MCP server's, opens no section of its own."""
    name = str(tool.get("name") or tool.get("type") or "")
    description = " ".join(str(tool.get("description") or "").split())
    sentence, stop, _ = description.partition(". ")
    sentence += stop.rstrip()
    if len(sentence) > _DESCRIPTION_LIMIT:
        sentence = sentence[:_DESCRIPTION_LIMIT].rstrip() + "…"
    return f"{name}: {sentence}" if sentence else name
