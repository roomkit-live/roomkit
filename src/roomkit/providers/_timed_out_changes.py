"""The changes a provider tried whose try timed out (RMK-2456, HITL
27ccc950).

A try that timed out may have reached the platform and made the change. Its
retry then meets the platform's answer to a change already made (Telegram's
"message is not modified", Teams' ``ActivityNotFoundInConversation`` for a
delete), which is the change's success, and only then: without a timeout
before it, that answer is the refusal it says. A provider keeps its changes
whose last try timed out by the recipient the try was sent to and by their
event's id, which a retry of the same delivery keeps: one event sent to
several recipients is one change for each.
"""

from __future__ import annotations

from collections import OrderedDict

# The most changes kept: a retry follows its timeout closely, and a change
# whose delivery is never retried is forgotten past this many others.
_KEPT = 1024


class TimedOutChanges:
    """The changes whose last try timed out, by their recipient and their
    event's id, the oldest forgotten past a bound."""

    def __init__(self, kept: int = _KEPT) -> None:
        self._kept = kept
        self._changes: OrderedDict[tuple[str, str], None] = OrderedDict()

    def timed_out(self, to: str, event_id: str) -> None:
        """The try of the change of *event_id* sent to *to* timed out."""
        self._changes[to, event_id] = None
        self._changes.move_to_end((to, event_id))
        while len(self._changes) > self._kept:
            self._changes.popitem(last=False)

    def retried(self, to: str, event_id: str) -> bool:
        """Whether this try of the change of *event_id* sent to *to*
        retries one that timed out, which it then forgets."""
        if (to, event_id) not in self._changes:
            return False
        del self._changes[to, event_id]
        return True
