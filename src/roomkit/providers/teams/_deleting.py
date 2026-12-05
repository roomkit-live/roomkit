"""A turn's work deleting activities by Teams' ids, an activity already
deleted counted as gone after a try that timed out (RMK-2456, HITL
27ccc950).

The connector answers the delete of an activity it no longer holds with 404
``ActivityNotFoundInConversation`` ("Message doesn't exist or it is
deleted", Microsoft Teams' status codes from bot conversational APIs). A try
that timed out may have deleted it: a later try then meets that answer,
which is its success, and only then. Such a later try is urllib3's own,
botbuilder's client trying a ``DELETE`` again after a read that timed out,
or the retry of a delivery whose delete timed out on every try.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from botbuilder.core import TurnContext

# The connector's code for an activity it no longer holds.
_ALREADY_DELETED = "ActivityNotFoundInConversation"


class Deleting:
    """A turn's work deleting the activities *ids* in order, each appended
    to :attr:`deleted` once Teams deleted it. *retried* says this try
    retries one whose delete timed out; :attr:`timed_out`, that the delete
    of its first activity did."""

    def __init__(self, ids: list[str], *, retried: bool) -> None:
        self._ids = ids
        self._retried = retried
        self.deleted: list[str] = []
        self.timed_out = False

    async def __call__(self, turn_context: TurnContext) -> None:
        for activity_id in self._ids:
            try:
                await turn_context.delete_activity(activity_id)
            except Exception as error:
                if not self._already_deleted(error):
                    self.timed_out = not self.deleted and _timed_out(error)
                    raise
            self.deleted.append(activity_id)

    def _already_deleted(self, error: Exception) -> bool:
        """Whether *error* is the connector's answer to an activity already
        deleted, after a try that timed out: a retry's first activity, or a
        request urllib3 tried again after its read timed out."""
        if _code_of(error) != _ALREADY_DELETED:
            return False
        return (self._retried and not self.deleted) or _tried_after_a_timeout(error)


def _code_of(error: Exception) -> str | None:
    """The code of the connector's refusal *error* (msrest's
    ``ErrorResponseException``, its ``error.error.code``), or None."""
    code = getattr(getattr(getattr(error, "error", None), "error", None), "code", None)
    return code if isinstance(code, str) else None


def _tried_after_a_timeout(error: Exception) -> bool:
    """Whether urllib3 sent the request *error* answers again after a try
    whose read timed out, as the retries of its answer record them."""
    from urllib3.exceptions import ReadTimeoutError

    answer = getattr(getattr(error, "response", None), "raw", None)
    history = getattr(getattr(answer, "retries", None), "history", ())
    return any(isinstance(getattr(entry, "error", None), ReadTimeoutError) for entry in history)


def _timed_out(error: BaseException) -> bool:
    """Whether *error* is a request that got no answer in time: msrest's
    ``ClientRequestError`` over requests' ``ReadTimeout``, or over the
    ``ConnectionError`` of urllib3's last try timing out."""
    from requests.exceptions import ReadTimeout
    from urllib3.exceptions import ReadTimeoutError

    seen: set[int] = set()
    pending: list[Any] = [error]
    while pending:
        current = pending.pop()
        if not isinstance(current, BaseException) or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, ReadTimeout | ReadTimeoutError):
            return True
        pending.extend(
            [
                getattr(current, "inner_exception", None),
                getattr(current, "reason", None),
                current.__cause__,
                *current.args,
            ]
        )
    return False
