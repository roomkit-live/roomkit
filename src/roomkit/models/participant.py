"""Participant model."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field, model_validator

from roomkit.models._keys import Id
from roomkit.models._time import UtcDatetime
from roomkit.models.enums import (
    IdentificationStatus,
    ParticipantRole,
    ParticipantStatus,
)


class Participant(BaseModel):
    """A participant in a room conversation."""

    id: Id
    room_id: Id
    channel_id: Id
    display_name: str | None = None
    role: ParticipantRole = ParticipantRole.MEMBER
    status: ParticipantStatus = ParticipantStatus.ACTIVE
    identification: IdentificationStatus = IdentificationStatus.PENDING
    identity_id: str | None = None
    candidates: list[str] | None = None
    # Every channel the room has reached this participant through, ``channel_id``
    # included and first (RFC §5.5). A participant is one record per (room, id),
    # so a second channel lands here rather than forking a second record; what
    # `channel_id` holds is the *primary* channel, which only a deliberate join
    # moves. Order is order of first sight.
    connected_via: list[str] = Field(default_factory=list)
    external_id: str | None = None
    resolved_at: UtcDatetime | None = None
    resolved_by: str | None = None
    joined_at: UtcDatetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _include_primary_channel(self) -> Participant:
        """Keep the RFC §5.5 primary-channel invariant true at the boundary,
        writing only when it does not hold: a model holding the participant
        (a context) runs this on the store's snapshot."""
        channels = list(dict.fromkeys([self.channel_id, *self.connected_via]))
        if channels != self.connected_via:
            self.connected_via = channels
        return self


def own_record_id(channel_id: str, sender_id: str) -> str:
    """The id of the record the identity step gives a sender it leaves
    pending (RFC §11.2): ``pending-`` and 16 hexadecimal digits of the
    SHA-256 of the channel id, U+001F and the sender id. One per sender and
    channel, so their next message finds it again, and never the id their
    channel gave, which may be an identity's or a participant's reached
    through other channels (RFC §5.5). The sender's address names it on
    that channel (``People``, routing's step 1, RFC §10.4).

    A lone surrogate, which no UTF-8 holds, is hashed as it is
    (``surrogatepass``) rather than raised: ``UnicodeEncodeError`` carries
    the whole address in its arguments, on the path that routes every
    inbound message; the store then refuses it, naming the record
    (RMK-2542)."""
    joined = "\x1f".join([channel_id, sender_id])
    digest = hashlib.sha256(joined.encode("utf-8", "surrogatepass")).hexdigest()
    return f"pending-{digest[:16]}"
