"""How a delegated task's end is recorded on its child room (RFC §23.3)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from roomkit.core.exceptions import KitClosedError
from roomkit.models.enums import TaskStatus
from roomkit.providers.utils import exception_text

if TYPE_CHECKING:
    from roomkit.core.framework import RoomKit
    from roomkit.tasks.models import DelegatedTaskResult

logger = logging.getLogger("roomkit.tasks")


async def record_task_end(
    kit: RoomKit, result: DelegatedTaskResult, *, unannounced: bool = False
) -> None:
    """Stamp the child room with how its task ended, and the worker's answer
    when it completed; a failure to write it is logged, never raised: a
    warning when the kit's close refused it, an error otherwise."""
    try:
        read_room = kit.store.get_room if unannounced else kit.get_room
        room = await read_room(result.child_room_id)
        if room is None:
            return
        # A refused creation may have found another room under that id.
        # Preparation only owns the child stamped with this task's identity.
        if unannounced and room.metadata.get("task_id") != result.task_id:
            return
        completed = result.status == TaskStatus.COMPLETED
        # Its keys alone: a full room write would undo what was written since
        # the room was read, the room's register of authors among it.
        await kit.store.patch_room_metadata(
            result.child_room_id,
            {
                "task_status": result.status,
                "task_result": result.output if completed else None,
            },
        )
    except Exception as error:
        if not _refused_by_the_close(kit, error):
            logger.exception("Task %s: failed to update child room metadata", result.task_id)
            return
        # The close's refusal is the kit's own: its words, with no traceback
        # (RMK-2536).
        logger.warning(
            "Task %s: failed to update child room metadata: %s",
            result.task_id,
            exception_text(error),
        )


def _refused_by_the_close(kit: RoomKit, error: Exception) -> bool:
    """Whether *error* is the kit's close refusing the write: its
    :class:`KitClosedError` (a read of the store it released, a call it cut),
    or the store's own refusal once the close released it."""
    return isinstance(error, KitClosedError) or kit._store_released
