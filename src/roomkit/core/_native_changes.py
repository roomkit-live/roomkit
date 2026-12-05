"""Native edits and deletes on a channel that changes a platform's message by
the id the platform gave it (RFC §5.13, §6.6, §10.3).

Such a channel's delivery of a message leaves the platform's ids recorded on
the message's event, a success included. A change of the message is then
handed to the channel natively, those ids set on it, when the change can be
made there: an edit of a text sent as one message to a new text, a delete of
whatever was sent. Any other change reaches the channel as its text form, as
it reaches a channel that supports no change.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from roomkit.models.channel import ChannelBinding
from roomkit.models.delivery import DeliveryResult
from roomkit.models.event import DeleteContent, EditContent, RoomEvent, TextContent

if TYPE_CHECKING:
    from roomkit.core.lanes import DeliveryPlan
    from roomkit.store.base import ConversationStore

Change = EditContent | DeleteContent


def changes_by_provider_ids(binding: ChannelBinding) -> bool:
    """Whether *binding*'s channel changes a platform's message by the id the
    platform gave it, rather than by the event's own id."""
    return binding.capabilities.changes_by_provider_message_id


def delivered_ids(outcome: DeliveryResult | Mapping[str, Any] | None) -> list[str]:
    """The ids the platform gave the messages a delivery left sent: every id
    its provider's result names in ``metadata["sent_message_ids"]``, else its
    ``provider_message_id``; none for a delivery that left nothing, nor for
    an outcome, or a provider result, a store holds as anything but an
    object (RFC §5.13)."""
    if isinstance(outcome, DeliveryResult):
        outcome = outcome.model_dump(mode="json")
    if not isinstance(outcome, Mapping):
        return []
    provider_result = outcome.get("provider_result")
    if provider_result is not None and not isinstance(provider_result, Mapping):
        return []
    metadata = (provider_result or {}).get("metadata")
    sent = metadata.get("sent_message_ids") if isinstance(metadata, Mapping) else None
    if isinstance(sent, list) and sent and all(isinstance(i, str) and i for i in sent):
        return list(sent)
    single = outcome.get("provider_message_id")
    return [single] if isinstance(single, str) and single else []


def without_target_ids(event: RoomEvent) -> RoomEvent:
    """*event* as a pass takes it: a change names no platform id as it
    arrives, which the framework alone sets, on the change it hands a target
    that changes by them (RFC §6.6)."""
    content = event.content
    if not isinstance(content, EditContent | DeleteContent):
        return event
    if content.target_provider_message_ids is None:
        return event
    cleared = content.model_copy(update={"target_provider_message_ids": None})
    return event.model_copy(update={"content": cleared})


def ids_to_record(
    event: RoomEvent, results: Mapping[str, DeliveryResult], targets: list[ChannelBinding]
) -> dict[str, Any]:
    """The outcomes of *event*'s delivery set its event keeps, a success
    included: those of the targets whose channel changes a message by the
    platform's id, and whose delivery left an id there. Nothing for a change,
    which no change targets."""
    if isinstance(event.content, EditContent | DeleteContent):
        return {}
    by_id = {binding.channel_id for binding in targets if changes_by_provider_ids(binding)}
    return {
        channel_id: outcome.model_dump(mode="json")
        for channel_id, outcome in results.items()
        if channel_id in by_id and delivered_ids(outcome)
    }


def native_change(
    content: Change,
    target_before: RoomEvent | None,
    recorded: Mapping[str, Any],
    binding: ChannelBinding,
) -> Change | None:
    """*content* as *binding*'s channel is handed it natively, the ids its
    delivery of the target left set on it; ``None`` when the channel takes
    its text form instead (RFC §6.6).

    *target_before* is the target as the change's commit read it, before the
    change; *recorded* its delivery outcomes as stored when the change is
    delivered. An edit is native for a text the channel sent as one message
    and a text new content; a delete for every message it sent, a delivery
    that failed part way through included."""
    outcome = recorded.get(binding.channel_id)
    ids = delivered_ids(outcome)
    if not ids:
        return None
    if isinstance(content, DeleteContent):
        return content.model_copy(update={"target_provider_message_ids": ids})
    sent_whole = isinstance(outcome, Mapping) and outcome.get("status") == "sent"
    texts = (
        target_before is not None
        and isinstance(target_before.content, TextContent)
        and isinstance(content.new_content, TextContent)
    )
    if not (sent_whole and len(ids) == 1 and texts):
        return None
    return content.model_copy(update={"target_provider_message_ids": ids})


async def read_change_deliveries(store: ConversationStore, plan: DeliveryPlan) -> None:
    """Set on *plan*, a change's, its target's delivery outcomes as stored
    now, when one of its targets changes a message by the platform's id: the
    target's own delivery set, run before the change's in the room's lane,
    recorded them since the change's commit read it."""
    content = plan.event.content
    if not isinstance(content, EditContent | DeleteContent):
        return
    if not any(changes_by_provider_ids(binding) for binding in plan.targets):
        return
    target = await store.get_event(content.target_event_id)
    plan.change_deliveries = dict(target.delivery_results) if target is not None else {}
