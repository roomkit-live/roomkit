"""Public write checks for external stores, before their wire encoding."""

from datetime import UTC, datetime, timedelta, timezone

import pytest

from roomkit.models import ChannelBinding, ChannelType, EventSource, Room, RoomEvent, TextContent
from roomkit.store import written


def _event() -> RoomEvent:
    return RoomEvent(
        room_id="room",
        source=EventSource(channel_id="sms", channel_type=ChannelType.SMS),
        content=TextContent(body="hello"),
    )


def test_event_checks_copied_fields_before_serialization() -> None:
    assert written.event(None) is None
    for value in (42, "bad\x00text", "bad\ud800text"):
        with pytest.raises(ValueError, match="room_id") as error:
            written.event(_event().model_copy(update={"room_id": value}))
        assert "bad" not in str(error.value)


def test_returned_records_have_utc_instants_and_json_values() -> None:
    instant = datetime(2026, 1, 1, 10, 15, 0, 123456, tzinfo=timezone(timedelta(hours=2)))
    original = _event().model_copy(update={"created_at": instant, "metadata": {"pair": (1, 2)}})
    saved = written.event(original)
    assert saved.created_at == instant.astimezone(UTC)
    assert saved.created_at.utcoffset() == timedelta(0)
    assert saved.metadata == {"pair": [1, 2]}
    assert original.metadata == {"pair": (1, 2)}
    assert original.created_at is instant
    room = Room(id="room", metadata={"pair": (1, 2)})
    assert written.record(room).metadata == saved.metadata
    binding = ChannelBinding(channel_id="sms", room_id="room", channel_type=ChannelType.SMS)
    assert written.binding(binding) == binding


def test_partial_writes_check_keys_and_data() -> None:
    assert written.private_state("room", "key", None) is None
    with pytest.raises(ValueError, match="key"):
        written.private_state("room", "bad\x00key", None)
    with pytest.raises(ValueError, match="channel_id"):
        written.texts("a read marker", {"channel_id": "\ud800"})
    patch = {"pair": (1, 2)}
    assert written.private_state("room", "key", patch) == {"pair": [1, 2]}
    assert written.room_metadata(patch) == {"pair": [1, 2]}
    assert written.delivery_results(patch) == {"pair": [1, 2]}
    with pytest.raises(ValueError):
        written.delivery_results({"number": float("nan")})
