"""Local triggers, speech pause and interruption."""

import asyncio

from roomkit.video import FrameSelection
from roomkit.voice import SpeechGate


async def test_speech_gates_only_the_current_segment() -> None:
    gate = SpeechGate()
    original = gate.revision
    old = gate.begin()
    pending = asyncio.create_task(gate.wait(original))
    current = gate.begin()
    assert not gate.commit(old, "late")
    gate.resume(old)
    await asyncio.sleep(0)
    assert not pending.done()
    assert not gate.commit(current, " ")
    gate.resume(current)
    assert await pending
    current = gate.begin()
    assert gate.commit(current, "continue")
    assert not gate.commit(current, "duplicate")
    gate.resume(current)
    assert not await gate.wait(original)
    assert await gate.wait(gate.revision)
    gate.begin()
    gate.stop()
    assert not await gate.wait(None)


def test_selecting_a_changed_frame_requires_opt_in() -> None:
    frames = FrameSelection()
    assert frames.accepts("speech") and frames.accepts("action") and frames.accepts("request")
    assert not frames.accepts("change")
    assert FrameSelection(on_change=True).accepts("change")
