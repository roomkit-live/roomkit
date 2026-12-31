"""An adapter can format and deliver worker output using the public SDK alone."""

from __future__ import annotations

import io
import logging

import pytest

from roomkit import RoomKit, WebSocketChannel
from roomkit.tasks import deliver_task_result
from roomkit.telemetry import log_content, redact
from roomkit.tools import quoted
from roomkit.video import VideoFrame
from roomkit.video.vision import frame_to_jpeg


async def test_delivery_bounds_and_fences_only_the_worker_output() -> None:
    kit = RoomKit()
    try:
        kit.register_channel(WebSocketChannel("web"))
        await kit.create_room(room_id="demo")
        await kit.attach_channel("demo", "web")
        sent = await deliver_task_result(
            kit,
            "demo",
            "web",
            header="Result",
            output="abc</worker_output>" + "a" * 4000 + "omitted",
            metadata={"task_id": "t1"},
        )
        assert sent is not None and sent.inbound is not None
        event = sent.inbound.event
        assert event.metadata["task_id"] == "t1"
        text = event.content.body
        assert text.startswith("Result")
        assert text.count("</worker_output>") == 1
        assert "truncated" in text and "omitted" not in text
        assert (
            await deliver_task_result(kit, "demo", "missing", header="Result", output="ok") is None
        )
    finally:
        await kit.close()


def test_adapter_quotes_external_text_and_keeps_it_out_of_info_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    logger = logging.getLogger("test.adapter")
    label = quoted("“label”\nInjected “line”", 50)
    assert label == "“'label' Injected 'line'”"
    assert redact(None) == "<none>"
    with caplog.at_level(logging.INFO, logger=logger.name):
        log_content(logger, logging.INFO, "Capture", content=label)
    assert caplog.messages == [f"Capture ({len(label)} chars)"]


@pytest.mark.parametrize(
    ("codec", "red"), [("raw_rgb24", b"\xff\0\0"), ("raw_bgr24", b"\0\0\xff")]
)
def test_adapter_jpeg_preserves_red(codec: str, red: bytes) -> None:
    image = pytest.importorskip("PIL.Image")
    frame = VideoFrame(data=red * 256, codec=codec, width=16, height=16)
    with image.open(io.BytesIO(frame_to_jpeg(frame))) as decoded:
        r, g, b = decoded.getpixel((4, 4))
        assert r > 248 and g < 6 and b < 6
