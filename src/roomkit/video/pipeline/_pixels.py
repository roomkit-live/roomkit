"""Tightly packed RoomKit pixels in the array layout expected by PyAV."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from roomkit.video.video_frame import VideoFrame


def raw_image(frame: VideoFrame) -> Any:
    """Build an AV frame without changing the declared pixel format."""
    import av
    import numpy as np

    pix_fmt = frame.codec.removeprefix("raw_")
    # PyAV stacks the chroma planes below luma in both 4:2:0 layouts.
    arr = np.frombuffer(frame.data, dtype=np.uint8)
    if pix_fmt in {"yuv420p", "nv12"}:
        arr = arr.reshape(frame.height * 3 // 2, frame.width)
    else:
        arr = arr.reshape(frame.height, frame.width, 3)
    return av.VideoFrame.from_ndarray(arr, format=pix_fmt)
