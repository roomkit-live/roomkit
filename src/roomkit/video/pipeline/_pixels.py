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
    pixels = np.frombuffer(frame.data, dtype=np.uint8)
    if pix_fmt in {"yuv420p", "nv12"}:
        arr = _stacked_420(pixels, pix_fmt, frame.width, frame.height)
    else:
        arr = pixels.reshape(frame.height, frame.width, 3)
    return av.VideoFrame.from_ndarray(arr, format=pix_fmt)


def _stacked_420(pixels: Any, pix_fmt: str, width: int, height: int) -> Any:
    """4:2:0 pixels as PyAV takes them: the chroma planes stacked below luma.

    That layout holds even sizes only, while the chroma planes of an odd one
    are rounded up: its last column or row is left out.
    """
    import numpy as np

    even_w, even_h = width & ~1, height & ~1
    if (even_w, even_h) == (width, height):
        return pixels.reshape(height * 3 // 2, width)
    luma, chroma = pixels[: width * height], pixels[width * height :]
    chroma_w, chroma_h = (width + 1) // 2, (height + 1) // 2
    if pix_fmt == "nv12":
        chroma = chroma.reshape(chroma_h, chroma_w * 2)[: even_h // 2, :even_w]
    else:
        chroma = chroma.reshape(2, chroma_h, chroma_w)[:, : even_h // 2, : even_w // 2]
    return np.concatenate(
        [luma.reshape(height, width)[:even_h, :even_w], chroma.reshape(even_h // 2, even_w)]
    )
