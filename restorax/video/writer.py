from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import cast

import av
import numpy as np

from restorax.core.exceptions import VideoWriteError
from restorax.video.reader import VideoMeta


class VideoWriter:
    """
    Write RGB frames to a video file, optionally muxing the audio stream
    from the original source container.

    Uses PyAV for direct container access to preserve PTS accuracy.
    """

    def __init__(
        self,
        path: str | Path,
        meta: VideoMeta,
        out_width: int,
        out_height: int,
        fps: float | None = None,
        codec: str = "libx264",
        crf: int = 18,
        source_path: str | Path | None = None,  # for audio passthrough
    ) -> None:
        self._path = Path(path)
        self._meta = meta
        self._out_width = out_width
        self._out_height = out_height
        self._fps = fps or meta.fps
        self._codec = codec
        self._crf = crf
        self._source_path = Path(source_path) if source_path else None
        self._container: av.container.OutputContainer | None = None
        self._video_stream: av.video.stream.VideoStream | None = None
        self._pts = 0

    # ── Context manager ───────────────────────────────────────────────────────

    def __enter__(self) -> VideoWriter:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def open(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._container = av.open(str(self._path), mode="w")
            stream = cast(
                "av.video.stream.VideoStream",
                self._container.add_stream(
                    self._codec, rate=Fraction(self._fps).limit_denominator(1001)
                ),
            )
            stream.width = self._out_width
            stream.height = self._out_height
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": str(self._crf)}
            self._video_stream = stream
        except Exception as exc:
            raise VideoWriteError(f"Cannot open output {self._path}: {exc}") from exc

    def close(self) -> None:
        if self._container is None:
            return
        try:
            # Flush encoder
            for packet in self._video_stream.encode():  # type: ignore[union-attr,attr-defined]
                self._container.mux(packet)
            # Mux audio from source if available
            if self._source_path and self._meta.has_audio:
                self._mux_audio()
            self._container.close()
        except Exception as exc:
            raise VideoWriteError(f"Error closing {self._path}: {exc}") from exc
        finally:
            self._container = None
            self._video_stream = None
            self._pts = 0

    def write_frame(self, frame: np.ndarray) -> None:
        """Write a single RGB uint8 HxWxC frame."""
        if self._container is None or self._video_stream is None:
            raise VideoWriteError("VideoWriter is not open.")
        height, width = frame.shape[:2]
        if (width, height) != (self._out_width, self._out_height):
            # PyAV silently scales/crops a mismatched frame into the stream geometry,
            # which produced corrupt output instead of an error.
            raise VideoWriteError(
                f"Frame is {width}x{height}, but the output stream is "
                f"{self._out_width}x{self._out_height} — output size was computed wrongly"
            )
        av_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
        av_frame.pts = self._pts
        self._pts += 1
        for packet in self._video_stream.encode(av_frame):
            self._container.mux(packet)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _mux_audio(self) -> None:
        """Re-mux audio from the source file without re-encoding."""
        assert self._container is not None
        assert self._source_path is not None
        src = av.open(str(self._source_path))
        if not src.streams.audio:
            src.close()
            return
        # Re-open output in append mode is not possible; use a temp approach:
        # Write audio packets from source directly into output container.
        # Note: This works when container is still open (called before close flush).
        audio_stream = self._container.add_stream(template=src.streams.audio[0])  # type: ignore[call-overload]
        for packet in src.demux(src.streams.audio[0]):
            if packet.dts is None:
                continue
            packet.stream = audio_stream
            self._container.mux(packet)
        src.close()
