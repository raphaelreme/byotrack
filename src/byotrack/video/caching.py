"""Frame caching preprocessors for `byotrack.Video`.

Preprocessing a video (normalization, registration, zoom, temporal smoothing, ...) can be expensive
and the same frames are often read many times. A `Caching` is a `VideoPreprocessor` that stores the
frame flowing through it (the output of all the preprocessors placed before it in the pipeline), so
that subsequent reads are served from the cache instead of re-reading the frame and re-running the
upstream preprocessors.

As a cache is a regular preprocessor, it is added to the pipeline with `byotrack.Video.add_preprocessor`
and can be placed anywhere in the stack. Preprocessors added *after* a cache keep the cache valid (they
run downstream, on the cached frame), which allows patterns such as::

    video.add_preprocessor(ToUint8())  # lossy, chosen explicitly in the pipeline
    video.add_preprocessor(RAMCaching(compress=True))  # losslessly cache the compact uint8 frames
    video.add_preprocessor(ToFloat32())  # expose float32 again, computed on read from the cache

Two backends are provided:

* `RAMCaching`: keep frames in memory.
* `DiskCaching`: store frames in a temporary folder (for large videos).

Both support optional lossless ZSTD compression (`compress`, defaulting to the `ZSTD_VIDEO`
environment variable). You may also subclass `Caching` to implement your own backend.
"""

from __future__ import annotations

import abc
import pathlib
import sys
import tempfile

import numpy as np

import byotrack
from byotrack.video.preprocessor.preprocessor import VideoPreprocessor

if sys.version_info < (3, 12):
    from typing_extensions import override
else:
    from typing import override

if sys.version_info >= (3, 14):
    from compression import zstd
else:
    from backports import zstd


class Caching(VideoPreprocessor, abc.ABC):
    """Abstract frame-caching preprocessor.

    A `Caching` is a passthrough `VideoPreprocessor`: it returns each frame unchanged but stores it,
    keyed on the underlying reader frame id. `byotrack.Video` short-circuits its read path on a cache
    hit, skipping the reader read and every preprocessor placed before the cache.

    Frames are serialized to `bytes` (optionally ZSTD-compressed) and reconstructed with the dtype and
    shape recorded at initialization (a cache preserves its input dtype/shape). Subclass this and
    implement `get`, `put`, `__contains__` and `clear` to provide a custom backend.

    Attributes:
        compress (bool): Whether frames are losslessly compressed (ZSTD) before being stored.
        level (int): ZSTD compression level (used when `compress` is True).

    """

    def __init__(self, *, compress: bool | None = None, level: int = 3) -> None:
        """Constructor.

        Args:
            compress (bool | None): Losslessly compress frames (ZSTD) before storing them.
                Defaults to `byotrack.ZSTD_VIDEOO` (the ``ZSTD_VIDEO`` environment variable).
                Compression is most effective on low-entropy frames (e.g. masks, quantized uint8);
                on floating point and noisy intensity frames the ratio is usually modest.
            level (int): ZSTD compression level.
                Default: 3.

        """
        super().__init__()
        self.compress = byotrack.ZSTD_VIDEO if compress is None else compress
        self.level = level

    @override
    def preprocess_frame(self, frame: np.ndarray, frame_id: int = 0) -> np.ndarray:
        if frame_id in self:
            return self.get(frame_id)

        self.put(frame_id, frame)
        return frame

    def _serialize(self, frame: np.ndarray) -> bytes:
        """Serialize a frame to (optionally compressed) bytes."""
        data = frame.tobytes()
        return zstd.compress(data, level=self.level) if self.compress else data

    def _deserialize(self, blob: bytes) -> np.ndarray:
        """Reconstruct a frame from (optionally compressed) bytes."""
        # Uses a `bytearray` so the returned array is writable and independent from the stored blob
        raw = zstd.decompress(blob) if self.compress else blob
        return np.frombuffer(bytearray(raw), dtype=self._dtype).reshape(self._shape)

    @abc.abstractmethod
    def get(self, frame_id: int) -> np.ndarray:
        """Return the cached frame for `frame_id`.

        Args:
            frame_id (int): Underlying reader frame id.

        Returns:
            np.ndarray: The cached frame of shape ([D, ]H, W, C).

        Raises:
            KeyError: if `frame_id` not in cache.

        """

    @abc.abstractmethod
    def put(self, frame_id: int, frame: np.ndarray) -> None:
        """Store `frame` for `frame_id`.

        Args:
            frame_id (int): Underlying reader frame id.
            frame (np.ndarray): The frame to cache. Shape: ([D, ]H, W, C).

        """

    @abc.abstractmethod
    def __contains__(self, frame_id: int) -> bool:
        """Whether a frame is cached for `frame_id` (should be cheap, no decoding)."""

    @abc.abstractmethod
    def clear(self) -> None:
        """Drop all cached frames and release any underlying resources (temporary files, ...)."""


class RAMCaching(Caching):
    """In-memory frame cache (frame id -> serialized frame).

    Best suited when the cached frames fit in RAM. For large videos, prefer `DiskCaching`, or enable
    `compress` to trade some CPU for memory.
    """

    def __init__(self, *, compress: bool | None = None, level: int = 3) -> None:
        super().__init__(compress=compress, level=level)
        self._data: dict[int, bytes] = {}

    @override
    def get(self, frame_id: int) -> np.ndarray:
        return self._deserialize(self._data[frame_id])

    @override
    def put(self, frame_id: int, frame: np.ndarray) -> None:
        self._data[frame_id] = self._serialize(frame)

    @override
    def __contains__(self, frame_id: int) -> bool:
        return frame_id in self._data

    @override
    def clear(self) -> None:
        self._data.clear()


class DiskCaching(Caching):
    """Disk-backed frame cache storing each frame as a file in a temporary folder.

    The temporary folder is created with `tempfile.TemporaryDirectory` and is cleaned up automatically
    when this object is garbage-collected or at interpreter exit (or explicitly with `clear`). Suited
    to large videos that do not fit in RAM.

    Attributes:
        directory (pathlib.Path): Temporary folder where frames are stored.

    """

    def __init__(self, *, compress: bool | None = None, level: int = 3, prefix: str = "ByoTrack-VideoCache-") -> None:
        """Constructor.

        Args:
            compress (bool | None): See `Caching`.
            level (int): See `Caching`.
            prefix (str): Prefix used for the temporary directory name.

        """
        super().__init__(compress=compress, level=level)
        self._tmp = tempfile.TemporaryDirectory(prefix=prefix)
        self.directory = pathlib.Path(self._tmp.name)

    def _path(self, frame_id: int) -> pathlib.Path:
        return self.directory / f"{frame_id}.bin"

    @override
    def get(self, frame_id: int) -> np.ndarray:
        path = self._path(frame_id)
        if not path.exists():
            raise KeyError(f"{frame_id}")

        return self._deserialize(path.read_bytes())

    @override
    def put(self, frame_id: int, frame: np.ndarray) -> None:
        self._path(frame_id).write_bytes(self._serialize(frame))

    @override
    def __contains__(self, frame_id: int) -> bool:
        return self._path(frame_id).exists()

    @override
    def clear(self) -> None:
        # Remove cached frames but keep the directory usable. The TemporaryDirectory finalizer still
        # removes the directory itself at garbage-collection / interpreter exit.
        for path in self.directory.glob("*.bin"):
            path.unlink()
