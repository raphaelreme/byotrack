from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import numpy as np

from byotrack.video.preprocessor import preprocessor

if TYPE_CHECKING:
    from collections.abc import Sequence

if sys.version_info < (3, 12):
    from typing_extensions import override
else:
    from typing import override


def convert_dtype(
    frame: np.ndarray,
    dtype: np.dtype,
    *,
    scale: bool = True,
    source_range: tuple[float, float] | None = None,
) -> np.ndarray:
    """Convert a frame (or whole video) to `dtype`, optionally rescaling intensities.

    Follows the "usual" convention: integers encode the unit range [0, 1] at their full range, so conversions
    rescale by the dtype limits. Conversions compose and round-trip, e.g. float [0, 1] ->
    uint8 -> float [0, 1] recovers the original up to the quantization error.

    When `scale` is True, the mapping is:

    * float -> integer: ``round(clip(x, 0, 1) * iinfo(dtype).max)`` (``x`` is assumed in
      `source_range`, defaulting to [0, 1]). Clipping avoids silent integer overflow.
    * integer -> float: ``x / iinfo(x.dtype).max`` (in [0, 1]).
    * integer -> integer: rescaled through the unit range.
    * float -> float: a plain cast (no scaling, no clipping) -- a non-normalized float stays untouched.

    When `scale` is False, a plain ``astype`` is done (no rescaling), e.g. to reinterpret values that
    already fit the target range.

    Note:
        Assumes non-negative (unsigned) integer frames, which is the intensity-image convention.

    Args:
        frame (np.ndarray): The frame (or video) to convert.
        dtype (np.dtype): Target dtype (integer or floating).
        scale (bool): Whether to rescale intensities by the dtype ranges (see above).
            Default: True.
        source_range (tuple[float, float] | None): Range of the input values for a float source when
            converting to an integer dtype. Values are mapped from this range onto [0, 1] before
            scaling to the integer range.
            Default: None ([0, 1], the normalized convention).

    Returns:
        np.ndarray: The converted frame. Shape is preserved.

    """
    if frame.dtype == dtype:
        return frame.copy()

    source_integer = np.issubdtype(frame.dtype, np.integer)
    target_integer = np.issubdtype(dtype, np.integer)

    source_maximum = np.iinfo(frame.dtype).max if source_integer else np.finfo(frame.dtype).max
    target_maximum = np.iinfo(dtype).max if target_integer else np.finfo(dtype).max

    if not scale or not (source_integer or target_integer):  # float -> float | no scale
        return frame.astype(dtype)  # Raw casting, assumes that scale works

    if source_integer and not target_integer:  # int -> float
        frame = frame.astype(dtype)
        frame /= source_maximum
        return frame

    # Target is int
    if source_integer:  # int -> int
        frame = frame.astype(np.float32)
        frame *= target_maximum / source_maximum
    else:  # float -> int
        frame = frame.copy()
        if source_range is not None:
            frame -= source_range[0]
            frame /= source_range[1] - source_range[0]

        np.clip(frame, 0.0, 1.0, frame)
        frame *= target_maximum

    # Final int conversion
    np.round(frame, out=frame)
    return frame.astype(dtype)


class ToDtype(preprocessor.VideoPreprocessor):
    """Convert each frame to a target dtype, optionally rescaling intensities.

    By default (`scale=True`), intensities are rescaled according to the dtype ranges, treating
    integers as the unit range [0, 1] at their full range (the scikit-image / torchvision convention).
    See `convert_dtype` for the exact mapping. This is the natural tool to store a compact (e.g. uint8)
    representation of normalized frames and restore them downstream, for example to cache a compressed
    video::

        video.add_preprocessor(IntensityNormalizer(0.01, 0.999))  # -> float32 in [0, 1]
        video.add_preprocessor(ToUint8())  # compact, lossy
        video.add_preprocessor(RAMCaching(compress=True))  # cache the uint8 frames
        video.add_preprocessor(ToFloat32())  # back to float32 on read

    For non-normalized inputs (e.g. raw uint16 spanning a narrow range, or an un-normalized float from
    `TemporalEqualizer`), normalize first (`IntensityNormalizer` estimates the range), or pass an
    explicit `source_range`.

    Note: dtype conversion is lossy (quantization). The frame shape is preserved.

    Attributes:
        scale (bool): Whether to rescale intensities by the dtype ranges.
        source_range (tuple[float, float] | None): Input range of a float source when converting to an
            integer dtype. Default: None ([0, 1]).

    """

    def __init__(
        self,
        dtype: np.typing.DTypeLike,
        *,
        scale: bool = True,
        source_range: tuple[float, float] | None = None,
    ):
        super().__init__()

        self._dtype = np.dtype(dtype)
        if not (np.issubdtype(self._dtype, np.integer) or np.issubdtype(self._dtype, np.floating)):
            raise ValueError(f"Unsupported dtype {self._dtype}: expected an integer or floating dtype.")

        self.scale = scale
        self.source_range = source_range

    @override
    def initialize(self, video: Sequence[np.ndarray] | np.ndarray, frame_ids: list[int] | None = None) -> ToDtype:
        """Initialize the preprocessor for the given video.

        This preserves the `shape` but changes the `dtype` to the target dtype.

        Args:
            video (Sequence[np.ndarray] | np.ndarray): The video to preprocess.
                Sequence of T frames (array). Each array is expected to have a shape ([D, ]H, W, C).
            frame_ids (list[int]): Optional indices of the frames in the video. Unused.
                Default: None

        Returns:
            ToDtype: self.
        """
        dtype = self._dtype

        super().initialize(video, frame_ids)

        self._dtype = dtype  # super().initialize reset it to the input dtype

        return self

    @override
    def preprocess_frame(self, frame: np.ndarray, frame_id=0) -> np.ndarray:
        return convert_dtype(frame, self.dtype, scale=self.scale, source_range=self.source_range)

    @override
    def preprocess_video(
        self, video: Sequence[np.ndarray] | np.ndarray, frame_ids: list[int] | None = None
    ) -> np.ndarray:
        if not isinstance(video, np.ndarray):
            return super().preprocess_video(video, frame_ids)

        # Initialize for this video, then convert the whole array at once (an element-wise operation).
        self.initialize(video, frame_ids)
        return convert_dtype(video, self.dtype, scale=self.scale, source_range=self.source_range)


class ToUint8(ToDtype):
    """Convert each frame to uint8. See `ToDtype`."""

    def __init__(self, *, scale: bool = True, source_range: tuple[float, float] | None = None):
        super().__init__(np.uint8, scale=scale, source_range=source_range)


class ToUint16(ToDtype):
    """Convert each frame to uint16. See `ToDtype`."""

    def __init__(self, *, scale: bool = True, source_range: tuple[float, float] | None = None):
        super().__init__(np.uint16, scale=scale, source_range=source_range)


class ToFloat32(ToDtype):
    """Convert each frame to float32. See `ToDtype`.

    With `scale=True` (default), integer inputs are mapped to [0, 1]; float inputs are left untouched.
    """

    def __init__(self, *, scale: bool = True):
        super().__init__(np.float32, scale=scale)
