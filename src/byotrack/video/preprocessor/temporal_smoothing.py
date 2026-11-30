from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import numpy as np

import byotrack
from byotrack.video.preprocessor import preprocessor

if TYPE_CHECKING:
    from collections.abc import Sequence

if sys.version_info < (3, 12):
    from typing_extensions import override
else:
    from typing import override


class TemporalGaussianSmoothing(preprocessor.VideoPreprocessor):
    """Fuse neighboring frames in time with a Gaussian kernel to increase the SNR.

    Each output frame is replaced by a Gaussian-weighted average of its temporal neighbors. By
    fusing several frames, the noise (Poisson shot noise and Gaussian read noise typical of
    microscopy) is reduced, as if the video had been acquired with a longer exposure time. This is
    particularly useful when a high-frame-rate acquisition is temporally subsampled: rather than
    discarding the extra frames, they are fused into the kept ones to recover a larger SNR.

    The averaging window spans ``±round(truncate * sigma)`` frames around the current one. Near the
    temporal boundaries the window is truncated and the weights are renormalized over the available
    frames.

    Temporal slicing (e.g. ``video[::10]``) interacts with this preprocessor through the ``on_reader``
    flag:

    * ``on_reader=True`` (default): the neighbors are the frames of the underlying reader (the slicing
      is ignored). ``sigma`` is therefore expressed in reader-frame units. This is the right mode to
      fuse the raw high-frame-rate frames when subsampling the time axis (e.g. ``video[::10]`` with
      ``sigma=1.0`` fuses ~5 of the original frames into each kept one).
    * ``on_reader=False``: the neighbors are the frames of the (temporally sliced) video. ``sigma`` is
      then expressed in output-frame units, and the smoothing is done along the subsampled timeline.

    For a raw array-like video (not a `byotrack.Video`), there is no reader/slicing distinction and
    both modes are equivalent.

    Warning:
        This preprocessor can induce a long runtime. It reads up to ``2 * round(truncate * sigma) + 1``
        frames to produce a single output frame, with no caching. It mainly relies on the sequential
        fast-reading of the `byotrack.Video` to stay efficient, so random access or large windows can
        get really slow. For the motivating use case (subsample the time axis and smooth, e.g.
        ``video[::10]`` with ``sigma=1.0``) this amounts to reading half of the original frames
        (instead of simply one out of 10).

    Warning:
        In ``on_reader`` mode, neighbors are read outside of the temporal slice. Earlier *stateful*
        preprocessors (e.g. `TemporalEqualizer`) are initialized only on the sliced frames, so their
        computed state may be inaccurate (or out of range) for those out-of-slice neighbors
        (See `byotrack.Video.clear_temporal_slicing`).

    Attributes:
        sigma (float): Standard deviation of the Gaussian kernel, in frames (reader frames if
            ``on_reader``, output frames otherwise).
        truncate (float): Truncate the kernel at ``truncate * sigma``. The half window size is
            ``round(truncate * sigma)``.
            Default: 2.0
        on_reader (bool): Smooth on the underlying reader frames (ignoring temporal slicing) rather
            than on the (sliced) video frames.
            Default: True

    """

    def __init__(self, sigma: float, truncate: float = 2.0, *, on_reader: bool = True) -> None:
        super().__init__()

        self.sigma = sigma
        self.truncate = truncate
        self.on_reader = on_reader

        self.video: Sequence[np.ndarray] | np.ndarray | None = None
        # Sliced mode only: map a reader-coordinate frame_id to its output position (see `initialize`)
        self._index_of: dict[int, int] = {}

    @override
    def initialize(
        self, video: Sequence[np.ndarray] | np.ndarray, frame_ids: list[int] | None = None
    ) -> TemporalGaussianSmoothing:
        """Initialize the preprocessor for the given video.

        Stores the video to read neighboring frames from at smoothing time. For a `byotrack.Video`,
        a shallow copy is made (to apply the preprocessors added so far without mutating the user's
        video nor recursing on this one); in ``on_reader`` mode the temporal slicing is cleared so
        that neighbors are read directly from the underlying reader.

        Args:
            video (Sequence[np.ndarray] | np.ndarray): The video to preprocess.
                Sequence of T frames (array). Each array is expected to have a shape ([D, ]H, W, C).
            frame_ids (list[int]): Optional indices of the frames in the video.
                Default: None (default to [0, ...,T-1])

        Returns:
            TemporalGaussianSmoothing: self.
        """
        super().initialize(video, frame_ids)

        if isinstance(video, byotrack.Video):
            # A shallow copy captures only the preprocessors added so far (this one is appended
            # after `initialize`), avoiding both recursion and mutation of the user's video.
            video_copy = video._copy()  # noqa: SLF001
            self.video = video_copy.clear_temporal_slicing() if self.on_reader else video_copy
        else:  # Raw array-like video: no reader/slicing distinction.
            self.video = video

        # `preprocess_frame` is always handed `frame_id` in reader coordinates (see class docstring).
        # In sliced mode, invert `frame_ids` (= [start + k * step, ...]) to recover the output
        # position from `frame_id`, without reaching into `Video._temporal_slice`.
        self._index_of = {rid: k for k, rid in enumerate(frame_ids or range(len(video)))}

        return self

    @override
    def preprocess_frame(self, frame: np.ndarray, frame_id=0) -> np.ndarray:
        half_size = round(self.truncate * self.sigma)
        if half_size < 1:  # No (or negligible) smoothing: nothing to fuse.
            return frame

        if self.video is None:
            raise RuntimeError("VideoPreprocessor is not initialized yet.")

        # Reader mode reads neighbors by reader coordinate; sliced/raw modes by output position.
        center = frame_id if self.on_reader and isinstance(self.video, byotrack.Video) else self._index_of[frame_id]

        indices = range(max(0, center - half_size), min(len(self.video), center + half_size + 1))
        weights = np.zeros((len(indices), *(1,) * len(self.shape)))
        frames = np.zeros((len(indices), *self.shape), dtype=self.dtype)
        for i, index in enumerate(indices):
            weights[i] = np.exp(-0.5 * ((center - index) / self.sigma) ** 2)
            # The current frame is already preprocessed: reuse it instead of re-reading it.
            frames[i] = frame if index == center else self.video[index]

        weights /= weights.sum()

        return (weights * frames).sum(axis=0).astype(self.dtype)

    # XXX: preprocess_video could be sped up for ndarray via a convolve, but padding is tricky.
