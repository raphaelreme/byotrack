from __future__ import annotations

import pathlib
import sys
import warnings
from typing import TYPE_CHECKING, Any, ClassVar, cast

import cv2  # type: ignore[import-untyped]
import numpy as np
import tifffile  # type: ignore[import-untyped]
from PIL import Image  # type: ignore[import-untyped]

from byotrack import utils

if TYPE_CHECKING:
    import os
    from collections.abc import Callable, Iterable, Sequence

if sys.version_info < (3, 12):
    from typing_extensions import override
else:
    from typing import override


# ruff: noqa: S101  # Let's keep using assert here

MAX_CHANNELS = 50


def slice_length(slice_: slice, shape: int) -> int:
    """Compute the number of element in a slice."""
    start, stop, step = slice_.indices(shape)
    return max((stop - start - (step > 0) + (step < 0)) // step + 1, 0)


def memmap_if_contiguous(path: str | os.PathLike, series: tifffile.TiffPageSeries, level: int = 0) -> np.memmap | None:
    """Memory-map a series whose image data is stored contiguously.

    This is the case for e.g. an ImageJ hyperstack larger than 4 GB, which tifffile stores as a
    single IFD with every frame contiguous after it. Indexing such a series page by page
    (``series[i]``) then fails, so frames are sliced lazily from the memory-map instead (which
    also avoids loading the whole stack and speeds up any contiguous TIFF).

    Args:
        path (str | os.PathLike): Path to the TIFF file.
        series (tifffile.TiffPageSeries): The series to map (``tiff.series[0].levels[level]``).
        level (int): Resolution level to map. Default: 0.

    Returns:
        np.memmap | None: A read-only memory-map of shape ``series.shape``, or None when the data
            is not memory-mappable (compressed, tiled, non-native byte order, ...).

    """
    if series.dataoffset is None:  # Not stored contiguously: keep the per-page reading.
        return None

    try:
        memory_map = tifffile.memmap(path, series=0, level=level, mode="r")
    except (ValueError, OSError):  # E.g. non-native byte order
        return None

    if memory_map.shape != series.shape:  # memmap may squeeze differently than the series
        memory_map = cast("np.memmap", memory_map.reshape(series.shape))

    return memory_map


class MetaVideoReader(type):
    """MetaClass for Video Readers.

    Each VideoReader has to define a list of supported extensions.
    The last constructed VideoReader to claim an extension will be used to open the video.
    If no one has claimed an extension the default OpenCVVideoReader is used.
    """

    supported_extensions: tuple[str, ...] = ()
    extension_to_reader: ClassVar[dict[str, MetaVideoReader]] = {}

    def __init__(cls, cls_name: str, bases: tuple, attributes: dict) -> None:
        super().__init__(cls_name, bases, attributes)

        for extension in cls.supported_extensions:
            type(cls).extension_to_reader[extension] = cls


class VideoReader(metaclass=MetaVideoReader):
    """Unified video reader api.

    Close to OpenCV API but few key differences:

    * There is always a frame loaded
    * Frame ids goes from 0 to length - 1
    * Frames are loaded in RGB.
    * It support any number of channels and 2D/3D
    * Read method is very different:

        * It retrieves the current frame then grabs the next (The other way around in opencv)
        * It returns therefore a ndarray and a bool rather than a bool and a ndarray
        * The boolean returned indicated if we can continue to read and not if the read operation has failed
    * Easy to check main attributes like:

        * frame_id
        * length
        * channels
        * shape
        * dtype
        * fps if known (-1 otherwise)

    Attributes:
        supported_extensions (tuple[str, ...]): Static attribute used by the `open` factory to automatically
            select the right VideoReader subclass for a given file extension.
        path (pathlib.Path): Path of the current video.
        released (bool): True when `release` has been called (file closed, memory freed).
        fps (int): Frame rate in frames per second. -1 if unknown.
        shape (tuple[int, ...]): Spatial dimensions of each frame ([D, ]H, W).
        channels (int): Number of channels per frame.
        length (int): Total number of frames.
        dtype (np.dtype): Data type of the frames.
        frame_id (int): Index of the current (buffered) frame.

    """

    supported_extensions: tuple[str, ...] = ()

    def __init__(self, path: str | os.PathLike, **kwargs: Any):  # noqa: ARG002
        """Constructor: Open the video file.

        Args:
            path (str | os.PathLike): Path to the video to read.
            **kwargs: Additional kwargs forwarded to the underlying video reader.

        """
        self.path = pathlib.Path(path)
        self.released = False
        self.fps = -1
        self.shape: tuple[int, ...] = (0, 0)
        self.channels = 0
        self.length = 0
        self.frame_id = 0
        self.dtype: np.dtype = np.dtype(np.uint8)

    def release(self) -> None:
        """Close the file and free memory."""
        self.released = True

    def grab(self) -> bool:
        """Grab the next frame.

        Can be faster than self.seek(self.frame_id + 1)

        Returns:
            bool: True if able to grab next frame

        """
        raise NotImplementedError

    def retrieve(self) -> np.ndarray:
        """Retrieve the current frame.

        Returns:
            np.ndarray: The current frame
                Shape: ([D, ]H, W, C)

        """
        raise NotImplementedError

    def read(self) -> tuple[np.ndarray, bool]:
        """Consume a frame. Is equivalent to retrieve + grab.

        As in this implementation there is always a current frame. It reverses OpenCV implementation
        It first retrieves then grab next frame

        Returns:
            np.ndarray: The current frame - Shape: ([D, ]H, W, C)
            bool: Whether there is a next frame to read

        """
        current_frame = self.retrieve()

        return current_frame, self.grab()

    def seek(self, frame_id: int) -> None:
        """Seek to `frame_id` and update the current frame.

        Valid frame ids are in [0, length[.

        Args:
            frame_id (int): Target frame index.

        Raises:
            EOFError: If frame_id is not in [0, length[.

        """
        raise NotImplementedError

    def tell(self) -> int:
        """Returns self.frame_id.

        Returns:
            int: current frame_id

        """
        return self.frame_id

    def _check_frame_id(self) -> None:
        """Check that the underlying data is at the right frame id."""

    @staticmethod
    def open(path: str | os.PathLike, **kwargs: Any) -> VideoReader:
        """Open a video file, choosing the right reader from the file extension.

        Directories are opened with `MultiFrameReader`.  For files, the extension is looked up in
        the ``extension_to_reader`` registry; if no match is found, `OpenCVVideoReader` is used.

        Args:
            path (str | os.PathLike): File or directory to open.
            **kwargs: Additional kwargs forwarded to the chosen VideoReader constructor.

        Returns:
            VideoReader: An open reader positioned at frame 0.

        """
        path = pathlib.Path(path)
        if path.is_dir():
            return MultiFrameReader(path, **kwargs)

        return VideoReader.extension_to_reader.get(path.suffix, OpenCVVideoReader)(path, **kwargs)


class OpenCVVideoReader(VideoReader):
    """Wrapper around opencv VideoCapture.

    Default VideoReader when opening a file.

    It only supports 2D images (grayscale or RGB).

    Attributes:
        video (cv2.VideoCapture): VideoCapture from opencv

    """

    def __init__(self, path: str | os.PathLike, **kwargs: Any):
        super().__init__(path, **kwargs)
        self.video = cv2.VideoCapture(str(path), **kwargs)
        if not self.video.grab():
            raise ValueError("No frame found in the video")

        initial_frame = self.retrieve()

        self.dtype = initial_frame.dtype
        self.channels = initial_frame.shape[-1]

        self.fps = int(self.video.get(cv2.CAP_PROP_FPS))
        self.length = int(self.video.get(cv2.CAP_PROP_FRAME_COUNT))
        self.shape = (int(self.video.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(self.video.get(cv2.CAP_PROP_FRAME_WIDTH)))

    @override
    def release(self) -> None:
        super().release()
        self.video.release()

    @override
    def grab(self) -> bool:
        grabbed = self.video.grab()
        if grabbed:
            self.frame_id += 1
        else:
            self.seek(self.frame_id)
        return grabbed

    @override
    def retrieve(self) -> np.ndarray:
        frame = self.video.retrieve()[1]

        if len(frame.shape) == 2:  # noqa: PLR2004  # pragma: no cover
            return frame[..., None]

        return np.flip(frame, -1)

    @override
    def seek(self, frame_id: int) -> None:
        if not 0 <= frame_id < self.length:
            raise EOFError(f"Seeking outside of video limits: {frame_id} not in [{0}, {self.length}[")
        self.video.set(cv2.CAP_PROP_POS_FRAMES, frame_id + 1)
        self.frame_id = frame_id

    def _check_frame_id(self) -> None:
        assert self.frame_id == self.video.get(cv2.CAP_PROP_POS_FRAMES) - 1


class ArrayVideoReader(VideoReader):
    """Fake VideoReader that directly reads in the given an array-like video.

    It's main goal is to provide a conversion from array-like videos (np.ndarray, zarr, ...).

    The array-like video is expected to be of shape: T, [D, ]H, W, C.

    Note: `path` is ignored, and the data should be provided via the `video` argument.

    Attributes:
        video (np.ndarray): Array-like video.
            Shape: (T, [D, ]H, W, C)

    """

    def __init__(self, path: str | os.PathLike, video: np.ndarray, **kwargs: Any):
        super().__init__(path, **kwargs)

        if str(path) != "":
            warnings.warn(f"ArrayVideoReader will not use the given path {path}.", stacklevel=2)

        if video.ndim < 3:  # noqa: PLR2004
            raise ValueError("The video should at least be a 3D (2D + T) array.")

        if video.ndim > 5:  # noqa: PLR2004
            raise ValueError("The video should at most be a 5D (3D + T + C) array.")

        self._add_trailing_channel_axis = False
        if video.ndim == 3:  # noqa: PLR2004
            warnings.warn("Channel dimension not found. Assuming gray-scaled video (1 channel).", stacklevel=2)
            self._add_trailing_channel_axis = True

        elif video.shape[-1] > MAX_CHANNELS and video.ndim < 5:  # noqa: PLR2004
            warnings.warn(
                f"Found dimension {video.shape[-1]} (> {MAX_CHANNELS}) on the last axis. "
                "This indicates that the channel dimension is missing. Assuming gray-scaled video (1 channel). "
                "If you do have numerous channels, please increase `MAX_CHANNELS`.",
                stacklevel=2,
            )
            self._add_trailing_channel_axis = True

        self.video = video
        self.length = video.shape[0]
        self.dtype = video.dtype

        if self._add_trailing_channel_axis:
            self.channels = 1
            self.shape = video.shape[1:]
        else:
            self.channels = video.shape[-1]
            self.shape = video.shape[1:-1]

        self._current = self.video[self.frame_id]

    @override
    def release(self) -> None:
        super().release()
        # Let's free the memory, though it will leave the Reader in a bad state.
        del self.video
        del self._current

    @override
    def grab(self) -> bool:
        if self.frame_id + 1 >= self.length:
            return False

        self.frame_id += 1
        self._current = self.video[self.frame_id]
        return True

    @override
    def seek(self, frame_id: int) -> None:
        if not 0 <= frame_id < self.length:
            raise EOFError(f"Seeking outside of video limits: {frame_id} not in [{0}, {self.length}[")

        if frame_id != self.frame_id:
            self.frame_id = frame_id
            self._current = self.video[self.frame_id]

    @override
    def retrieve(self) -> np.ndarray:
        if self._add_trailing_channel_axis:
            return np.asarray(self._current, copy=True)[..., None]

        return np.asarray(self._current, copy=True)


class PILVideoReader(VideoReader):
    """PIL-based video reader for 2D multi-frame TIFF files not supported by OpenCV.

    It only supports 2D videos. Prefer `TiffVideoReader` for broader TIFF support (3D, any channels).

    See `VideoReader` for inherited attributes.

    Attributes:
        video (PIL.Image.Image): The open PIL image (animated).

    """

    supported_extensions = (".tif", ".tiff")

    def __init__(self, path: str | os.PathLike, **kwargs: Any):
        super().__init__(path, **kwargs)
        self.video = Image.open(path, **kwargs)

        initial_frame = self.retrieve()
        self.channels = initial_frame.shape[-1]
        self.dtype = initial_frame.dtype

        self.shape = self.video.size[::-1]
        self.length = self.video.n_frames  # type: ignore[attr-defined]

    @override
    def release(self) -> None:
        super().release()
        self.video.close()

    @override
    def grab(self) -> bool:
        try:
            self.seek(self.frame_id + 1)
        except EOFError:
            return False
        else:
            return True

    @override
    def retrieve(self) -> np.ndarray:
        frame = np.array(self.video)

        if len(frame.shape) == 2:  # noqa: PLR2004
            return frame[..., None]

        return frame

    @override
    def seek(self, frame_id: int) -> None:
        self.video.seek(frame_id)
        self.frame_id = frame_id

    def _check_frame_id(self) -> None:
        assert self.frame_id == self.video.tell()


class TiffVideoReader(VideoReader):
    """Tiff video reader with tifffile. Handle 2D and 3D videos with any channels.

    Axes are inferred from the tifffile metadata and convert into (T, [D, ]H, W, C) (<=> T[Z]YXC).
    We may not support all formats, or your specific metadata can be wrong/missing. In this case,
    you can also provide the expected axes of the tifffile using an ordered string.

    For example: "TYX" for 2D videos without channel, "TCZYX" for 3D videos with channels
    (ordered by time, channel then stack), "ZTYX" for 3D videos without channels (ordered by stack then time).

    Note:
        With tifffile syntax, we use X for width, Y for height, Z for depth and
        C/S for channels (C and S are not supported together) and T for time.
        Any other letter (I, O, Q, ...) is first interpret as T if it is missing,
        then Z if it is missing, and finally it will yield an error.

    It also supports to read the tiff at a specific resolution level

    See `VideoReader` for inherited attributes.

    Attributes:
        out_axes (str): Axes order of the outputs
        level (int): Resolution level (if any)
            Default: 0 (finest level)
        in_axes (dict[str, int]): Parsed in axes
        ax_slice (dict[str, slice]): Optional slices to use on axes.

    """

    supported_extensions = (".tif", ".tiff")

    out_axes = "TZYXC"  # TZYXC = TDHWC

    def __init__(
        self,
        path: str | os.PathLike,
        level=0,
        axes: str | None = None,
        ax_slice: dict[str, slice] | None = None,
        **kwargs: Any,
    ):
        """Constructor.

        Args:
            path (str | os.PathLike): Path to the TIFF file.
            level (int): Resolution level to read (0 = finest).
                Default: 0.
            axes (str | None): Override the axes found in the TIFF metadata.
                An ordered string such as ``"TYX"`` or ``"TCZYX"``.
                Default: None (infer from metadata).
            ax_slice (dict[str, slice] | None): Optional per-axis slices applied when reading
                each frame (e.g. ``{"Z": slice(0, 10)}``). Temporal slicing is not supported here;
                use Video slicing instead.
                Default: None (no slicing).
            **kwargs: Additional kwargs forwarded to ``tifffile.TiffFile``.

        """
        super().__init__(path, **kwargs)

        if self.out_axes[-1] != "C":
            raise ValueError(f"Channels have to be the last out axes. Found {self.out_axes}.")

        self.video = tifffile.TiffFile(path, **kwargs).series[0].levels[level]
        self.level = level
        # Contiguous series (e.g. ImageJ hyperstack > 4 GB) cannot be read page by page: fall back
        # to lazily slicing a memory-map. None otherwise (keep the per-page reading).
        self._memmap = memmap_if_contiguous(path, self.video, level)
        self.ax_slice = ax_slice if ax_slice is not None else {}
        self._page_dim = len(self.video.keyframe.axes)
        self.in_axes = self._extract_axes(axes)

        self._check_slice(self.ax_slice, self.out_axes)

        shape = tuple(
            shape if axis not in self.ax_slice else slice_length(self.ax_slice[axis], shape)
            for shape, axis in zip(self.video.shape, self.axes, strict=False)
        )

        self.channels = shape[self.in_axes["C"]] if "C" in self.in_axes else 1
        self.shape = tuple(
            shape[self.in_axes[axis]] for axis in self.out_axes if axis in ("X", "Y", "Z") and axis in self.in_axes
        )
        self.length = shape[self.in_axes["T"]]
        self.dtype = self.video.dtype

        self._current = np.zeros((*shape[: self.in_axes["T"]], *shape[self.in_axes["T"] + 1 :]), dtype=self.dtype)
        self._load()

    @staticmethod
    def _check_slice(ax_slice: dict[str, slice], axes: str) -> None:
        if "T" in ax_slice:
            raise ValueError("Temporal slicing is not supported for VideoReader. It can be done though Video slicing.")

        for axis, slice_ in ax_slice.items():
            assert axis in axes, f"Unknown axis: {axis} not in {axes}"
            if slice_.step is not None and slice_.step < 1:
                raise ValueError(
                    "Negative step slicing is not supported for VideoReader. It can be done though Video slicing"
                )

    def _extract_axes(self, axes: str | None = None) -> dict[str, int]:  # noqa: C901
        if axes:
            # Check that the provided axes are valid
            assert len(set(axes)) == len(axes), "Duplicated axes"
            assert "T" in axes and "X" in axes and "Y" in axes, "Axes should include T, X and Y"  # noqa: PT018
            assert len(axes) <= 5, "The reader can only handle up to 3D + T + C"  # noqa: PLR2004
            for axis in axes:
                assert axis in self.out_axes, f"Unknown axis: {axis} not in {self.out_axes}"
            assert "T" not in axes[-self._page_dim :], "The temporal axis cannot be in the pages dimensions"
            return {axis: i for i, axis in enumerate(axes)}

        axes_squeezed = self.video.axes
        in_axes = {axis: i for i, axis in enumerate(axes_squeezed)}
        if "S" in in_axes:  # Interpret S as C if possible
            if "C" in in_axes:
                raise ValueError("Unable to parse data with two channel dimensions (C and S)")
            in_axes["C"] = in_axes.pop("S")

        # Check that everything is fine
        assert len(in_axes) == len(axes_squeezed), "Duplicated axes"
        assert 3 <= len(in_axes) <= 5, "The reader expects at least 2D + T and at most 3D + T + C"  # noqa: PLR2004
        assert "X" in in_axes and "Y" in in_axes, "Missing a spatial dimension X or Y"  # noqa: PT018
        # T is checked afterwards

        for axis in list(in_axes.keys()):
            if axis not in self.out_axes:  # An unexpected key
                if "T" not in in_axes:
                    in_axes["T"] = in_axes.pop(axis)  # Let's assume that it means T first
                elif "Z" not in in_axes:
                    in_axes["Z"] = in_axes.pop(axis)  # Let's assume that it means Z then
                else:
                    raise ValueError(f"Unable to auto-assign axe {axis}. {axes_squeezed}) => {self.out_axes} ?")

        if "T" not in in_axes:
            if "Z" not in in_axes:
                raise ValueError(f"Unable to find a temporal axis in {axes_squeezed}")

            in_axes["T"] = in_axes.pop("Z")  # Let's assume that Z is T

        assert in_axes["T"] < len(in_axes) - self._page_dim, "The temporal axis cannot be in the pages dimensions"

        return in_axes

    @property
    def axes(self) -> Iterable[str]:  # noqa: D102
        return (axis for axis, _ in sorted(self.in_axes.items(), key=lambda k_v: k_v[1]))

    # ruff: disable[ERA001]
    # def _load(self):  # Old load without slices
    #     temporal_axis = self.in_axes["T"]
    #     shape = self.video._shape_squeezed
    #     before = int(np.prod(shape[: -self._page_dim][:temporal_axis]))
    #     after = int(np.prod(shape[: -self._page_dim][temporal_axis + 1 :]))

    #     # Create a view on current
    #     current = self._current.reshape((before, after, *self.video.keyframe.shape))

    #     for i in range(before):
    #         for j in range(after):
    #             current[i, j] = self.video[(i * self.length + self.frame_id) * after + j].asarray()
    # ruff: enable[ERA001]

    def _load(self):
        temporal_axis = self.in_axes["T"]

        if self._memmap is not None:  # Contiguous series: slice the current frame from the memmap.
            index = tuple(self.frame_id if axis == "T" else self.ax_slice.get(axis, slice(None)) for axis in self.axes)
            self._current[...] = self._memmap[index]
            return

        true_shape = self.video.shape
        slices = tuple(self.ax_slice.get(axis, slice(None)) for axis in self.axes)

        # Compute stride and offset for the out of page dimensions
        strides = np.cumprod((1, *true_shape[-self._page_dim - 1 : 0 : -1]))[::-1]
        offset = np.array([0 if slice_.start is None else slice_.start for slice_ in slices])[: -self._page_dim]
        offset = (offset * strides).sum()
        strides *= np.array([1 if slice_.step is None else slice_.step for slice_ in slices])[: -self._page_dim]

        for index in np.ndindex(*self._current.shape[: -self._page_dim]):
            index_list = list(index)
            index_list.insert(temporal_axis, self.frame_id)

            i = int(offset + np.sum(np.array(index_list) * strides))
            self._current[index] = self.video[i].asarray()[slices[-self._page_dim :]]

    @override
    def release(self) -> None:
        super().release()
        if self._memmap is not None:
            self._memmap._mmap.close()  # type: ignore[attr-defined]  # noqa: SLF001
            self._memmap = None
        self.video.parent.close()

    @override
    def grab(self) -> bool:
        if self.frame_id + 1 >= self.length:
            return False

        self.frame_id += 1
        self._load()
        return True

    @override
    def seek(self, frame_id: int) -> None:
        if not 0 <= frame_id < self.length:
            raise EOFError(f"Seeking outside of video limits: {frame_id} not in [{0}, {self.length}[")

        if frame_id != self.frame_id:
            self.frame_id = frame_id
            self._load()

    @override
    def retrieve(self) -> np.ndarray:
        # Permute axes into [Z]YXC
        frame = self._current.transpose(
            tuple(
                self.in_axes[axis] - (self.in_axes[axis] > self.in_axes["T"])  # After T => -1 in axis as T is gone
                for axis in self.out_axes
                if axis in self.in_axes and axis != "T"
            )
        )

        if "C" not in self.in_axes:
            frame = frame[..., None]

        # Return a contiguous copy of self._current
        return frame.copy("C")


class FrameTiffLoader:
    """Load a single frame stored in a TiffFile with tifffile.

    It handle 2D and 3D videos with any channels. Axes are inferred from the tifffile
    metadata and convert into ([D, ]H, W, C) (<=> [Z]YXC).

    We may not support all formats, or your specific metadata can be wrong/missing. In this case,
    you can also provide the expected axes of the tifffile using an ordered string.

    For example: "YX" for 2D videos without channel, "CZYX" for 3D videos with channels
    (ordered by channel then stack).

    Note:
        With tifffile syntax, we use X for width, Y for height, Z for depth and
        C/S for channels (C and S are not supported together). Any other letter
        (T, I, O, Q, ...) is either interpreted as Z if it is missing, or it will
        yield an error.

    It also supports to read the tiff at a specific resolution level.

    Attributes:
        out_axes (str): Axes order of the outputs.
        level (int): Resolution level to read.
            Default: 0 (finest level).
        axes (str | None): Override for the axes found in the TIFF metadata.
            Default: None (infer from metadata).
        ax_slice (dict[str, slice]): Per-axis slices applied when reading each frame.
            Default: {} (no slicing).

    """

    out_axes = "ZYXC"  # ZYXC = DHWC

    def __init__(self, level=0, axes: str | None = None, ax_slice: dict[str, slice] | None = None):
        self.level = level
        self.axes = axes
        self.ax_slice = {} if ax_slice is None else ax_slice

        TiffVideoReader._check_slice(self.ax_slice, self.out_axes)  # noqa: SLF001

        assert self.out_axes[-1] == "C", "Channels have to be the last out axis"

        if self.axes:
            # Check that the provided axes are valid

            assert len(set(self.axes)) == len(self.axes), "Duplicated axes"
            assert "X" in self.axes and "Y" in self.axes, "Missing a spatial dimension X or Y"  # noqa: PT018
            assert len(self.axes) <= 4, "The frame loader can only load up to 3D + C images"  # noqa: PLR2004
            for axis in self.axes:
                assert axis in self.out_axes, f"Unknown axis: {axis} not in {self.out_axes}"

    def _extract_axes(self, series: tifffile.TiffPageSeries) -> dict[str, int]:
        if self.axes:
            return {axis: i for i, axis in enumerate(self.axes)}

        axes_squeezed = series.axes
        axes = {axis: i for i, axis in enumerate(axes_squeezed)}
        if "S" in axes:
            if "C" in axes:
                raise ValueError("Unable to parse data with two channel dimensions (C and S)")
            axes["C"] = axes.pop("S")

        # Check that everything is fine
        assert len(axes) == len(axes_squeezed), "Duplicated axes"
        assert "X" in axes and "Y" in axes, "Missing a spatial dimension X or Y"  # noqa: PT018
        assert len(series.axes) <= 4, "The frame loader can only load up to 3D + C images"  # noqa: PLR2004

        for axis in list(axes.keys()):
            if axis not in self.out_axes:  # An unexpected key
                if "Z" not in axes:
                    axes["Z"] = axes.pop(axis)  # Let's assume that it means Z
                else:
                    raise ValueError(f"Unable to parse the tiff axes: {axis} ({axes_squeezed}) not in {self.out_axes}.")

        return axes

    def __call__(self, path: str | os.PathLike) -> np.ndarray:  # noqa: D102
        tiff = tifffile.TiffFile(path)
        series = tiff.series[0].levels[self.level]
        axes = self._extract_axes(series)

        if not self.ax_slice:
            output = tiff.asarray(series=0, level=self.level, squeeze=True)
            assert output.shape == series.shape, "Unable to read at the expected shape"
        else:
            slices = tuple(
                slice(None) if axis not in self.ax_slice else self.ax_slice[axis]
                for axis in (axis for axis, _ in sorted(axes.items(), key=lambda k_v: k_v[1]))
            )
            # Contiguous series (e.g. a 3D ImageJ stack > 4 GB) cannot be read page by page.
            output = self._read_slice(series, slices, memmap_if_contiguous(path, series, self.level))

        # Permute axes into [Z]YXC
        output = output.transpose(tuple(axes[axis] for axis in self.out_axes if axis in axes))

        if "C" not in axes:
            output = output[..., None]

        return output

    @staticmethod
    def _read_slice(
        series: tifffile.TiffPageSeries, slices: tuple[slice, ...], memory_map: np.memmap | None = None
    ) -> np.ndarray:
        """Read the series using the given slice."""
        if memory_map is not None:  # Contiguous series: slice straight from the memory-map.
            return np.asarray(memory_map[slices])

        page_dim = len(series.keyframe.axes)

        true_shape = series.shape
        final_shape = tuple(slice_length(slice_, shape) for slice_, shape in zip(slices, true_shape, strict=False))

        # Compute stride and offset for the out of page dimensions
        strides = np.cumprod((1, *true_shape[-page_dim - 1 : 0 : -1]))[::-1]
        offset = np.array([0 if slice_.start is None else slice_.start for slice_ in slices])[:-page_dim]
        offset = (offset * strides).sum()
        strides *= np.array([1 if slice_.step is None else slice_.step for slice_ in slices])[:-page_dim]

        output = np.zeros(final_shape, dtype=series.keyframe.dtype)

        for index in np.ndindex(*final_shape[:-page_dim]):
            i = int(offset + np.sum(np.array(index) * strides))
            output[index] = series[i].asarray()[slices[-page_dim:]]  # type: ignore[union-attr]

        return output


def pil_loader(path: str | os.PathLike) -> np.ndarray:
    """Load a 2D image with PIL.

    Args:
        path (str | os.PathLike): Path to the image file.

    Returns:
        np.ndarray: The loaded frame.
            Shape: (H, W, C).

    """
    frame: np.ndarray = np.array(Image.open(path))

    if len(frame.shape) == 2:  # noqa: PLR2004
        return frame[..., None]

    return frame


class MultiFrameReader(VideoReader):
    """Read video from a list of files inside a folder.

    By default, it will find the alphanumerically sorted list of paths
    that shares the most common extension in the folder. The extension may be provided by the user.

    You can provide your own list of paths (absolute paths). The folder path is then ignored.

    Finally, you may also provide your own loading function to load each frame as a numpy array.

    See `VideoReader` for inherited attributes.

    Attributes:
        paths (list[pathlib.Path]): Sorted list of Paths to each frame of the video.
        frame_loader (Callable[[str | os.PathLike], np.ndarray]): Loads frame from their associated files.

    """

    def __init__(
        self,
        path: str | os.PathLike,
        paths: Sequence[str | os.PathLike] | None = None,
        extension: str | None = None,
        frame_loader: Callable[[str | os.PathLike], np.ndarray] | None = None,
        **kwargs: Any,
    ):
        """Constructor.

        Args:
            path (str | os.PathLike): Root folder. Ignored when `paths` is provided.
            paths (list[str | os.PathLike] | None): Explicit list of frame file paths (absolute).
                When provided, `path` and `extension` are ignored.
                Default: None (discover frames inside `path`).
            extension (str | None): File extension filter (e.g. ``".tif"``).
                When None, the most common extension in the folder is used.
                Default: None.
            frame_loader (Callable | None): Function ``(path) -> np.ndarray`` that loads a single
                frame. When None, a `FrameTiffLoader` is used for TIFF files and `pil_loader`
                otherwise.
                Default: None.
            **kwargs: Additional kwargs forwarded to the frame loader constructor
                (only used when `frame_loader` is None).

        """
        super().__init__(path, **kwargs)

        if paths:
            self.paths = [pathlib.Path(path) for path in paths]
            assert len({path.suffix for path in self.paths}) == 1, "Found several extensions in paths"
        else:
            files = [file for file in self.path.iterdir() if file.is_file()]

            if not files:
                raise ValueError("No frame found in the video.")

            if extension is None:
                extensions: dict[str, int] = {}
                for file in files:
                    extensions[file.suffix] = extensions.get(file.suffix, 0) + 1

                extension = max(extensions.items(), key=lambda k_v: k_v[1])[0]

            self.paths = utils.sorted_alphanumeric(file for file in files if file.suffix == extension)

        if frame_loader is None:
            frame_loader = FrameTiffLoader(**kwargs) if self.paths[0].suffix in (".tif", ".tiff") else pil_loader
        self.frame_loader = frame_loader

        self.length = len(self.paths)

        first_frame = self.retrieve()
        self.shape = first_frame.shape[:-1]
        self.channels = first_frame.shape[-1]
        self.dtype = first_frame.dtype

    @override
    def grab(self) -> bool:
        if self.frame_id + 1 >= self.length:
            return False

        self.frame_id += 1
        return True

    @override
    def seek(self, frame_id: int) -> None:
        if not 0 <= frame_id < self.length:
            raise EOFError(f"Seeking outside of video limits: {frame_id} not in [{0}, {self.length}[")

        self.frame_id = frame_id

    @override
    def retrieve(self) -> np.ndarray:
        # TODO: Do the read in grab/seek and store in a _current attribute to have a fast retrieve ?
        return self.frame_loader(self.paths[self.frame_id])
