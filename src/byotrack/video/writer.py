"""Memory-efficient TIFF writing: stream frames to disk without holding the whole video in RAM."""

from __future__ import annotations

import pathlib
import struct
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import tifffile  # type: ignore[import-untyped]
import tqdm.auto as tqdm

if TYPE_CHECKING:
    import os
    from collections.abc import Iterable


# Maximum data size (in bytes) that fits in the classic ImageJ/TIFF format: 4 GiB minus a small
# header margin (tifffile's own threshold). Above it, classic 32-bit TIFF offsets overflow and
# tifffile stores ImageJ hyperstacks as a *single* IFD (readable by byotrack only through
# memory-mapping), so we switch to OME-TIFF + BigTIFF. Exposed as a module constant so tests can
# monkeypatch it to a tiny value and exercise the auto BigTIFF/OME switch with small data.
IMAGEJ_SIZE_LIMIT = 2**32 - 2**25


def save_frames_to_tiff(  # noqa: PLR0913
    frames: Iterable[np.ndarray],
    shape: tuple[int, ...],
    dtype: np.dtype,
    path: str | os.PathLike,
    *,
    imagej: bool | None = None,
    ome: bool | None = None,
    bigtiff: bool | None = None,
    compression: str | int | None = None,
    progress_bar: str | None = "Saving to tiff...",
    **kwargs: Any,
) -> None:
    """Stream a sequence of frames to a single TIFF file, one frame at a time.

    Never holds more than one frame in memory, so it can save arbitrarily long videos (or
    segmentation stacks).

    Frames use the byotrack layout ``(T, [Z, ]Y, X, C)`` (channel last, always present).
    The channel is moved before ``Y, X`` (the ImageJ/OME ``TZCYX`` convention); both writing paths
    (ImageJ and OME) drop it when it is a singleton, so grayscale data still lands as a clean
    ``TYX``/``TZYX`` file.

    Two strategies are used, selected automatically:

    * **No compression:** the file is pre-allocated and memory-mapped (`tifffile.memmap(shape=...)`),
      then frames are written straight to disk. This preserves the hyperstack axes (T, Z, C) so the
      file opens as a proper hyperstack in Fiji/napari. The default format is **OME-TIFF**
      (BigTIFF kicks in automatically above 4 GB) -- a well-specified, portable format valid at
      any size. Pass ``imagej=True`` for a native ImageJ hyperstack instead (note: ImageJ files
      above 4 GB are a non-conformant single-IFD TIFF only ImageJ-aware readers can open).
    * **With compression:** each 2D plane is streamed as a compressed page into a *recognized*
      **ImageJ hyperstack** (the ImageJ description is hand-written on the first page; tifffile's
      native ImageJ writer cannot compress incrementally, and OME cannot be compressed as a stream
      at all). Axes (T, Z, C) are preserved, so Fiji/TrackMate open it as a proper hyperstack.
      A classic compressed ImageJ file is capped at 4 GB (32-bit offsets); on overflow a clear
      error asks for ``bigtiff=True``, which lifts the cap with a BigTIFF ImageJ hyperstack
      (non-conformant but read by modern ImageJ/Fiji and Bio-Formats).

    Args:
        frames (Iterable[np.ndarray]): Iterable yielding the ``T`` frames one by one. Each frame
            must have shape ``shape[1:]`` (i.e. ``([Z, ]Y, X, C)``) and dtype ``dtype``.
        shape (tuple[int, ...]): Full shape of the stack in byotrack layout ``(T, [Z, ]Y, X, C)``
            (4 or 5 axes; the channel axis is always last, even when it is a singleton).
        dtype (np.dtype): Data type of the frames. Safe across all formats: ``uint8``, ``uint16``,
            ``int16`` and ``float32``. OME-TIFF additionally supports ``uint32``, ``int8``/``int32``,
            ``float64`` and ``complex64``; the ImageJ and compressed paths do not.
        path (str | os.PathLike): Output ``.tif``/``.tiff`` path.
        imagej (bool | None): Request the native ImageJ hyperstack format (mutually exclusive with
            ``ome`` -- passing both raises). Default: None (OME-TIFF without compression; the ImageJ
            format is always used with compression, regardless of this flag).
        ome (bool | None): Request the OME-TIFF format (mutually exclusive with ``imagej``). Default:
            None (OME-TIFF without compression; ignored with compression -- always ImageJ). Without
            compression, explicitly disabling both ``imagej`` and ``ome`` writes a plain
            (non-hyperstack, tifffile 'shaped') TIFF.
        bigtiff (bool | None): Force (``True``) or forbid (``False``) BigTIFF. Default: None.
            Without compression: auto -- BigTIFF above 4 GB (classic TIFF otherwise; the ImageJ
            format is never combined with BigTIFF on this path). With compression: ``bigtiff=True``
            writes a BigTIFF ImageJ hyperstack, lifting the 4 GB cap.
        compression (str | int | None): Compression passed to tifffile (e.g. ``"zlib"``). When
            compression is enabled, the file is stored in ImageJ format, even if ``ome=True``.
            Default: None. Any falsy value (``None``, ``False``, ``0``) means no compression and
            enables the memory-mapped, hyperstack-preserving path.
        progress_bar (str | None): If a string, display a tqdm progress bar over the frames with
            this description; if None, no progress bar. Default: ``"Saving to tiff..."``.
        **kwargs: Additional arguments forwarded to the underlying tifffile call
            (`tifffile.imwrite` for the uncompressed path, `TiffWriter.write` for the compressed
            path), e.g. ``photometric``, ``predictor``, ``resolution``.

    Raises:
        ValueError: If ``shape`` is not the ``(T, [Z, ]Y, X, C)`` layout (4 or 5 axes); if both
            ``imagej`` and ``ome`` are requested; or if a compressed ImageJ file exceeds 4 GB
            without ``bigtiff=True``.

    """
    if imagej and ome:
        raise ValueError("`imagej` and `ome` are mutually exclusive formats; set at most one of them.")

    shape, axes, frames = _to_tiff_layout(frames, shape)
    frames = tqdm.tqdm(frames, total=shape[0], desc=progress_bar, disable=progress_bar is None)

    if compression:  # Any falsy value (None, False, 0) means no compression -> memory-mapped path.
        # Compression can only be streamed as an ImageJ hyperstack: OME's reader won't stitch
        # streamed compressed pages into one series, and tifffile's native ImageJ writer needs
        # contiguous data -- so we hand-write the ImageJ description on the first page (ImageJ reads
        # `images=N` sequential planes, tolerating compression). The compressed size is unknowable
        # ahead of time, so a classic ImageJ file is written by default (capped at 4 GB; a clear
        # error asks for bigtiff on overflow), and bigtiff=True produces a (nonconformant but widely
        # read) BigTIFF ImageJ hyperstack with no size limit.
        if ome or imagej is False:
            warnings.warn(
                "Compressed stacks are always written as an ImageJ hyperstack "
                "(OME/plain TIFF cannot be streamed with compression).",
                stacklevel=2,
            )
        _write_imagej_compressed(
            frames, shape, path, axes=axes, bigtiff=bool(bigtiff), compression=compression, **kwargs
        )
        return

    # No compression: pre-allocate and stream through a memory-map (preserves hyperstack axes).
    # Default to OME-TIFF (portable, valid at any size); imagej=True opts into ImageJ. Explicitly
    # disabling both (imagej=False and ome=False) falls through to a plain (tifffile 'shaped') TIFF.
    large = int(np.prod(shape)) * np.dtype(dtype).itemsize > IMAGEJ_SIZE_LIMIT
    if imagej:
        ome = False
    elif ome is None:
        ome = True

    if imagej and large:
        warnings.warn(
            "An ImageJ hyperstack larger than 4 GB is a non-conformant TIFF (stored as a single "
            "IFD): only ImageJ-aware readers (ImageJ/Fiji, ByoTrack, ...) can open it. Prefer ome=True.",
            stacklevel=2,
        )

    if bigtiff is None:
        # Uncompressed ImageJ reaches >4 GB on its own (a single contiguous IFD), so it never needs
        # -- and is not conformant with -- BigTIFF; only OME uses BigTIFF above 4 GB here. The
        # compressed path is the opposite: compression rules out that single-IFD trick, so there
        # BigTIFF is the *only* way past 4 GB (hence `bigtiff=True` -> BigTIFF ImageJ).
        bigtiff = large and not imagej

    # Pre-allocate the file (sparse: only the header/metadata is written up front; the pixel region
    # is a hole) and memory-map it in one call -- `memmap` forwards the format kwargs to its internal
    # `imwrite` and returns the data offset directly. Frames are then streamed straight to disk.
    memory_map = tifffile.memmap(
        path,
        shape=tuple(shape),
        dtype=dtype,
        metadata={"axes": axes},
        imagej=bool(imagej),
        ome=bool(ome),
        bigtiff=bool(bigtiff),
        **kwargs,
    )
    try:
        for t, frame in enumerate(frames):
            memory_map[t] = frame
        memory_map.flush()
    finally:
        del memory_map  # Release the mmap handle.


def _to_tiff_layout(
    frames: Iterable[np.ndarray], shape: tuple[int, ...]
) -> tuple[tuple[int, ...], str, Iterable[np.ndarray]]:
    """Convert byotrack ``(T, [Z, ]Y, X, C)`` frames to the TIFF hyperstack layout and its axes.

    The channel is moved before ``Y, X`` (the ImageJ/OME ``TZCYX`` convention); both writing paths
    (ImageJ and OME) drop it when it is a singleton, so grayscale data still lands as a clean
    ``TYX``/``TZYX`` file. Returns the new shape, axes, and a lazy generator of the converted frames.
    """
    if len(shape) not in (4, 5):
        raise ValueError(f"shape must be the byotrack layout (T, [Z, ]Y, X, C) with 4 or 5 axes. Found {shape}.")

    axes = "T" + ("Z" if len(shape) == 5 else "") + "CYX"  # noqa: PLR2004
    out_shape = (*shape[:-3], shape[-1], *shape[-3:-1])  # Move the channel before Y, X -> (T, [Z, ]C, Y, X)
    out_frames = (np.moveaxis(frame, -1, -3) for frame in frames)

    return out_shape, axes, out_frames


def _compressed_planes(frames: Iterable[np.ndarray]) -> Iterable[np.ndarray]:
    """Yield the contiguous 2D ``(Y, X)`` planes of each frame, iterating its leading (Z, C) axes."""
    for frame in frames:
        contiguous = np.ascontiguousarray(frame)
        yield from contiguous.reshape(-1, *contiguous.shape[-2:])


def _write_imagej_compressed(
    frames: Iterable[np.ndarray],
    shape: tuple[int, ...],
    path: str | os.PathLike,
    *,
    axes: str,
    compression: str | int,
    bigtiff: bool = False,
    **kwargs: Any,
) -> None:
    """Stream a *recognized*, compressed ImageJ hyperstack, one 2D plane per page.

    tifffile's native ImageJ writer only accepts contiguous (uncompressed) data for incremental
    writes, so instead we write plain compressed pages and hand-write the ImageJ ImageDescription
    (`tifffile.imagej_description`) on the first page. ImageJ/tifffile then recognize the file as a
    hyperstack -- its reader reads ``images=N`` sequential planes, tolerating compression.

    A classic (``bigtiff=False``) ImageJ file is capped at 4 GB (32-bit offsets); the overflow is
    turned into a clear error asking for ``bigtiff``. ``bigtiff=True`` lifts the cap (a BigTIFF
    ImageJ hyperstack is non-conformant but read by modern ImageJ/Fiji and Bio-Formats).

    ``metadata=None`` is required so tifffile does not stamp its own ``{"shape": ...}`` JSON on each
    page, which would otherwise split the file into single-plane series and defeat ImageJ detection.
    """
    description = tifffile.imagej_description(shape, axes)
    photometric = kwargs.pop("photometric", "minisblack")

    try:
        first = True
        with tifffile.TiffWriter(path, bigtiff=bigtiff) as tif:
            for plane in _compressed_planes(frames):
                tif.write(
                    plane,
                    compression=compression,
                    photometric=photometric,
                    description=description if first else None,
                    metadata=None,
                    **kwargs,
                )
                first = False
    except struct.error as exc:
        # Classic TIFF 32-bit offsets overflowed past 4 GB (compressed size is unknowable upfront).
        pathlib.Path(path).unlink(missing_ok=True)
        if bigtiff:
            raise
        raise ValueError(
            "The compressed ImageJ TIFF exceeded 4 GB (the classic-TIFF offset limit). "
            "Pass bigtiff=True to write a BigTIFF ImageJ hyperstack with no size limit."
        ) from exc
