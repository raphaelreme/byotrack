from __future__ import annotations

import struct
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import tifffile

import byotrack
from byotrack.video.reader import FrameTiffLoader, TiffVideoReader, memmap_if_contiguous
from byotrack.video.writer import save_frames_to_tiff

if TYPE_CHECKING:
    import pathlib


def _raise_struct_error(*_args: object, **_kwargs: object) -> None:
    raise struct.error("simulated 4 GB offset overflow")


def _raise_value_error(*_args: object, **_kwargs: object) -> None:
    raise ValueError("simulated non-memory-mappable data")


def _roundtrip(path, array: np.ndarray, **kwargs: Any) -> np.ndarray:
    source = byotrack.Video(array)
    source.save(path, **kwargs)
    reloaded = np.asarray(byotrack.Video(path))
    assert reloaded.shape == source.shape
    assert reloaded.dtype == source.dtype
    np.testing.assert_array_equal(reloaded, np.asarray(source))
    return reloaded


def test_save_2d_grayscale_roundtrip(tmp_path: pathlib.Path):
    array = np.random.randint(0, 256, (6, 8, 10, 1), dtype=np.uint8)  # (T, H, W, 1)
    _roundtrip(tmp_path / "v.tiff", array)

    with tifffile.TiffFile(tmp_path / "v.tiff") as tif:
        assert tif.is_ome  # OME-TIFF is the default format
        assert tif.series[0].axes == "TYX"  # Singleton channel squeezed


def test_save_imagej_opt_in(tmp_path: pathlib.Path):
    array = np.random.randint(0, 256, (6, 8, 10, 1), dtype=np.uint8)
    _roundtrip(tmp_path / "v.tiff", array, imagej=True)

    with tifffile.TiffFile(tmp_path / "v.tiff") as tif:
        assert tif.is_imagej


def test_save_3d_grayscale_roundtrip(tmp_path: pathlib.Path):
    array = np.random.randint(0, 256, (4, 5, 8, 10, 1), dtype=np.uint16)  # (T, Z, H, W, 1)
    _roundtrip(tmp_path / "v.tiff", array)

    with tifffile.TiffFile(tmp_path / "v.tiff") as tif:
        assert tif.series[0].axes == "TZYX"


@pytest.mark.parametrize("channels", [2, 3, 5])
def test_save_2d_multichannel_roundtrip(tmp_path: pathlib.Path, channels: int):
    array = np.random.randint(0, 256, (5, 8, 10, channels), dtype=np.uint8)
    _roundtrip(tmp_path / "v.tiff", array)

    with tifffile.TiffFile(tmp_path / "v.tiff") as tif:
        assert tif.series[0].axes == "TCYX"  # Channel moved before Y, X


def test_save_3d_multichannel_roundtrip(tmp_path: pathlib.Path):
    array = np.random.randint(0, 256, (3, 4, 8, 10, 2), dtype=np.uint8)  # (T, Z, H, W, C)
    _roundtrip(tmp_path / "v.tiff", array)


@pytest.mark.parametrize(
    "array",
    [
        np.random.randint(0, 256, (6, 8, 10, 1), dtype=np.uint8),  # 2D
        np.random.randint(0, 256, (4, 5, 8, 10, 1), dtype=np.uint16),  # 3D
    ],
)
def test_save_compressed_roundtrip(tmp_path: pathlib.Path, array: np.ndarray):
    _roundtrip(tmp_path / "v.tiff", array, compression="zlib")

    with tifffile.TiffFile(tmp_path / "v.tiff") as tif:
        assert tif.pages[0].compression != 1  # Actually compressed
        assert tif.is_imagej  # Recognized ImageJ hyperstack (streamed, compressed)


def test_save_compressed_bigtiff(tmp_path: pathlib.Path):
    # bigtiff=True + compression -> BigTIFF ImageJ hyperstack (lifts the 4 GB cap).
    array = np.random.randint(0, 256, (4, 5, 8, 10, 1), dtype=np.uint8)  # 3D
    _roundtrip(tmp_path / "v.tiff", array, compression="zlib", bigtiff=True)

    with tifffile.TiffFile(tmp_path / "v.tiff") as tif:
        assert tif.is_imagej
        assert tif.is_bigtiff
        assert tif.pages[0].compression != 1


def test_save_temporal_and_spatial_slice_roundtrip(tmp_path: pathlib.Path):
    array = np.random.randint(0, 256, (10, 20, 30, 3), dtype=np.uint8)
    sliced = byotrack.Video(array)[2:8:2, 5:15, 10:20]  # Temporal + spatial slicing
    sliced.save(tmp_path / "v.tiff")

    np.testing.assert_array_equal(np.asarray(byotrack.Video(tmp_path / "v.tiff")), np.asarray(sliced))


def test_save_auto_bigtiff_ome(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    # A tiny size limit forces the auto OME-TIFF + BigTIFF switch with small data.
    monkeypatch.setattr("byotrack.video.writer.IMAGEJ_SIZE_LIMIT", 10)
    array = np.random.randint(0, 256, (4, 5, 8, 10, 1), dtype=np.uint8)
    _roundtrip(tmp_path / "big.tiff", array)

    with tifffile.TiffFile(tmp_path / "big.tiff") as tif:
        assert tif.is_bigtiff
        assert tif.is_ome


@pytest.mark.parametrize("compression", [None, False, 0])
def test_save_falsy_compression_is_uncompressed(tmp_path: pathlib.Path, compression):
    # None/False/0 all mean "no compression" -> the (default OME) memory-mapped path, not ImageJ.
    array = np.random.randint(0, 256, (4, 8, 10, 1), dtype=np.uint8)
    _roundtrip(tmp_path / "v.tiff", array, compression=compression)

    with tifffile.TiffFile(tmp_path / "v.tiff") as tif:
        assert tif.is_ome
        assert tif.pages[0].compression == 1  # Uncompressed


def test_save_imagej_and_ome_conflict_raises(tmp_path: pathlib.Path):
    array = np.random.randint(0, 256, (4, 8, 10, 1), dtype=np.uint8)
    with pytest.raises(ValueError, match="mutually exclusive"):
        byotrack.Video(array).save(tmp_path / "v.tiff", imagej=True, ome=True)


def test_save_force_ome(tmp_path: pathlib.Path):
    array = np.random.randint(0, 256, (4, 8, 10, 1), dtype=np.uint8)
    _roundtrip(tmp_path / "v.tiff", array, ome=True)

    with tifffile.TiffFile(tmp_path / "v.tiff") as tif:
        assert tif.is_ome


def test_reader_uses_memmap_for_contiguous(tmp_path: pathlib.Path):
    # Uncompressed stacks are stored contiguously -> reader should memory-map them.
    array = np.random.randint(0, 256, (6, 8, 10, 1), dtype=np.uint8)
    byotrack.Video(array).save(tmp_path / "v.tiff")

    reader = TiffVideoReader(tmp_path / "v.tiff")
    assert reader._memmap is not None
    np.testing.assert_array_equal(reader.retrieve(), array[0])
    reader.seek(3)
    np.testing.assert_array_equal(reader.retrieve(), array[3])
    reader.release()


def test_reader_memmap_ax_slice(tmp_path: pathlib.Path):
    # ax_slice must crop correctly on the memmap (contiguous) path, including a strided slice.
    array = np.random.randint(0, 255, (4, 6, 8, 10), dtype=np.uint16)  # (T, Z, Y, X)
    path = tmp_path / "v.tiff"
    tifffile.imwrite(path, shape=array.shape, dtype=array.dtype, metadata={"axes": "TZYX"}, ome=True)
    memory_map = tifffile.memmap(path)
    memory_map[:] = array
    memory_map.flush()
    del memory_map

    reader = TiffVideoReader(path, ax_slice={"Z": slice(1, 3), "Y": slice(0, 8, 2)})
    assert reader._memmap is not None
    np.testing.assert_array_equal(reader.retrieve()[..., 0], array[0, 1:3, 0:8:2, :])
    reader.seek(3)
    np.testing.assert_array_equal(reader.retrieve()[..., 0], array[3, 1:3, 0:8:2, :])
    reader.release()


def test_reader_no_memmap_for_compressed(tmp_path: pathlib.Path):
    array = np.random.randint(0, 256, (6, 8, 10, 1), dtype=np.uint8)
    byotrack.Video(array).save(tmp_path / "v.tiff", compression="zlib")

    reader = TiffVideoReader(tmp_path / "v.tiff")
    assert reader._memmap is None  # Compressed data is not memory-mappable
    np.testing.assert_array_equal(reader.retrieve(), array[0])
    reader.release()


def test_frame_tiff_loader_memmap_sliced(tmp_path: pathlib.Path):
    # A single contiguous 3D frame file (e.g. an ImageJ stack); the sliced read must memory-map it.
    volume = np.random.randint(0, 256, (6, 8, 10), dtype=np.uint8)  # (Z, Y, X)
    path = tmp_path / "frame3d.tiff"
    tifffile.imwrite(path, shape=volume.shape, dtype=volume.dtype, metadata={"axes": "ZYX"}, imagej=True)
    memory_map = tifffile.memmap(path)
    memory_map[:] = volume
    memory_map.flush()
    del memory_map

    np.testing.assert_array_equal(FrameTiffLoader()(path)[..., 0], volume)

    sliced = FrameTiffLoader(ax_slice={"Z": slice(1, 4), "Y": slice(2, 6)})(path)
    np.testing.assert_array_equal(sliced[..., 0], volume[1:4, 2:6, :])


def test_frame_tiff_loader_ax_slice_compressed(tmp_path: pathlib.Path):
    # Compressed (non-contiguous) frame -> no memmap -> exercises the per-page `_read_slice` path.
    volume = np.random.randint(0, 99, (6, 8, 10), dtype=np.uint16)  # (Z, Y, X)
    path = tmp_path / "frame.tiff"
    tifffile.imwrite(path, volume, metadata={"axes": "ZYX"}, compression="zlib")

    sliced = FrameTiffLoader(ax_slice={"Z": slice(1, 4), "Y": slice(2, 6)})(path)
    np.testing.assert_array_equal(sliced[..., 0], volume[1:4, 2:6, :])


# --- Coverage of the writer's warning / error branches ---


def test_save_compressed_ome_warns(tmp_path: pathlib.Path):
    # Compression always produces an ImageJ hyperstack; ome=True is honored-with-a-warning.
    array = np.random.randint(0, 256, (4, 8, 10, 1), dtype=np.uint8)
    with pytest.warns(UserWarning, match="always written as an ImageJ"):
        byotrack.Video(array).save(tmp_path / "v.tiff", compression="zlib", ome=True)


def test_save_imagej_large_warns(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    # A forced-large ImageJ hyperstack warns about the non-conformant single-IFD TIFF.
    monkeypatch.setattr("byotrack.video.writer.IMAGEJ_SIZE_LIMIT", 10)
    array = np.random.randint(0, 256, (4, 8, 10, 1), dtype=np.uint8)
    with pytest.warns(UserWarning, match="larger than 4 GB"):
        byotrack.Video(array).save(tmp_path / "v.tiff", imagej=True)


def test_save_uncompressed_explicit_bigtiff(tmp_path: pathlib.Path):
    # bigtiff=True on the uncompressed path (explicit, not auto) -> BigTIFF OME-TIFF.
    array = np.random.randint(0, 256, (4, 8, 10, 1), dtype=np.uint8)
    _roundtrip(tmp_path / "v.tiff", array, bigtiff=True)

    with tifffile.TiffFile(tmp_path / "v.tiff") as tif:
        assert tif.is_bigtiff
        assert tif.is_ome


def test_save_frames_to_tiff_bad_shape_raises(tmp_path: pathlib.Path):
    # The byotrack layout requires 4 or 5 axes (the channel axis is always present).
    with pytest.raises(ValueError, match="4 or 5 axes"):
        save_frames_to_tiff(iter([np.zeros((8, 10))]), (3, 8, 10), np.dtype(np.uint8), tmp_path / "v.tiff")


def test_compressed_overflow_without_bigtiff_raises(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    # A 4 GB offset overflow (simulated) becomes a clear error and the partial file is removed.
    monkeypatch.setattr(tifffile.TiffWriter, "write", _raise_struct_error)
    path = tmp_path / "v.tiff"
    array = np.random.randint(0, 256, (3, 8, 10, 1), dtype=np.uint8)
    with pytest.raises(ValueError, match="exceeded 4 GB"):
        byotrack.Video(array).save(path, compression="zlib")
    assert not path.exists()


def test_compressed_overflow_with_bigtiff_reraises(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    # With bigtiff=True the overflow should not happen; a struct error is re-raised as-is.
    monkeypatch.setattr(tifffile.TiffWriter, "write", _raise_struct_error)
    array = np.random.randint(0, 256, (3, 8, 10, 1), dtype=np.uint8)
    with pytest.raises(struct.error):
        byotrack.Video(array).save(tmp_path / "v.tiff", compression="zlib", bigtiff=True)


# --- Coverage of memmap_if_contiguous guards ---


def test_memmap_if_contiguous_reshapes_shaped_singleton(tmp_path: pathlib.Path):
    # A 'shaped' TIFF keeps singleton dims in the memmap but squeezes them in the series -> reshape.
    array = np.arange(5 * 1 * 8 * 10, dtype=np.uint16).reshape(5, 1, 8, 10)
    path = tmp_path / "v.tiff"
    tifffile.imwrite(path, array, metadata={"axes": "TCYX"})  # default (tifffile 'shaped') format

    with tifffile.TiffFile(path) as tif:
        series = tif.series[0].levels[0]
        memory_map = memmap_if_contiguous(path, series)
        assert memory_map is not None
        assert memory_map.shape == series.shape  # reshaped from the (5, 1, 8, 10) memmap


def test_memmap_if_contiguous_handles_memmap_error(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    # A contiguous series whose memmap raises (e.g. non-native byte order) falls back to None.
    path = tmp_path / "v.tiff"
    tifffile.imwrite(path, np.zeros((4, 8, 10), np.uint16), metadata={"axes": "TYX"}, photometric="minisblack")
    monkeypatch.setattr(tifffile, "memmap", _raise_value_error)

    with tifffile.TiffFile(path) as tif:
        series = tif.series[0].levels[0]
        assert series.dataoffset is not None  # contiguous: we do try to memmap
        assert memmap_if_contiguous(path, series) is None
