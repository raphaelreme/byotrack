from __future__ import annotations

import gc

import numpy as np
import pytest

import byotrack
from byotrack.video import Caching, DiskCaching, RAMCaching, VideoPreprocessor


class CountingPreprocessor(VideoPreprocessor):
    """Identity preprocessor that counts how many times each frame id is processed.

    Used to prove that a cache placed after it skips its (and all upstream) computation on a hit.
    """

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[int] = []

    def preprocess_frame(self, frame: np.ndarray, frame_id: int = 0) -> np.ndarray:
        """Record the frame id then return the frame unchanged."""
        self.calls.append(frame_id)
        return frame


def _ram():
    return RAMCaching()


def _ram_zstd():
    return RAMCaching(compress=True)


def _disk():
    return DiskCaching()


def _disk_zstd():
    return DiskCaching(compress=True)


CACHE_FACTORIES = [
    pytest.param(_ram, id="ram"),
    pytest.param(_ram_zstd, id="ram-zstd"),
    pytest.param(_disk, id="disk"),
    pytest.param(_disk_zstd, id="disk-zstd"),
]


## Default behaviors


@pytest.mark.parametrize("make_cache", CACHE_FACTORIES)
def test_cache_fills_frame_by_frame(make_cache, video_2d: np.ndarray):
    cache: Caching = make_cache()
    video = byotrack.Video(video_2d).add_preprocessor(cache)

    assert 0 not in cache
    for i, _ in enumerate(video):
        assert i in cache
        assert i + 1 not in cache


@pytest.mark.parametrize("make_cache", CACHE_FACTORIES)
def test_cache_miss_raises(make_cache, video_2d: np.ndarray):
    cache: Caching = make_cache()

    with pytest.raises(KeyError):
        cache.get(50)

    video = byotrack.Video(video_2d).add_preprocessor(cache)

    for _ in video:
        pass

    cache.get(0)  # No errors => 0 exists in video

    with pytest.raises(KeyError):
        cache.get(20)  # Out of the video bounds


@pytest.mark.parametrize("make_cache", CACHE_FACTORIES)
def test_cache_clears(make_cache, video_2d: np.ndarray):
    cache: Caching = make_cache()
    video = byotrack.Video(video_2d).add_preprocessor(cache)

    assert 0 not in cache
    for i, _ in enumerate(video):
        assert i in cache
        assert i + 1 not in cache

    cache.clear()

    assert 0 not in cache
    assert len(video) - 1 not in cache


@pytest.mark.parametrize("make_cache", CACHE_FACTORIES)
def test_cache_preprocess_uses_cache(make_cache, video_2d: np.ndarray):
    cache: Caching = make_cache()
    cache.initialize(video_2d)

    frame = cache.preprocess_frame(video_2d[3], frame_id=3)
    assert (frame == video_2d[3]).all()
    assert 3 in cache
    assert 0 not in cache

    # If we ask for frame_id 3, frame is ignored, and cached is used
    frame = cache.preprocess_frame(video_2d[0], frame_id=3)
    assert (frame == video_2d[3]).all()
    assert 3 in cache
    assert 0 not in cache


## Round-trip faithfulness: a cache node does not change the frames


@pytest.mark.parametrize("make_cache", CACHE_FACTORIES)
def test_cache_roundtrip_matches_uncached_2d(make_cache, video_2d: np.ndarray):
    reference = byotrack.Video(video_2d)
    cached = byotrack.Video(video_2d).add_preprocessor(make_cache())

    for _pass in range(2):  # First pass fills the cache, second hits it
        for i in range(len(reference)):
            frame = cached[i]
            assert frame.dtype == reference[i].dtype
            assert frame.shape == reference[i].shape
            assert np.array_equal(frame, reference[i])


@pytest.mark.parametrize("make_cache", CACHE_FACTORIES)
def test_cache_roundtrip_matches_uncached_3d(make_cache, video_3d: np.ndarray):
    reference = byotrack.Video(video_3d)
    cached = byotrack.Video(video_3d).add_preprocessor(make_cache())

    for _pass in range(2):
        for i in range(len(reference)):
            assert np.array_equal(cached[i], reference[i])


@pytest.mark.parametrize("make_cache", CACHE_FACTORIES)
def test_cache_roundtrip_normalized_pipeline(make_cache, video_3d: np.ndarray):
    # Normalization is deterministic, so two independent normalized videos match frame by frame.
    reference = byotrack.Video(video_3d).normalize()
    cached = byotrack.Video(video_3d).normalize().add_preprocessor(make_cache())

    assert cached.dtype == np.float32
    for _pass in range(2):
        for i in range(len(reference)):
            frame = cached[i]
            assert frame.dtype == np.float32
            assert np.array_equal(frame, reference[i])


@pytest.mark.parametrize("make_cache", CACHE_FACTORIES)
def test_cache_preserves_trailing_channel_axis(make_cache, video_3d: np.ndarray):
    # Grayscale / single-channel frames keep their trailing channel axis of 1 through the cache.
    video = byotrack.Video(video_3d)[..., :1].add_preprocessor(make_cache())

    frame = video[0]
    assert frame.shape[-1] == 1

    again = video[0]  # cache hit
    assert again.shape == frame.shape
    assert np.array_equal(again, frame)


## A cache hit skips the reader read and every upstream preprocessor


@pytest.mark.parametrize("make_cache", CACHE_FACTORIES)
def test_cache_skips_upstream_on_hit(make_cache, video_2d: np.ndarray, monkeypatch):
    counter = CountingPreprocessor()
    video = byotrack.Video(video_2d).add_preprocessor(counter).add_preprocessor(make_cache())

    reader = video.reader
    retrieved: list[int] = []
    original_retrieve = reader.retrieve

    def counting_retrieve() -> np.ndarray:
        retrieved.append(reader.frame_id)
        return original_retrieve()

    monkeypatch.setattr(reader, "retrieve", counting_retrieve)

    for _ in range(3):
        _ = video[3]

    assert counter.calls == [3]  # Upstream preprocessor ran once
    assert retrieved == [3]  # Reader hit once


## Positioned caching: cache a compact intermediate, transform downstream on read


def test_positioned_caching_between_preprocessors(video_2d: np.ndarray):
    # Cache the (uint16) mean-projected frames, normalize downstream on read. The cached intermediate
    # is fed back into IntensityNormalizer, which mutates in place -> also checks hit-frame safety.
    def build(video):
        return video.add_preprocessor(byotrack.video.ChannelProjection("mean"))

    reference = build(byotrack.Video(video_2d)).add_preprocessor(byotrack.video.IntensityNormalizer(0.0, 1.0))
    cached = (
        build(byotrack.Video(video_2d))
        .add_preprocessor(RAMCaching())
        .add_preprocessor(byotrack.video.IntensityNormalizer(0.0, 1.0))
    )

    assert cached.dtype == np.float32
    for i in range(len(reference)):
        assert np.array_equal(cached[i], reference[i])
        assert np.array_equal(cached[i], reference[i])  # cache hit, downstream normalization re-applied


## Multiple caches: the most-downstream hit wins


def test_multiple_caches_deepest_hit_wins(video_2d: np.ndarray):
    counter = CountingPreprocessor()
    video = (
        byotrack.Video(video_2d)
        .add_preprocessor(RAMCaching())  # shallow cache
        .add_preprocessor(counter)
        .add_preprocessor(RAMCaching())  # deep cache
    )

    _ = video[4]  # warms both caches, counter runs once
    _ = video[4]  # deep cache hit -> counter must NOT run again

    assert counter.calls == [4]


## Appending a preprocessor downstream does not invalidate an existing cache


def test_append_downstream_keeps_cache(video_2d: np.ndarray):
    counter = CountingPreprocessor()
    video = byotrack.Video(video_2d).add_preprocessor(counter).add_preprocessor(RAMCaching())

    first = video[2].copy()
    video.add_preprocessor(byotrack.video.ChannelProjection("mean"))  # appended downstream of the cache

    projected = video[2]
    assert counter.calls == [2]  # upstream not recomputed
    assert np.array_equal(projected, first.mean(axis=-1, keepdims=True).astype(first.dtype))


## Temporal slicing shares the cache node (via _copy sharing preprocessor objects)


def test_temporal_slice_shares_cache(video_2d: np.ndarray):
    counter = CountingPreprocessor()
    video = byotrack.Video(video_2d).add_preprocessor(counter).add_preprocessor(RAMCaching())

    assert np.array_equal(video[5], video_2d[5])  # warms reader id 5, counter runs once
    sliced = video[2:8]
    assert np.array_equal(sliced[3], video_2d[5])  # same reader id -> cache hit

    assert counter.calls == [5]  # no recompute through the slice


def test_temporal_slice_disk_file_reused(video_2d: np.ndarray):
    cache = DiskCaching()
    video = byotrack.Video(video_2d).add_preprocessor(cache)

    _ = video[5]
    mtime = (cache.directory / "5.bin").stat().st_mtime_ns

    _ = video[2:8][3]  # same reader id 5 -> served from disk, not rewritten
    assert (cache.directory / "5.bin").stat().st_mtime_ns == mtime


## Compression


def test_compression_roundtrip_and_shrinks_low_entropy():
    # Frames with large constant regions compress well; check round-trip and that zstd engages.
    data = np.zeros((4, 40, 40, 1), dtype=np.uint8)
    data[:, 10:12, 10:12] = 7  # a few non-zero pixels
    video = byotrack.Video(data).add_preprocessor(RAMCaching(compress=True))

    for i in range(len(data)):
        assert np.array_equal(video[i], data[i])

    stored = video._preprocessors[-1]._data[0]  # type: ignore[attr-defined]
    assert len(stored) < data[0].nbytes  # compressed smaller than the raw frame


## Disk backend specifics


def test_disk_cache_creates_files(video_2d: np.ndarray):
    cache = DiskCaching()
    video = byotrack.Video(video_2d).add_preprocessor(cache)

    assert cache.directory.exists()
    _ = video[0]
    _ = video[3]
    assert (cache.directory / "0.bin").exists()
    assert (cache.directory / "3.bin").exists()


def test_disk_cache_clear_empties_directory(video_2d: np.ndarray):
    cache = DiskCaching()
    video = byotrack.Video(video_2d).add_preprocessor(cache)

    _ = video[0]
    _ = video[1]
    assert list(cache.directory.glob("*.bin"))

    cache.clear()
    assert not list(cache.directory.glob("*.bin"))
    assert np.array_equal(video[0], video_2d[0])  # still usable after clear


def test_disk_cache_directory_removed_on_gc(video_2d: np.ndarray):
    cache = DiskCaching()
    directory = cache.directory
    _ = byotrack.Video(video_2d).add_preprocessor(cache)[0]
    assert directory.exists()

    del cache
    gc.collect()
    assert not directory.exists()  # TemporaryDirectory finalizer cleans up


## Custom backend


def test_custom_caching_backend(video_2d: np.ndarray):
    class ListCaching(Caching):
        def __init__(self) -> None:
            super().__init__()
            self.data: dict[int, bytes] = {}

        def get(self, frame_id: int) -> np.ndarray:
            return self._deserialize(self.data[frame_id])

        def put(self, frame_id: int, frame: np.ndarray) -> None:
            self.data[frame_id] = self._serialize(frame)

        def __contains__(self, frame_id: int) -> bool:
            return frame_id in self.data

        def clear(self) -> None:
            self.data.clear()

    cache = ListCaching()
    video = byotrack.Video(video_2d).add_preprocessor(cache)

    assert np.array_equal(video[4], video_2d[4])
    assert 4 in cache.data
    assert np.array_equal(video[4], video_2d[4])  # cache hit
