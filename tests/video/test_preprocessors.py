from __future__ import annotations

import math
import sys

import numpy as np
import pytest
import scipy.ndimage as ndi

import byotrack
from byotrack.video.preprocessor.channel_projection import ChannelProjection
from byotrack.video.preprocessor.dtype import ToDtype, ToFloat32, ToUint8, ToUint16
from byotrack.video.preprocessor.normalizer import IntensityNormalizer, first_frames_sampler, regular_sampler
from byotrack.video.preprocessor.preprocessor import VideoPreprocessor
from byotrack.video.preprocessor.registrator import Registrator
from byotrack.video.preprocessor.slicer import FrameSlicer
from byotrack.video.preprocessor.spatial_projection import SpatialProjection
from byotrack.video.preprocessor.temporal_equalization import TemporalEqualizer
from byotrack.video.preprocessor.temporal_smoothing import TemporalGaussianSmoothing
from byotrack.video.preprocessor.zoom import LocalMeanDownscaler, Zoom

if sys.version_info < (3, 12):
    from typing_extensions import override
else:
    from typing import override


class IdentityPreprocessor(VideoPreprocessor):
    """Minimal concrete VideoPreprocessor for base-class tests."""

    @override
    def preprocess_frame(self, frame: np.ndarray, frame_id: int = 0) -> np.ndarray:
        return frame


## Base class


def test_preprocessor_shape_before_init_raises():
    proc = IdentityPreprocessor()
    with pytest.raises(RuntimeError, match="not initialized"):
        _ = proc.shape


def test_preprocessor_initialize_ndarray_2d(video_2d: np.ndarray):
    proc = IdentityPreprocessor()
    proc.initialize(video_2d)
    assert proc.shape == (20, 30, 3)
    assert proc.dtype == video_2d.dtype


def test_preprocessor_initialize_ndarray_3d(video_3d: np.ndarray):
    proc = IdentityPreprocessor()
    proc.initialize(video_3d)
    assert proc.shape == (5, 20, 30, 2)
    assert proc.dtype == video_3d.dtype


def test_preprocessor_initialize_list_of_frames(video_2d: np.ndarray):
    frames = [video_2d[i] for i in range(len(video_2d))]
    proc = IdentityPreprocessor()
    proc.initialize(frames)
    assert proc.shape == (20, 30, 3)
    assert proc.dtype == video_2d.dtype


def test_preprocessor_initialize_empty_video_raises():
    proc = IdentityPreprocessor()
    with pytest.raises(ValueError, match="empty"):
        proc.initialize([])


def test_preprocessor_initialize_zero_pixel_frame_raises():
    proc = IdentityPreprocessor()
    with pytest.raises(ValueError, match="No pixel"):
        proc.initialize(np.zeros((5, 0, 10, 1), dtype=np.uint8))


def test_preprocessor_preprocess_video_offline_ndarray(video_2d: np.ndarray):
    proc = IdentityPreprocessor()
    result = proc.preprocess_video(video_2d)
    assert isinstance(result, np.ndarray)
    assert result.shape == video_2d.shape
    assert (result == video_2d).all()


def test_preprocessor_preprocess_video_offline_list(video_2d: np.ndarray):
    frames = [video_2d[i] for i in range(len(video_2d))]
    proc = IdentityPreprocessor()
    result = proc.preprocess_video(frames)
    assert isinstance(result, np.ndarray)
    assert result.shape == video_2d.shape
    assert (result == video_2d).all()


## Intensity normalization


def test_normalizer_hard_clip_output_range_2d(video_2d: np.ndarray):
    norm = IntensityNormalizer(q_min=0.0, q_max=1.0)
    norm.initialize(video_2d)
    for i, frame in enumerate(video_2d):
        out = norm.preprocess_frame(frame, i)
        assert out.dtype == np.float32
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    assert norm.mini.shape == (video_2d.shape[-1],)
    assert norm.maxi.shape == (video_2d.shape[-1],)
    assert norm.max.shape == (1,)  # Not set
    assert (norm.max == 1.0).all()


def test_normalizer_hard_clip_output_range_3d(video_3d: np.ndarray):
    norm = IntensityNormalizer(q_min=0.0, q_max=1.0)
    norm.initialize(video_3d)
    for i, frame in enumerate(video_3d):
        out = norm.preprocess_frame(frame.copy(), i)
        assert out.dtype == np.float32
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    assert norm.mini.shape == (video_3d.shape[-1],)
    assert norm.maxi.shape == (video_3d.shape[-1],)
    assert norm.max.shape == (1,)  # Not set
    assert (norm.max == 1.0).all()


def test_normalizer_uniform_channel_no_division_by_zero():
    # All pixels in a channel are identical → mini == maxi
    uniform = np.full((5, 10, 10, 1), 128, dtype=np.uint8)
    norm = IntensityNormalizer(q_min=0.0, q_max=1.0)
    norm.initialize(uniform)
    out = norm.preprocess_frame(uniform[0].copy())
    assert not np.any(np.isnan(out))
    assert not np.any(np.isinf(out))
    # When mini==maxi the result should be 0
    assert (out == 0).all()


def test_normalizer_custom_quantiles():
    video = np.random.randint(50, 200, (5, 10, 10, 1), dtype=np.uint8)
    video[0, 7, 5, 0] = 250
    video[0, 7, 6, 0] = 230
    video[0, 2, 5, 0] = 10
    video[0, 2, 6, 0] = 30

    norm = IntensityNormalizer(q_min=0.1, q_max=0.9)
    norm.initialize(video)
    out = norm.preprocess_frame(video[0])

    assert out.min() >= 0.0
    assert out.max() <= 1.0

    assert out[7, 5, 0] == 1.0  # The max is clipped
    assert out[7, 6, 0] == 1.0  # 2nd max is still clipped
    assert out[2, 5, 0] == 0.0  # The min is clipped
    assert out[2, 6, 0] == 0.0  # 2nd min is still clipped


def test_normalizer_multichannel_independent():
    # Create video where channels have clearly different ranges
    video = np.zeros((5, 10, 10, 2), dtype=np.uint8)
    video[..., 0] = 50  # channel 0: low values
    video[..., 1] = 200  # channel 1: high values
    norm = IntensityNormalizer(q_min=0.0, q_max=1.0)
    norm.initialize(video)
    assert norm.mini.shape == (2,)
    assert norm.maxi.shape == (2,)
    # Both channels should be constant → mini==maxi
    assert norm.mini[0] == norm.maxi[0]
    assert norm.mini[1] == norm.maxi[1]

    out = norm.preprocess_frame(video[0])

    # Both channels should be map to 0
    assert (out == 0).all()


def test_normalizer_smooth_clip_output_range(video_2d: np.ndarray):
    norm = IntensityNormalizer(q_min=0.0, q_max=0.8, smooth_clip=0.5)
    norm.initialize(video_2d)
    for i, frame in enumerate(video_2d):
        out = norm.preprocess_frame(frame.copy(), i)
        assert out.dtype == np.float32
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    assert norm.max.shape == (video_2d.shape[-1],)
    assert (norm.max >= 1.0).all()


def test_normalizer_compute_stats_on_limits_frames():
    # Use only the 2 first frames for stats; the later frames have extreme values
    video = np.zeros((5, 10, 10, 1), dtype=np.uint8)
    video[:2] = 100
    video[:2, 0] = 80
    video[2:] = 255
    norm = IntensityNormalizer(q_min=0.0, q_max=1.0, compute_stats_on=2, frame_sampler=first_frames_sampler)
    norm.initialize(video)

    # mini and maxi should reflect only the 2 first frames
    assert norm.mini[0] == 80
    assert norm.maxi[0] == 100

    out = norm.preprocess_frame(video[-1])

    assert (out == 1).all()  # Clipped


def test_normalizer_preprocess_video_ndarray_vs_list(video_2d: np.ndarray):
    norm = IntensityNormalizer(q_min=0.0, q_max=1.0)
    result = norm.preprocess_video(video_2d)
    assert result.shape == video_2d.shape
    assert result.dtype == np.float32
    assert result.min() >= 0.0
    assert result.max() <= 1.0

    result_list = norm.preprocess_video(list(video_2d))

    assert np.allclose(result, result_list)


def test_normalizer_gamma_hard_clip_matches_formula():
    video = np.array([[[[0], [64], [128], [255]]]], dtype=np.uint8)
    norm = IntensityNormalizer(q_min=0.0, q_max=1.0, gamma=2.0)
    norm.initialize(video)
    out = norm.preprocess_frame(video[0].copy())

    expected = (video[0].astype(np.float32) / 255.0) ** 2.0
    assert np.allclose(out, expected)


def test_normalizer_gamma_hard_clip_applied_after_clipping(video_2d: np.ndarray):
    norm_no_gamma = IntensityNormalizer(q_min=0.1, q_max=0.9)
    out_no_gamma = norm_no_gamma.preprocess_video(video_2d.copy())

    norm_gamma = IntensityNormalizer(q_min=0.1, q_max=0.9, gamma=0.5)
    out_gamma = norm_gamma.preprocess_video(video_2d.copy())

    assert np.allclose(out_gamma, out_no_gamma**0.5)


def test_normalizer_gamma_smooth_clip_applied_after_clipping(video_2d: np.ndarray):
    norm_no_gamma = IntensityNormalizer(q_min=0.0, q_max=0.8, smooth_clip=0.5)
    out_no_gamma = norm_no_gamma.preprocess_video(video_2d.copy())

    norm_gamma = IntensityNormalizer(q_min=0.0, q_max=0.8, smooth_clip=0.5, gamma=2.0)
    out_gamma = norm_gamma.preprocess_video(video_2d.copy())

    assert np.allclose(out_gamma, out_no_gamma**2.0)


def test_normalizer_gamma_output_range_bounded(video_2d: np.ndarray):
    for gamma in (0.3, 1.0, 3.0):
        norm = IntensityNormalizer(q_min=0.0, q_max=1.0, gamma=gamma)
        out = norm.preprocess_video(video_2d.copy())
        assert out.min() >= 0.0
        assert out.max() <= 1.0


def test_normalizer_dtype_and_shape_attributes(video_2d: np.ndarray, video_3d: np.ndarray):
    for video in [video_2d, video_3d, video_2d.astype(np.float32), video_3d.astype(np.float64)]:
        norm = IntensityNormalizer(q_min=0.0, q_max=1.0)
        norm.initialize(video)
        out_frame = norm.preprocess_frame(video[0])
        out_video = norm.preprocess_video(video)

        assert out_frame.dtype == out_video.dtype == norm.dtype == np.float32
        assert out_frame.shape == norm.shape == video.shape[1:]
        assert out_video.shape == video.shape

        assert out_video.min() >= 0.0
        assert out_video.max() <= 1.0


def test_normalizer_first_frames_sampler_ignores_later_frames():
    # First frames span 50..100, later frames are much brighter (200)
    video = np.full((10, 10, 10, 1), 100, dtype=np.uint8)
    video[:5, 0] = 50
    video[5:] = 200

    norm = IntensityNormalizer(q_min=0.0, q_max=1.0, compute_stats_on=5, frame_sampler=first_frames_sampler)
    norm.initialize(video)

    # Only the 5 first frames feed the stats -> the brighter later frames are ignored
    assert norm.mini[0] == 50
    assert norm.maxi[0] == 100

    # A brighter later frame is therefore clipped to 1
    assert (norm.preprocess_frame(video[-1].copy()) == 1).all()


def test_normalizer_default_regular_sampler_samples_across_time():
    video = np.full((10, 10, 10, 1), 100, dtype=np.uint8)
    video[:5, 0] = 50
    video[5:] = 200

    # By default, the normalizer samples regularly over the whole time interval
    norm = IntensityNormalizer(q_min=0.0, q_max=1.0, compute_stats_on=5)
    norm.initialize(video)

    assert norm.frame_sampler is regular_sampler
    assert norm.mini[0] == 50
    # The default sampler reaches the bright second half (unlike first_frames_sampler)
    assert norm.maxi[0] == 200


def test_normalizer_custom_frame_sampler():
    video = np.full((10, 10, 10, 1), 100, dtype=np.uint8)
    video[7] = 10  # a single dark frame in the second half
    video[7, 0] = 0

    received = {}

    def last_frames_sampler(v, n):
        # Custom sampler: keep the n last frames
        received["n"] = n
        return np.asarray(v[-n:])

    norm = IntensityNormalizer(q_min=0.0, q_max=1.0, compute_stats_on=4, frame_sampler=last_frames_sampler)
    norm.initialize(video)

    # The sampler is called with `compute_stats_on` as its frame budget
    assert received["n"] == 4
    # The 4 last frames (6, 7, 8, 9) include the dark frame -> stats reflect it
    assert norm.mini[0] == 0
    assert norm.maxi[0] == 100


## Intensity temporal equalization


def _linear_drift_video(num_frames: int, frame_ids: list[int] | None = None) -> np.ndarray:
    """Build a video where a fixed base pattern is scaled by a factor linear in `frame_id`."""
    frame_ids = frame_ids if frame_ids is not None else list(range(num_frames))
    mean = 50.0 + 5 * np.array(frame_ids, dtype=np.float32)
    return mean[:, None, None, None] + np.random.randn(num_frames, 10, 10, 1)


def test_temporal_equalization_corrects_known_linear_drift():
    video = _linear_drift_video(10)

    proc = TemporalEqualizer(quantile=0.5, frame_step=1, alpha=0.0)
    proc.initialize(video)

    for i, frame in enumerate(video):
        out = proc.preprocess_frame(frame.copy(), i)
        assert np.isclose(np.quantile(out, 0.5), 1.0, atol=1e-5)


def test_temporal_equalization_frame_step_subsamples():
    video = _linear_drift_video(10)

    proc = TemporalEqualizer(quantile=0.5, frame_step=2, alpha=0.0)
    proc.initialize(video)

    assert proc._quantiles.shape[0] == len(video) // 2
    assert proc._ratios.shape[0] == len(video)


def test_temporal_equalization_custom_frame_ids():
    frame_ids = list(range(10, 30, 2))
    video = _linear_drift_video(10, frame_ids)

    proc = TemporalEqualizer(quantile=0.5, frame_step=1, alpha=0.0)
    proc.initialize(video, frame_ids)

    for i, frame in enumerate(video):
        out = proc.preprocess_frame(frame.copy(), frame_ids[i])
        assert np.isclose(np.quantile(out, 0.5), 1.0, atol=1e-3)


def test_temporal_equalization_preprocess_video_ndarray_vs_list(video_2d: np.ndarray):
    proc = TemporalEqualizer(quantile=0.5, frame_step=1)
    out_array = proc.preprocess_video(video_2d)

    frames = [video_2d[i] for i in range(len(video_2d))]
    out_list = proc.preprocess_video(frames)

    assert out_array.shape == out_list.shape
    assert np.allclose(out_array, out_list)


def test_temporal_equalization_dtype_and_shape_attributes(video_2d: np.ndarray, video_3d: np.ndarray):
    for video in [video_2d, video_3d, video_2d.astype(np.float32), video_3d.astype(np.float64)]:
        proc = TemporalEqualizer(quantile=0.5, frame_step=2)
        proc.initialize(video)
        out_frame = proc.preprocess_frame(video[0])
        out_video = proc.preprocess_video(video)

        assert out_frame.dtype == out_video.dtype == proc.dtype == np.float32
        assert out_frame.shape == proc.shape == video.shape[1:]
        assert out_video.shape == video.shape

        assert out_video.min() >= 0.0
        assert out_video.max() >= 1.0  # quantile 0.5 is around 1.0 -> many values should be above

        assert proc._ratios.shape == (video.shape[0], video.shape[-1])  # T, C
        assert proc._quantiles.shape == (video.shape[0] // 2, video.shape[-1])  # T / 2, C


## ChannelProjection


def test_channel_projection_mean(video_2d: np.ndarray):
    proj = ChannelProjection("mean")
    proj.initialize(video_2d)
    out = proj.preprocess_frame(video_2d[0])

    assert out.shape == proj.shape == (20, 30, 1)
    assert out.dtype == proj.dtype == video_2d.dtype  # Mean preserve dtype
    assert (out == video_2d[0].mean(-1, keepdims=True, dtype=video_2d.dtype)).all()


def test_channel_projection_min(video_2d: np.ndarray):
    proj = ChannelProjection("min")
    proj.initialize(video_2d)
    out = proj.preprocess_frame(video_2d[0])

    assert out.shape == proj.shape == (20, 30, 1)
    assert out.dtype == proj.dtype == video_2d.dtype
    assert (out == video_2d[0].min(-1, keepdims=True)).all()


def test_channel_projection_max(video_2d: np.ndarray):
    proj = ChannelProjection("max")
    proj.initialize(video_2d)
    out = proj.preprocess_frame(video_2d[0])

    assert out.shape == proj.shape == (20, 30, 1)
    assert out.dtype == proj.dtype == video_2d.dtype
    assert (out == video_2d[0].max(-1, keepdims=True)).all()


def test_channel_projection_select(video_2d: np.ndarray):
    proj = ChannelProjection("select", selected=1)
    proj.initialize(video_2d)
    out = proj.preprocess_frame(video_2d[0])

    assert out.shape == proj.shape == (20, 30, 1)
    assert out.dtype == proj.dtype == video_2d.dtype
    assert (out == video_2d[0, ..., 1:2]).all()


def test_channel_projection_select_out_of_bounds_raises(video_2d: np.ndarray):
    proj = ChannelProjection("select", selected=10)
    with pytest.raises(IndexError, match="out of bounds"):
        proj.initialize(video_2d)


def test_channel_projection_3d_video(video_3d: np.ndarray):
    proj = ChannelProjection("max")
    proj.initialize(video_3d)
    out = proj.preprocess_frame(video_3d[0])

    assert out.shape == proj.shape == (5, 20, 30, 1)
    assert out.dtype == proj.dtype == video_3d.dtype
    assert (out == video_3d[0].max(-1, keepdims=True)).all()


@pytest.mark.parametrize("method", ["mean", "min", "max", "select"])
def test_channel_projection_preprocess_video_ndarray_vs_seq(method, video_2d: np.ndarray):
    proj = ChannelProjection(method)
    out_array = proj.preprocess_video(video_2d)

    # Compare against frame-by-frame
    frames = [video_2d[i] for i in range(len(video_2d))]
    out_list = proj.preprocess_video(frames)

    assert out_array.shape == (10, 20, 30, 1)
    assert (out_array == out_list).all()


def test_channel_projection_do_no_overflow():
    video = np.full((3, 5, 7, 4), 200, dtype=np.uint8)
    proj = ChannelProjection(method="mean")
    proj.initialize(video)
    out = proj.preprocess_frame(video[0])

    assert (out == 200).all()


def test_channel_projection_dtype_and_shape_attributes(video_2d: np.ndarray, video_3d: np.ndarray):
    for video in [video_2d, video_3d, video_2d.astype(np.float32), video_3d.astype(np.float64)]:
        proc = ChannelProjection(method="mean")
        proc.initialize(video)
        out_frame = proc.preprocess_frame(video[0])
        out_video = proc.preprocess_video(video)

        assert out_frame.dtype == out_video.dtype == proc.dtype == video.dtype
        assert out_frame.shape == proc.shape == (*video.shape[1:-1], 1)
        assert out_video.shape == (*video.shape[:-1], 1)


## FrameSlicer


def test_frame_slicer_crop_2d(video_2d: np.ndarray):
    slicer = FrameSlicer((slice(5, 15), slice(10, 20)))
    slicer.initialize(video_2d)
    out = slicer.preprocess_frame(video_2d[0])

    assert out.shape == slicer.shape == (10, 10, 3)
    assert out.dtype == slicer.dtype == video_2d.dtype
    assert (out == video_2d[0, 5:15, 10:20]).all()


def test_frame_slicer_crop_3d(video_3d: np.ndarray):
    slicer = FrameSlicer((slice(None), slice(10, 20), slice(None), slice(None, None, -1)))
    slicer.initialize(video_3d)
    out = slicer.preprocess_frame(video_3d[0])

    assert out.shape == slicer.shape == (5, 10, 30, 2)
    assert out.dtype == slicer.dtype == video_3d.dtype
    assert (out == video_3d[0, :, 10:20, :, ::-1]).all()


def test_frame_slicer_too_many_slices_raises(video_2d: np.ndarray):
    slicer = FrameSlicer((slice(0, 5),) * 10)
    with pytest.raises(IndexError, match="Too many indices"):
        slicer.initialize(video_2d)


def test_frame_slicer_empty_slice_raises(video_2d: np.ndarray):
    slicer = FrameSlicer((slice(5, 5),))  # empty slice => length 0
    with pytest.raises(ValueError, match="empty"):
        slicer.initialize(video_2d)


def test_frame_slicer_preprocess_video_ndarray_vs_list(video_2d: np.ndarray):
    slicer = FrameSlicer((slice(5, 15), slice(10, 20)))
    out_array = slicer.preprocess_video(video_2d)

    # Compare against frame-by-frame
    frames = [video_2d[i] for i in range(len(video_2d))]
    out_list = slicer.preprocess_video(frames)

    assert out_array.shape == (10, 10, 10, 3)
    assert (out_array == out_list).all()


def test_frame_slicer_dtype_and_shape_attributes(video_2d: np.ndarray, video_3d: np.ndarray):
    slices = (slice(1, 2), slice(5, 15))
    for video in [video_2d, video_3d, video_2d.astype(np.float32), video_3d.astype(np.float64)]:
        proc = FrameSlicer(slices)
        proc.initialize(video)
        out_frame = proc.preprocess_frame(video[0])
        out_video = proc.preprocess_video(video)

        assert out_frame.dtype == out_video.dtype == proc.dtype == video.dtype
        assert out_frame.shape == proc.shape == video[0][slices].shape
        assert out_video.shape == video[(slice(None), *slices)].shape


## SpatialProjection


def test_spatial_projection_axis_0_equivalent_to_z_and_d():
    proj_z = SpatialProjection("Z")
    proj_d = SpatialProjection("D")
    proj_int = SpatialProjection(0)
    assert proj_z.axis == proj_d.axis == proj_int.axis == 0


def test_spatial_projection_axis_1_equivalent_to_y_and_h():
    proj_z = SpatialProjection("Y")
    proj_d = SpatialProjection("H")
    proj_int = SpatialProjection(1)
    assert proj_z.axis == proj_d.axis == proj_int.axis == 1


def test_spatial_projection_axis_2_equivalent_to_x_and_w():
    proj_z = SpatialProjection("W")
    proj_d = SpatialProjection("W")
    proj_int = SpatialProjection(2)
    assert proj_z.axis == proj_d.axis == proj_int.axis == 2


def test_spatial_projection_d_max_equivalent_to_z():
    proj_z = SpatialProjection("Z")
    proj_d = SpatialProjection("D")
    assert proj_z.axis == proj_d.axis == 0


def test_spatial_projection_negative_axis_is_converted():
    proj = SpatialProjection(-2)
    assert proj.axis == 1


def test_spatial_projection_out_of_bounds_axis_raises():
    with pytest.raises(ValueError, match="in \\(0, 1, 2\\)"):
        SpatialProjection(3)

    with pytest.raises(ValueError, match="in \\(0, 1, 2\\)"):
        SpatialProjection("Q")


def test_spatial_projection_on_2d_video_raises(video_2d: np.ndarray):
    proj = SpatialProjection()
    with pytest.raises(ValueError, match="3D"):
        proj.initialize(video_2d)


def test_spatial_projection_on_z_mean(video_3d: np.ndarray):
    proj = SpatialProjection("Z", "mean")
    proj.initialize(video_3d)
    out = proj.preprocess_frame(video_3d[0])

    assert out.shape == proj.shape == video_3d.shape[2:]
    assert out.dtype == proj.dtype == video_3d.dtype  # Mean preserve dtype
    assert (out == video_3d[0].mean(0).astype(video_3d.dtype)).all()


def test_spatial_projection_on_z_min(video_3d: np.ndarray):
    proj = SpatialProjection("Z", "min")
    proj.initialize(video_3d)
    out = proj.preprocess_frame(video_3d[0])

    assert out.shape == proj.shape == video_3d.shape[2:]
    assert out.dtype == proj.dtype == video_3d.dtype
    assert (out == video_3d[0].min(0)).all()


def test_spatial_projection_on_z_max(video_3d: np.ndarray):
    proj = SpatialProjection("Z", "max")
    proj.initialize(video_3d)
    out = proj.preprocess_frame(video_3d[0])

    assert out.shape == proj.shape == video_3d.shape[2:]
    assert out.dtype == proj.dtype == video_3d.dtype
    assert (out == video_3d[0].max(0)).all()


def test_spatial_projection_on_z_select(video_3d: np.ndarray):
    proj = SpatialProjection("Z", "select", selected=3)
    proj.initialize(video_3d)
    out = proj.preprocess_frame(video_3d[0])

    assert out.shape == proj.shape == video_3d.shape[2:]
    assert out.dtype == proj.dtype == video_3d.dtype
    assert (out == video_3d[0, 3]).all()


def test_spatial_projection_select_out_of_bounds_raises(video_3d: np.ndarray):
    proj = SpatialProjection("Z", "select", selected=100)
    with pytest.raises(IndexError, match="out of bounds"):
        proj.initialize(video_3d)


def test_spatial_projection_on_y_max(video_3d: np.ndarray):
    proj = SpatialProjection("Y", "max")
    proj.initialize(video_3d)
    out = proj.preprocess_frame(video_3d[0])

    expected_shape = video_3d.shape[1:]
    expected_shape = (expected_shape[0], expected_shape[2], expected_shape[3])

    assert out.shape == proj.shape == expected_shape
    assert out.dtype == proj.dtype == video_3d.dtype
    assert (out == video_3d[0].max(1)).all()


def test_spatial_projection_on_x_max(video_3d: np.ndarray):
    proj = SpatialProjection("X", "max")
    proj.initialize(video_3d)
    out = proj.preprocess_frame(video_3d[0])

    expected_shape = video_3d.shape[1:]
    expected_shape = (expected_shape[0], expected_shape[1], expected_shape[3])

    assert out.shape == proj.shape == expected_shape
    assert out.dtype == proj.dtype == video_3d.dtype
    assert (out == video_3d[0].max(2)).all()


@pytest.mark.parametrize(("method", "axis"), [("mean", 0), ("min", 1), ("max", 2), ("select", 0)])
def test_spatial_projection_preprocess_video_ndarray_vs_seq(method, axis: int, video_3d: np.ndarray):
    proj = SpatialProjection(axis, method)
    out_array = proj.preprocess_video(video_3d)

    # Compare against frame-by-frame
    frames = [video_3d[i] for i in range(len(video_3d))]
    out_list = proj.preprocess_video(frames)

    assert out_array.shape == (len(video_3d), *proj.shape)
    assert (out_array == out_list).all()


def test_spatial_projection_do_no_overflow():
    video = np.full((3, 5, 5, 7, 2), 200, dtype=np.uint8)
    proj = SpatialProjection("X", method="mean")
    proj.initialize(video)
    out = proj.preprocess_frame(video[0])

    assert (out == 200).all()


def test_spatial_projection_dtype_and_shape_attributes(video_3d: np.ndarray):
    for video in [video_3d, video_3d.astype(np.float64)]:
        proc = SpatialProjection("Z", method="mean")
        proc.initialize(video)
        out_frame = proc.preprocess_frame(video[0])
        out_video = proc.preprocess_video(video)

        assert out_frame.dtype == out_video.dtype == proc.dtype == video.dtype
        assert out_frame.shape == proc.shape == video[0, 0].shape
        assert out_video.shape == video[:, 0].shape


## Registrator


def test_registrator_default_reference_frame_is_first_frame(video_2d: np.ndarray):
    reg = Registrator()
    reg.initialize(video_2d)

    assert (reg.reference_frame == video_2d[0]).all()
    assert reg.shape == video_2d.shape[1:]
    assert reg.dtype == video_2d.dtype


def test_registrator_explicit_reference_frame_is_kept(video_2d: np.ndarray):
    reference = video_2d[1].copy()
    reg = Registrator(reference_frame=reference)
    reg.initialize(video_2d)

    assert reg.reference_frame is reference


def test_registrator_invalid_reference_channel_raises(video_2d: np.ndarray):
    reg = Registrator(reference_channel=10)
    with pytest.raises(IndexError, match="out of bounds"):
        reg.initialize(video_2d)


def test_registrator_preprocess_before_init_raises(video_2d: np.ndarray):
    reg = Registrator()
    with pytest.raises(RuntimeError, match="not initialized"):
        reg.preprocess_frame(video_2d[0])


def test_registrator_recovers_known_integer_shift():
    # Build a small blurred target, and a second frame shifted by a known translation
    target = np.zeros((40, 45), dtype=np.float32)
    target[15:25, 18:30] = 1.0
    target = ndi.gaussian_filter(target, 1.5)

    shifted = ndi.shift(target, (3, -5), order=1, mode="nearest")
    video = np.stack([target, shifted], axis=0)[..., None]  # (T, H, W, C=1)

    reg = Registrator(interpolation_order=0, upsample_factor=1)
    reg.initialize(video)
    out = reg.preprocess_frame(video[1].copy(), 1)

    # Nearest interpolation (order=0) recovers the reference exactly here
    assert np.array_equal(out, video[0])


def test_registrator_applies_same_shift_to_all_channels():
    target = np.zeros((30, 30), dtype=np.float32)
    target[10:15, 12:20] = 1.0
    target = ndi.gaussian_filter(target, 1.0)

    shifted = ndi.shift(target, (2, -3), order=1, mode="nearest")

    reference_frame = np.stack([target, target * 2], axis=-1)
    moving_frame = np.stack([shifted, shifted * 2], axis=-1)
    video = np.stack([reference_frame, moving_frame], axis=0)

    reg = Registrator(reference_channel=0)
    reg.initialize(video)
    out = reg.preprocess_frame(moving_frame.copy(), 1)

    assert np.allclose(out[..., 0], reference_frame[..., 0])
    assert np.allclose(out[..., 1], reference_frame[..., 1])


def test_registrator_dtype_and_shape_attributes(video_2d: np.ndarray, video_3d: np.ndarray):
    for video in [video_2d, video_3d, video_2d.astype(np.float32), video_3d.astype(np.float64)]:
        proc = Registrator()
        proc.initialize(video)
        out_frame = proc.preprocess_frame(video[5])
        out_video = proc.preprocess_video(video)

        assert out_frame.dtype == out_video.dtype == proc.dtype == video.dtype
        assert out_frame.shape == proc.shape == video[0].shape
        assert out_video.shape == video.shape


## Zoom


def test_zoom_2d(video_2d: np.ndarray):
    zoom = Zoom((2.0, 0.5))
    zoom.initialize(video_2d)

    assert zoom.shape == (40, 15, 3)

    out = zoom.preprocess_frame(video_2d[0])

    assert out.shape == (40, 15, 3)


def test_zoom__3d(video_3d: np.ndarray):
    zoom = Zoom((2.0, 1.0, 0.5))
    zoom.initialize(video_3d)

    assert zoom.shape == (10, 20, 15, 2)

    out = zoom.preprocess_frame(video_3d[0])

    assert out.shape == (10, 20, 15, 2)


def test_zoom_mismatched_length_raises(video_2d: np.ndarray):
    zoom = Zoom((2.0,))
    with pytest.raises(ValueError, match="one zoom factor per spatial axis"):
        zoom.initialize(video_2d)


def test_zoom_order_0_integer_upscale_matches_repeat():
    pattern = np.arange(16).reshape(1, 4, 4, 1).astype(np.float32)

    zoom = Zoom((2.0, 2.0), order=0)
    zoom.initialize(pattern)
    out = zoom.preprocess_frame(pattern[0].copy())

    expected = np.repeat(np.repeat(pattern[0], 2, axis=0), 2, axis=1)
    assert np.array_equal(out, expected)


def test_zoom_no_anti_aliasing_does_not_mutate_input_frame(video_2d: np.ndarray):
    zoom = Zoom((0.5, 0.5), anti_aliasing=False)
    zoom.initialize(video_2d)

    frame = video_2d[0].copy()
    original = frame.copy()
    zoom.preprocess_frame(frame)

    assert np.array_equal(frame, original)


def test_zoom_anti_aliasing_mutates_input_frame(video_2d: np.ndarray):
    # Intentional: filtering in place avoids a second large allocation (see Zoom's docstring).
    zoom = Zoom((0.5, 0.5), anti_aliasing=True)
    zoom.initialize(video_2d)

    frame = video_2d[0].astype(np.float32)
    original = frame.copy()
    zoom.preprocess_frame(frame)

    assert not np.array_equal(frame, original)


def test_zoom_dtype_and_shape_attributes(video_2d: np.ndarray, video_3d: np.ndarray):
    for video in [video_2d, video_3d, video_2d.astype(np.float32), video_3d.astype(np.float64)]:
        zoom = Zoom((2,) * (video.ndim - 2))
        zoom.initialize(video)
        out_frame = zoom.preprocess_frame(video[0])
        out_video = zoom.preprocess_video(video)

        assert out_frame.dtype == out_video.dtype == zoom.dtype == video.dtype
        assert out_frame.shape[:-1] == zoom.shape[:-1] == tuple(shape * 2 for shape in video[0].shape[:-1])
        assert out_frame.shape[-1] == zoom.shape[-1] == video.shape[-1]
        assert out_video.shape[1:-1] == tuple(shape * 2 for shape in video.shape[1:-1])
        assert out_video.shape[0] == video.shape[0]
        assert out_video.shape[-1] == video.shape[-1]


## LocalMeanDownscaler


def test_local_mean_downscaler_2d(video_2d: np.ndarray):
    down = LocalMeanDownscaler((3, 4))
    down.initialize(video_2d)

    assert down.shape == (7, 8, 3)  # ceil(20 / 3), ceil(30 / 4)

    out = down.preprocess_frame(video_2d[0])

    assert out.shape == (7, 8, 3)


def test_local_mean_downscaler_shape_3d(video_3d: np.ndarray):
    down = LocalMeanDownscaler((2, 3, 4))
    down.initialize(video_3d)

    assert down.shape == (3, 7, 8, 2)  # ceil(5 / 2), ceil(20 / 3), ceil(30 / 4)

    out = down.preprocess_frame(video_3d[0])

    assert out.shape == (3, 7, 8, 2)


def test_local_mean_downscaler_mismatched_length_raises(video_2d: np.ndarray):
    down = LocalMeanDownscaler((2,))
    with pytest.raises(ValueError, match="one downscale factor per spatial axis"):
        down.initialize(video_2d)


def test_local_mean_downscaler_matches_manual_block_mean():
    frame = np.arange(24).reshape(1, 4, 6, 1).astype(np.uint8)

    down = LocalMeanDownscaler((2, 2))
    down.initialize(frame)
    out = down.preprocess_frame(frame[0].copy())

    expected = frame[0].reshape(2, 2, 3, 2, 1).astype(np.float32).mean(axis=(1, 3))
    assert out.shape == (2, 3, 1)
    assert np.allclose(out, expected)


def test_local_mean_dtype_and_shape_attributes(video_2d: np.ndarray, video_3d: np.ndarray):
    for video in [video_2d, video_3d, video_2d.astype(np.float32), video_3d.astype(np.float64)]:
        zoom = LocalMeanDownscaler((2,) * (video.ndim - 2))
        zoom.initialize(video)
        out_frame = zoom.preprocess_frame(video[0])
        out_video = zoom.preprocess_video(video)

        assert out_frame.dtype == out_video.dtype == zoom.dtype == np.float32
        assert out_frame.shape[:-1] == zoom.shape[:-1] == tuple(math.ceil(shape / 2) for shape in video[0].shape[:-1])
        assert out_frame.shape[-1] == zoom.shape[-1] == video.shape[-1]
        assert out_video.shape[1:-1] == tuple(math.ceil(shape / 2) for shape in video.shape[1:-1])
        assert out_video.shape[0] == video.shape[0]
        assert out_video.shape[-1] == video.shape[-1]


## Temporal gaussian smoothing


def _gaussian_smooth_reference(video: np.ndarray, sigma: float, truncate: float = 2.0) -> np.ndarray:
    """Brute-force reference: truncated+renormalized Gaussian average along the temporal axis."""
    length = video.shape[0]
    half_size = round(truncate * sigma)
    if half_size < 1:
        return video.copy()

    out = np.empty_like(video)
    for center in range(length):
        indices = list(range(max(0, center - half_size), min(length, center + half_size + 1)))
        weights = np.exp(-0.5 * ((center - np.array(indices)) / sigma) ** 2)
        weights /= weights.sum()
        window = video[indices].astype(np.float64)
        acc = (weights[(slice(None), *(None,) * (video.ndim - 1))] * window).sum(axis=0)
        out[center] = acc.astype(video.dtype)

    return out


def test_temporal_smoothing_matches_reference_ndarray():
    rng = np.random.default_rng(0)
    video = (rng.random((12, 6, 8, 2)) * 100).astype(np.float32)

    proc = TemporalGaussianSmoothing(sigma=1.5)
    out = proc.preprocess_video(video.copy())

    assert out.shape == video.shape
    assert np.allclose(out, _gaussian_smooth_reference(video, sigma=1.5), atol=1e-3)


def test_temporal_smoothing_includes_last_frame():
    # Regression for the off-by-one: the last frame (and its own value) must be part of its window.
    video = np.zeros((8, 4, 5, 1), dtype=np.float32)
    video[-1] = 100.0

    proc = TemporalGaussianSmoothing(sigma=1.0)
    out = proc.preprocess_video(video.copy())

    assert out[-1].max() > 0  # Old code dropped the last frame -> 0 everywhere
    assert np.allclose(out, _gaussian_smooth_reference(video, sigma=1.0), atol=1e-3)


@pytest.mark.parametrize("sigma", [0.1, 0.0, -1.0])
def test_temporal_smoothing_small_sigma_is_noop(sigma, video_2d: np.ndarray):
    # round(3 * sigma) < 1 -> no smoothing (also covers non-positive sigma as a harmless no-op)
    proc = TemporalGaussianSmoothing(sigma=sigma)
    out = proc.preprocess_video(video_2d.copy())

    assert np.array_equal(out, video_2d)


def test_temporal_smoothing_dtype_and_shape_attributes(video_2d: np.ndarray, video_3d: np.ndarray):
    for video in [video_2d, video_3d, video_2d.astype(np.float32), video_3d.astype(np.float64)]:
        proc = TemporalGaussianSmoothing(sigma=1.0)
        proc.initialize(video)
        out_frame = proc.preprocess_frame(video[0].copy(), 0)
        out_video = proc.preprocess_video(video.copy())

        assert out_frame.dtype == out_video.dtype == proc.dtype == video.dtype  # Preserves dtype
        assert out_frame.shape == proc.shape == video.shape[1:]  # Preserves shape
        assert out_video.shape == video.shape


def test_temporal_smoothing_raises_if_not_initialized(video_2d: np.ndarray):
    proc = TemporalGaussianSmoothing(sigma=1.0)

    with pytest.raises(RuntimeError, match="not initialized"):
        _ = proc.preprocess_frame(video_2d[0])


def test_temporal_smoothing_on_reader_ignores_slicing():
    # Frame t is the constant image `t`, so smoothed values are easy to reason about.
    arr = np.arange(40, dtype=np.float32)[:, None, None, None] * np.ones((40, 4, 5, 1), np.float32)
    step = 2

    sub = byotrack.Video(arr)[::step].add_preprocessor(TemporalGaussianSmoothing(sigma=1.5, on_reader=True))

    # Reader mode: neighbors are adjacent reader frames, centered on reader coord k * step.
    full_ref = _gaussian_smooth_reference(arr, sigma=1.5)
    for k in range(len(sub)):
        assert np.allclose(sub[k], full_ref[k * step], atol=1e-3)


def test_temporal_smoothing_sliced_mode_uses_sampled_frames():
    arr = np.arange(40, dtype=np.float32)[:, None, None, None] * np.ones((40, 4, 5, 1), np.float32)
    step = 2

    sub = byotrack.Video(arr)[::step].add_preprocessor(TemporalGaussianSmoothing(sigma=1.5, on_reader=False))

    # Sliced mode: neighbors are the sampled frames (arr[::step]), centered on output position k.
    sliced_ref = _gaussian_smooth_reference(arr[::step], sigma=1.5)
    for k in range(len(sub)):
        assert np.allclose(sub[k], sliced_ref[k], atol=1e-3)


def test_temporal_smoothing_does_not_mutate_original_video():
    arr = np.arange(20, dtype=np.float32)[:, None, None, None] * np.ones((20, 3, 3, 1), np.float32)
    sub = byotrack.Video(arr)[::2]

    sub.add_preprocessor(TemporalGaussianSmoothing(sigma=1.0, on_reader=True))

    # The preprocessor clears the temporal slice on its own copy, not on the user's video.
    assert len(sub) == 10


## Dtype conversion (ToDtype / ToUint8 / ToUint16 / ToFloat32)


def test_todtype_float_unit_to_uint8_scales_and_rounds():
    frame = np.array([0.0, 0.25, 0.5, 1.0], dtype=np.float32).reshape(1, 4, 1)
    out = ToUint8().preprocess_frame(frame)

    assert out.dtype == np.uint8
    # 0.25*255=63.75~=64, 0.5*255=127.5~=128 (round half to even), 1.0*255=255
    assert np.array_equal(out, np.array([0, 64, 128, 255], dtype=np.uint8).reshape(1, 4, 1))


def test_todtype_uint8_to_float32_divides_by_max():
    frame = np.array([0, 128, 255], dtype=np.uint8).reshape(1, 3, 1)
    out = ToFloat32().preprocess_frame(frame)

    assert out.dtype == np.float32
    assert np.allclose(out, np.array([0.0, 128 / 255, 1.0], dtype=np.float32).reshape(1, 3, 1))


def test_todtype_uint16_to_uint8_rescales_through_unit():
    frame = np.array([0, 32768, 65535], dtype=np.uint16).reshape(1, 3, 1)
    out = ToUint8().preprocess_frame(frame)

    assert out.dtype == np.uint8
    # 0 => 0, 32768/65535~=0.50001 => 128, 65535 => 255
    assert np.array_equal(out, np.array([0, 128, 255], dtype=np.uint8).reshape(1, 3, 1))


def test_todtype_roundtrip_uint8_is_lossy_but_close():
    rng = np.random.default_rng(0)
    frame = rng.random((4, 5, 1)).astype(np.float32)

    quantized = ToUint8().preprocess_frame(frame)
    restored = ToFloat32().preprocess_frame(quantized)

    assert quantized.dtype == np.uint8
    assert restored.dtype == np.float32
    assert np.abs(restored - frame).max() <= 1 / 255  # bounded by the quantization step


def test_todtype_float_to_float_is_not_rescaled():
    # A non-normalized float must stay untouched when the target is also a float.
    frame = np.array([0.0, 2.5, 100.0], dtype=np.float64).reshape(1, 3, 1)
    out = ToFloat32().preprocess_frame(frame)

    assert out.dtype == np.float32
    assert np.allclose(out, frame.astype(np.float32))


def test_todtype_scale_false_is_raw_cast():
    frame = np.array([0.0, 1.0, 2.0, 200.9], dtype=np.float32).reshape(1, 4, 1)
    out = ToDtype(np.uint8, scale=False).preprocess_frame(frame)

    assert np.array_equal(out, np.array([0, 1, 2, 200], dtype=np.uint8).reshape(1, 4, 1))  # truncated


def test_todtype_clips_out_of_range_floats_without_overflow():
    frame = np.array([-0.5, 0.0, 1.0, 1.5], dtype=np.float32).reshape(1, 4, 1)
    out = ToUint8().preprocess_frame(frame)

    assert np.array_equal(out, np.array([0, 0, 255, 255], dtype=np.uint8).reshape(1, 4, 1))


def test_todtype_source_range_rescales_floats():
    frame = np.array([2000.0, 3500.0, 5000.0], dtype=np.float32).reshape(1, 3, 1)
    out = ToUint8(source_range=(2000.0, 5000.0)).preprocess_frame(frame)

    # (x - 2000) / 3000 -> [0, 0.5, 1] -> [0, 128, 255]
    assert np.array_equal(out, np.array([0, 128, 255], dtype=np.uint8).reshape(1, 3, 1))


def test_todtype_noop_when_dtype_already_matches():
    frame = np.zeros((3, 4, 1), dtype=np.uint8)
    out = ToUint8().preprocess_frame(frame)

    assert (out == frame).all()  # same object, no copy


@pytest.mark.parametrize("dtype", [np.bool_, np.complex64])
def test_todtype_invalid_dtype_raises(dtype):
    with pytest.raises(ValueError, match="integer or floating"):
        ToDtype(dtype)


def test_todtype_in_video_pipeline_uint8_roundtrip():
    rng = np.random.default_rng(0)
    data = rng.random((5, 8, 10, 1)).astype(np.float32)  # already in [0, 1)

    video = byotrack.Video(data).add_preprocessor(ToUint8())
    assert video.dtype == np.uint8

    video.add_preprocessor(ToFloat32())
    assert video.dtype == np.float32

    for i in range(len(data)):
        assert np.abs(video[i] - data[i]).max() <= 1 / 255


def test_todtype_preprocess_video_ndarray_vs_list(video_2d: np.ndarray):
    proc = ToDtype(np.float32)
    out_array = proc.preprocess_video(video_2d)

    frames = [video_2d[i] for i in range(len(video_2d))]
    out_list = proc.preprocess_video(frames)

    assert out_array.shape == out_list.shape
    assert np.array_equal(out_array, out_list)


def test_todtype_dtype_and_shape_attributes(video_2d: np.ndarray, video_3d: np.ndarray):
    for video in [video_2d, video_3d, video_2d.astype(np.float32), video_3d.astype(np.float64)]:
        proc = ToDtype(np.float32)
        proc.initialize(video)
        out_frame = proc.preprocess_frame(video[0])
        out_video = proc.preprocess_video(video)

        assert out_frame.dtype == out_video.dtype == proc.dtype == np.float32
        assert out_frame.shape == proc.shape == video.shape[1:]
        assert out_video.shape == video.shape


def test_todtype_aliases_set_expected_dtype(video_2d: np.ndarray):
    for proc, expected in [(ToUint8(), np.uint8), (ToUint16(), np.uint16), (ToFloat32(), np.float32)]:
        proc.initialize(video_2d)
        assert proc.dtype == expected
        assert proc.preprocess_frame(video_2d[0]).dtype == expected
