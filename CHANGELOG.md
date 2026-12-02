# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.1.0] - 2026-12-01

### Added

- Video frame caching: new `Caching` passthrough preprocessor (with
  `RAMCaching` and `DiskCaching` backends), exposed as
  `byotrack.video.Caching` / `RAMCaching` / `DiskCaching`. A cache stores the
  frames flowing through it (the output of every preprocessor placed before
  it), so subsequent reads skip both the raw read and the upstream pipeline.
  It can be placed anywhere in the stack; preprocessors added after a cache
  keep running on the cached frame. Both backends support optional lossless
  ZSTD compression (`compress`, `level`); `DiskCaching` stores frames in an
  auto-cleaned temporary folder.
- New `ZSTD_VIDEO` environment variable / `byotrack.ZSTD_VIDEO` flag,
  controlling the default compression of cached video frames (defaults to
  `False`).
- DType conversion preprocessors: `ToDtype` and the `ToUint8`, `ToUint16`,
  `ToFloat32` shortcuts, backed by a `convert_dtype` helper. They convert
  frames between integer/float dtypes, rescaling intensities by the dtype
  ranges following the usual unit-range convention (with `scale` and
  `source_range` options). Useful before a `Caching` to store compact,
  well-compressing frames.
- `TemporalGaussianSmoothing` preprocessor: fuse neighboring frames in time
  with a Gaussian kernel to increase the SNR (e.g. to recover a longer
  effective exposure when temporally subsampling a high-frame-rate video).
  The `on_reader` flag selects whether the temporal window is expressed in
  underlying-reader or output (sliced) frame units.
- `Video` pipeline management: `pop_preprocessor` (remove the last added
  preprocessor), `clear_preprocessors` (reset the whole preprocessing stack,
  keeping temporal slicing) and `clear_temporal_slicing` (reset temporal
  slicing, keeping preprocessors).
- `IntensityNormalizer` (and `Video.normalize`) gained a `frame_sampler`
  argument to control which frames the normalization stats are computed on,
  with `regular_sampler` and `first_frames_sampler` helpers.
- `Video.save`: write a video to a TIFF file streaming one frame at a time,
  so arbitrarily long videos (2D or 3D) can be saved without ever holding the
  whole video in memory. Defaults to an OME-TIFF (BigTIFF above 4 GB) -- a
  well-specified, portable format valid at any size, with hyperstack axes
  preserved. `compression` (e.g. `"zlib"`) streams a compressed, recognized
  ImageJ hyperstack instead (capped at 4 GB of compressed data; on overflow a
  clear error asks for `bigtiff=True`, a BigTIFF ImageJ hyperstack with no
  limit), and `imagej=True` opts into a native ImageJ hyperstack for the
  uncompressed path. Extra arguments are forwarded to the underlying tifffile
  writer. Backed by a reusable `byotrack.video.save_frames_to_tiff` helper.

### Changed

- `byotrack.fiji.save_detections` now streams the segmentation masks frame by
  frame (no longer builds the whole stack in memory) and compresses by default
  (`compression="zlib"`), dramatically shrinking sparse masks while still
  producing a recognized ImageJ hyperstack (axes, including the 3D T/Z split,
  preserved) that Fiji/TrackMate open correctly. Pass `compression=None` for an
  uncompressed OME-TIFF (or `imagej=True`) hyperstack, or `bigtiff=True` for a
  BigTIFF ImageJ hyperstack above the 4 GB compressed limit.
- `IntensityNormalizer` now samples the stats frames regularly along the
  temporal axis by default (`regular_sampler`) instead of using the first
  `compute_stats_on` frames. This changes the computed normalization
  statistics (and therefore the output) on videos whose intensity varies over
  time; pass `frame_sampler=first_frames_sampler` to restore the old behavior.
- `VideoPreprocessor.initialize` now returns `self` (was `None`), to allow
  chaining.
- `TemporalEqualizer` now computes its temporal equalization in float64
  (was float32), avoiding large floating-point errors on long videos.
- Accessing an uninitialized preprocessor now raises `RuntimeError` instead of
  `ValueError` (`Registrator`, `TemporalGaussianSmoothing`), matching the base
  `VideoPreprocessor`.

### Fixed:

- `TiffVideoReader` (and `FrameTiffLoader`) now memory-map series whose image
  data is stored contiguously. This makes byotrack able to reload large ImageJ
  hyperstacks (> 4 GB, stored as a single IFD) that previously failed to load,
  and speeds up reading of any contiguous TIFF.

## [2.0.8] - 2026-11-10

### Deprecated

- `AssociationMethod.OPT_SMOOTH` / `SPARSE_OPT_SMOOTH` are renamed to
  `OPT_ALT` / `SPARSE_OPT_ALT` ("alternative" cost thresholding, matching
  `pylapy`'s terminology). The old names still work but now emit a
  `DeprecationWarning`. The default association method of the frame-by-frame
  linkers (`NearestNeighbor`, `KalmanLinker`, `KOFT`, `TrackOnStraLinker`) is
  now `SPARSE_OPT_ALT` (same behavior, new name).

### Changed

- Migrated to `pylapy` v2 (now requires `pylapy >= 1.2.0`) and dropped the
  `[scipy]` extra. The LAP solver is now called with the new `cost_limit` /
  `alternative_cost` keyword arguments (in `AssociationMethod.solve` and
  `DistStitcher`), instead of manually thresholding the cost matrix.
- Bumped the `geff` dependency (now resolves to `geff` 1.3.1 on Python < 3.11
  and 1.4.0 on Python >= 3.11).

### Fixed

- `byotrack.geff.save_tracks_to_geff`: fixed saving of empty track
  collections, which previously wrote invalid geff metadata (referencing a
  `track_id` node property that no graph node carried). See
  [geff#470](https://github.com/live-image-tracking-tools/geff/issues/470).

## [2.0.7] - 2026-10-08

### Added

- `Track.temporal_slice_filter`: restrict a collection of tracks to a
  temporal slice `[start:stop:step]`, following Python/NumPy slice semantics
  on the time axis (selected frames are re-indexed onto a compressed
  timeline). A negative `step` reverses time (merges then become splits and
  vice versa), tracks with no selected frame are dropped, and merge/split
  links pointing outside the window are reset to `-1`.
- `Detections.save` and `Detections.save_multi_frames_detections`: new
  `compress` argument to force (or disable) ZSTD compression of the
  segmentation mask when writing, overriding the object's own `_compress`.
- `Detections.load_multi_frames_detections`: now accepts `cache` and
  `compress` arguments, like `Detections.load`.

### Changed

- ZSTD segmentation compression is no longer marked experimental. The
  `compress` argument across the `Detections` API now defaults to `None` and
  is resolved to `byotrack.ZSTD_SEG` at call time, so overriding
  `byotrack.ZSTD_SEG` after import now takes effect (previously the default
  was bound at import time).
- `OpticalFlow`: frame preprocessing is now skipped entirely when
  `downscale == 1.0` and `blur is None`, avoiding a needless
  resample/blur round-trip at scale 1.0. `DummyOpticalFlow` gained explicit
  `downscale`/`blur` constructor arguments.
- Frame-by-frame linker: merge association now uses a mass-based cost factor
  (previously a TODO). The association cost is increased when the two merging
  tracks' masses do not sum to the candidate detection's mass or are unevenly
  weighted.

### Fixed

- `byotrack.napari.tracks_to_napari_tracks`: guard against `parent_id` /
  `merge_id` referencing a track absent from the collection, which could
  raise or build an incorrect lineage graph.
- `byotrack.napari.visualize`: correctly handle an empty
  `detections_sequence` by testing its length explicitly instead of relying
  on truthiness (which is ambiguous for array-like sequences).

## [2.0.6] - 2026-08-25

### Added

- New video rescaling preprocessors, `Zoom` and `LocalMeanDownscaler`
  (`byotrack.video.preprocessor.zoom`), along with `Video.rescale`,
  `Video.resize` and `Video.isotrope` convenience methods to spatially
  rescale/resize a video or bring an anisotropic (typically 3D) video to an
  isotropic voxel size.
- New `TemporalEqualizer` video preprocessor
  (`byotrack.video.preprocessor.temporal_equalization`) to correct slow
  temporal illumination drift (bleaching, light source drift, ...): it
  tracks a reference intensity quantile through time, smooths/interpolates
  it with a thin-plate spline, and rescales each frame so that this
  quantile stays ~1.0 across the video.
- `IntensityNormalizer`/`Video.normalize`: new `gamma` argument to apply
  gamma correction after intensity normalization.

### Changed

- `VideoPreprocessor.initialize`/`preprocess_video`: now accept an
  optional `frame_ids` argument (indices of the frames being processed),
  used by `TemporalEqualizer` to know each frame's temporal position when
  preprocessing a slice/subset of a video rather than the whole sequence.
- `ChannelProjection`, `SpatialProjection`, `IntensityNormalizer` and
  `TemporalEqualizer`: preprocessors now consistently use
  `np.ndarray.astype(..., copy=False)`, avoiding array copies that were
  previously made despite existing "copy only if needed" comments.
- `ChannelProjection`/`SpatialProjection`: `"mean"` projection of
  integer-typed videos now falls back to the frame-by-frame path instead
  of converting the whole video to a large `float64` array and back,
  reducing peak memory usage.

### Fixed

- `byotrack.napari.add_video`: fixed the computation of image layers'
  `contrast_limits` upper bound, which previously relied on napari's
  default and could leave videos poorly contrasted when displayed
  (notably for lazily-loaded videos, where napari cannot infer the range
  from the full data).

## [2.0.5] - 2026-08-19

### Breaking Changes

- **`byotrack.napari.tracks_to_napari_tracks`**: no longer returns a separate
  `lineage_ids` array. It now returns a 3-tuple `(points, graph,
  features_points)`, with lineage ids folded into
  `features_points["lineage_ids"]` (computed automatically unless already
  provided through the `features` argument).
- **`icy.load_tracks`**: track identifiers are no longer parsed from Icy's
  XML `id` attribute, whose format turned out to be a badly interpreted
  value producing large, nonsensical identifiers that broke napari track
  visualization. Tracks are now assigned sequential identifiers (0 to N-1)
  in file order until the original format is understood.

### Added

- New `TrackAstraLinker` (`byotrack.implementation.linker.trackastra`):
  wraps the official TrackAstra graph-optimization solver (ILP or greedy,
  with or without division support) directly, as an alternative to the
  existing online `TrackOnStraLinker`. Requires `pip install trackastra`
  (and the `trackastra[ilp]` extra for the ILP solver).

## [2.0.4] - 2026-08-17

### Added

- `byotrack.Video.__array__`: efficient conversion to a numpy array. `np.asarray(video)`/
  `np.array(video)` now preallocate the output array and fill it frame by frame, instead
  of falling back to numpy's generic sequence conversion (which first collects every
  frame into a Python list), roughly halving peak memory usage. Raises `ValueError` if
  called with `copy=False`, since a copy cannot be avoided.

### Changed

- `TrackingGraph.from_tracks`: reworked to build nodes and edges in batches
  (`add_nodes_from`/`add_edges_from`) with vectorized NaN filtering instead of a
  per-point Python loop, significantly reducing computation time on large track sets.
- `byotrack.fiji.save_detections`: the segmentations array is now preallocated and
  filled frame by frame instead of built through `np.concatenate`, reducing peak memory
  usage.

## [2.0.3] - 2026-08-17

### Breaking Changes

- **`byotrack.napari`**: `add_detections`/`visualize`'s `color_from_labels`
  argument is renamed to `color_detections_from_labels`. `add_optical_flow`/
  `visualize_flow_deformation`'s `size` argument is renamed to `node_size`
  (and a new `edge_width` argument controls the grid wireframe width, now
  defaulting to a thinner `0.1`).
- **`update_detections_from_tracks`**: `radius` no longer accepts a
  broadcastable `torch.Tensor`. It is now either a scalar, or a mapping from
  `track.identifier` to a scalar or a per-track-local-frame sequence, so
  that the radius no longer depends on tracks iteration order.

### Added

- `byotrack.napari.add_tracks`/`visualize`: new `track_features` argument to
  register additional per-track (or per-track-and-frame) features on the
  Napari Tracks layer, enabling coloring tracks by arbitrary features (not
  only by identifier/lineage).
- `ctc.load_detections`: new `correct_for_missing_frames` argument to
  support CTC gold ground-truth segmentations where some frames (or, in 3D,
  some Z-planes) are missing annotation files. Missing frames/planes are
  filled with empty detections so the returned sequence spans every index
  up to the maximum frame found.
- `KalmanLinkerParameters.estimate_process_std_from_tracks` and
  `KOFTLinkerParameters.estimate_flow_std_from_tracks`: new `mini` argument
  to clip the estimated std to a minimum value (default: 0.5), avoiding
  degenerate (too small) estimates.

### Changed

- KOFT now estimates its association threshold using the grounded
  likelihood `p(z_t^pos | past)` (restricted to the position, since velocity
  is not used in the association cost), instead of relying on the previous
  KOFT implementation's projected precision. The association threshold is
  adjusted accordingly.

### Fixed

- `update_detections_from_tracks` no longer relies on the iteration order
  of `tracks` to resolve per-track disk radii.

## [2.0.2] - 2026-07-17

### Breaking Changes

- **`ctc.save_tracks`**: `anisotropy` is now a `tuple[float, float, float]`
  (`ani_z, ani_y, ani_x`) instead of a single float (the relative
  depth-to-xy pixel size). It now relies on the new
  `update_detections_from_tracks` to draw disks/relabel detections.
- **`byotrack.geff.save_tracks_to_geff`**: `drop_nan` and `split_channels`
  now default to `True` instead of `False`, producing napari-geff
  compatible files by default. Pass `drop_nan=False, split_channels=False`
  to keep the previous ByoTrack round-trip behavior.

### Added

- `byotrack.update_detections_from_tracks`: relabels detections with their
  matched track identifiers, optionally drops unmatched detections (false
  positives) and draws disks for tracks with a known position but no
  matching detection (false negatives).
- `Registrator` video preprocessor: online translation registration of a
  video against a reference frame using phase cross-correlation
  (`skimage.registration.phase_cross_correlation` + `scipy.ndimage.shift`).
- `color_from_labels` option in `byotrack.napari` (`add_detections`,
  `detections_to_napari_segmentation`) to color segmentation layers using
  the `Detections.labels` attribute (e.g. track identifiers) instead of
  per-frame detection identifiers.

### Fixed

- `DetectionsFilter` was combining `min_area`/`max_area` constraints with
  `&` instead of `|`, so detections were never actually filtered out.

## [2.0.1] - 2026-07-13

### Breaking Changes

- **CTC dataset format**: `save_detections`, `save_tracks` and the private
  `_save_metadata` now take the object to save as the first positional
  argument and the path as the second (`save(obj, path)`), matching the
  convention used elsewhere in the library. `detections_sequence` in
  `save_tracks` is now keyword-only.
- **`EMHTParameters`**: renamed `expected_initial_particles` to
  `expected_initial_targets` and `expected_new_particles` to
  `expected_new_targets`.

### Added

- New `byotrack.geff` package: IO support for the
  [Graph Exchange File Format (GEFF)](https://liveimagetrackingtools.org/geff/latest/),
  with `save_tracks_to_geff` / `load_tracks_from_geff`,
  `save_video_to_zarr` / `load_video_from_zarr` /
  `load_video_from_geff`, and `save_detections_to_zarr` /
  `load_detections_from_zarr` / `load_detections_from_geff`.
- `TrackingGraph.from_tracks` now accepts a `drop_nan` keyword argument to
  drop undefined (NaN) positions instead of keeping them as NaN-valued
  nodes (useful for software that doesn't support NaN node positions).
- `ctc.load_detections`: wraps `GroundTruthDetector` to load CTC-format
  detections in one call.
- `byotrack.video.video_length`, `video_shape` and `video_dtype`
  utilities to introspect a video (duck-typed) without necessarily loading
  its first frame, and without requiring `__len__` support — enabling
  future support for zarr-based videos.

### Changed

- Docstrings and the top-level `byotrack` package example now consistently
  use "targets" instead of "particles", and the getting-started example
  was updated to reflect the current API (`VideoProcessor`, `napari`
  visualization, `KalmanLinker`).

### Fixed

- `Detector.run`, `OnlineLinker.run` and `MultiStepTracker`/
  `BatchMultiStepTracker` now use the new video introspection utilities
  instead of `len(video)`, so they work with videos that don't support
  `__len__` (e.g. zarr-backed videos).

## [2.0.0] - 2026-07-06

### Breaking Changes

- **Detections API**: Replaced the single `Detections` class with multiple
  typed implementations (`PointDetections`, `BBoxDetections`,
  `SegmentationDetections`). Added the `DetectionsLike` protocol and an
  `as_detections()` helper for automatic conversion. Linkers now accept `None`
  as the video argument.
- **Video API**:
  - `shape` now includes the channel axis: `(T, H, W, C)` in 2D, matching
    `np.asarray(video).shape`. The old `shape` was `(T, H, W)`.
  - `channels` property removed (use `shape[-1]` instead).
  - `VideoTransformConfig` / `set_transform` are **deprecated** (they still
    work but will be removed in a future release). Use the new
    `VideoProcessor` API instead: `video.normalize()`,
    `video.add_preprocessor()`, and channel/spatial slicing.

### Added

- New `VideoProcessor` API: a modular, chainable preprocessing pipeline
  (`IntensityNormalizer`, `ChannelProjection`, `SpatialProjection`,
  `FrameSlicer`).
- New `byotrack.napari` package for visualizing videos, detections, optical
  flow, and tracks in [napari](https://napari.org/). Supports 2D and 3D data,
  split/merge events, anisotropy, and lazy visualization.
- `ArrayVideoReader`: wrap any numpy array (or array-like) as a `Video`.
- `dtype` property on `VideoReader` and `Video`.
- Extended video slicing: channel selection, spatial projection, and ellipsis
  (`...`) are now supported.
- `GroundTruthDetector` moved to the public `byotrack.api` package; it now
  supports `BatchMultiStepTracker` with a separate segmentation video.
- `Track.dim` property.
- Parameter estimators for ByoTrack linkers (SKT/KOFT).
- `DetectionsFilter` (renamed from `FilterDetections`).
- Comprehensive test suite across the api, dataset, fiji, icy, and video
  packages.
- Weekly CI run against the latest dependency versions.

### Fixed

- Mean projection overflow for large pixel values.
- Numba segmentation function returning wrong values for unsigned integer
  dtypes (`-1` was interpreted as `255` for `uint8`).
- CTC example script updated to work with the new Detections and Video APIs.
- Examples notebooks updated to work with the APIs.
