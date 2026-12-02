"""Utilities for inputs/outputs with fiji."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from xml.etree import ElementTree as ET

import numpy as np
import torch

import byotrack
from byotrack.video.writer import save_frames_to_tiff

if TYPE_CHECKING:
    import os
    from collections.abc import Sequence


def save_detections(
    detections_sequence: Sequence[byotrack.Detections],
    path: str | os.PathLike,
    *,
    imagej: bool | None = None,
    ome: bool | None = None,
    bigtiff: bool | None = None,
    compression: str | int | None = "zlib",
    progress_bar: str | None = "Saving detections to tiff...",
    **kwargs: Any,
) -> None:
    """Save a sequence of detections as a stack of segmentation that can be reload by the trackmate label detector.

    Streams the segmentation masks frame by frame (one frame in memory at a time), so arbitrarily
    long sequences can be saved. The result is reloadable with `byotrack.Video`.

    By default the stack is compressed (``"zlib"``), which shrinks sparse masks dramatically, and
    written as a *recognized* ImageJ hyperstack (axes preserved, including the 3D T/Z split), so
    Fiji/TrackMate open it correctly. A compressed ImageJ file is capped at 4 GB (effectively
    unreachable for masks, which compress ~100x); on overflow a clear error asks for ``bigtiff=True``
    (a BigTIFF ImageJ hyperstack). Pass ``compression=None`` for an uncompressed OME-TIFF (or
    ``imagej=True``) hyperstack (see `byotrack.Video.save`).

    Warning: Point / Bbox based detections may have out-of-frame detections, which will not be saved.

    Args:
        detections_sequence (Sequence[Detections]): Detections for each frame.
        path (str | os.PathLike): Output path.
        imagej (bool | None): For the uncompressed path (``compression=None``), force the native
            ImageJ hyperstack format. Default: None (OME-TIFF). Ignored when compressing (always ImageJ).
        ome (bool | None): For the uncompressed path, force/forbid OME-TIFF. Default: None (OME-TIFF).
        bigtiff (bool | None): Force/forbid BigTIFF. Default: None (uncompressed: auto, BigTIFF above
            4 GB; compressed: ``bigtiff=True`` lifts the 4 GB cap with a BigTIFF ImageJ).
        compression (str | int | None): Compression passed to tifffile. Default: ``"zlib"``.
        progress_bar (str | None): If a string, display a tqdm progress bar over the frames with
            this description; if None, no progress bar. Default: ``"Saving detections to tiff..."``.
        **kwargs: Additional arguments forwarded to the underlying tifffile writer.

    """
    if not detections_sequence:
        raise ValueError("No detections to save.")

    # byotrack layout (T, [Z, ]Y, X, C): add the (singleton) channel axis the writer expects.
    shape = (len(detections_sequence), *detections_sequence[0].shape, 1)

    save_frames_to_tiff(
        (detections.segmentation.numpy().astype(np.uint16)[..., None] for detections in detections_sequence),
        shape,
        np.dtype(np.uint16),
        path,
        imagej=imagej,
        ome=ome,
        bigtiff=bigtiff,
        compression=compression,
        progress_bar=progress_bar,
        **kwargs,
    )


def load_tracks(path: str | os.PathLike) -> list[byotrack.Track]:
    """Load tracks saved by trackmate.

    Format example:

    .. code-block:: xml

        <TrackMate>
            <Model>
                <AllSpots>
                    <SpotsInFrame frame="0">
                        <Spot ID="2811" POSITION_X="552.0" POSITION_Y="143.0" POSITION_Z="0.0">...</Spot>
                        ...
                    </SpotsInFrame>
                    ...
                </AllSpots>
                <AllTracks>
                    <Track TRACK_ID="0">
                        <Edge SPOT_SOURCE_ID="24068" SPOT_TARGET_ID="20796"/>
                        ...
                    </Track>
                </AllTracks>
            </Model>
        </TrackMate>

    Args:
        path (str | os.PathLike): Input path

    Returns:
        List[Track]: Parsed tracks

    """
    tracks = []
    model = ET.parse(path).getroot().find("Model")  # noqa: S314 # XXX: Check how to solve this
    if model is None:
        raise ValueError("No tracks found in the given file.")

    # Load all spots to rebuild tracks
    z_s = set()
    spots = {}
    for frame_spots in model.findall("AllSpots")[0]:
        for spot in frame_spots:
            spots[spot.get("ID")] = (
                int(frame_spots.attrib["frame"]),
                float(spot.attrib["POSITION_X"]),
                float(spot.attrib["POSITION_Y"]),
                float(spot.attrib["POSITION_Z"]),
            )
            z_s.add(float(spot.attrib["POSITION_Z"]))

    dim = 2 if len(z_s) == 1 else 3

    # Go through tracks and rebuild from edges
    for track in model.findall("AllTracks")[0].findall("Track"):
        track_spots = {spots[edge.get("SPOT_SOURCE_ID")] for edge in track.findall("Edge")}
        track_spots.update(spots[edge.get("SPOT_TARGET_ID")] for edge in track.findall("Edge"))
        spot_data = sorted(track_spots)
        start = spot_data[0][0]

        old_frame = start - 1
        points = []
        for frame, x, y, z in spot_data:
            # Extend with nan if there is a temporal gap
            if frame <= old_frame:
                raise NotImplementedError("Reading track splitting is not supported yet")
            points.extend([[torch.nan] * dim] * (frame - old_frame - 1))
            points.append([z, y, x] if dim == 3 else [y, x])  # noqa: PLR2004
            old_frame = frame

        tracks.append(byotrack.Track(start, torch.tensor(points), int(track.attrib["TRACK_ID"])))

    return tracks


# Tracks could be saved in a simpler format by TrackMate with ExportTracksToXML.
# But this format is the one used in GUI, so let's focus on this one.
