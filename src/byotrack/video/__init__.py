"""Video package.

Provide a Video class that reads video from disk. It implements slicing and iterable protocols.
Multiple preprocessors can be added to the video to modify (crop, normalize, register, ...) the frames at reading time.
"""

from byotrack.video.caching import Caching, DiskCaching, RAMCaching
from byotrack.video.preprocessor.channel_projection import ChannelProjection
from byotrack.video.preprocessor.dtype import ToDtype, ToFloat32, ToUint8, ToUint16
from byotrack.video.preprocessor.normalizer import IntensityNormalizer
from byotrack.video.preprocessor.preprocessor import VideoPreprocessor
from byotrack.video.preprocessor.registrator import Registrator
from byotrack.video.preprocessor.slicer import FrameSlicer
from byotrack.video.preprocessor.spatial_projection import SpatialProjection
from byotrack.video.preprocessor.temporal_equalization import TemporalEqualizer
from byotrack.video.preprocessor.temporal_smoothing import TemporalGaussianSmoothing
from byotrack.video.preprocessor.zoom import LocalMeanDownscaler, Zoom
from byotrack.video.reader import ArrayVideoReader, OpenCVVideoReader, TiffVideoReader, VideoReader
from byotrack.video.video import Video, VideoTransformConfig, video_dtype, video_length, video_shape
from byotrack.video.writer import save_frames_to_tiff

__all__ = [
    "ArrayVideoReader",
    "Caching",
    "ChannelProjection",
    "DiskCaching",
    "FrameSlicer",
    "IntensityNormalizer",
    "LocalMeanDownscaler",
    "OpenCVVideoReader",
    "RAMCaching",
    "Registrator",
    "SpatialProjection",
    "TemporalEqualizer",
    "TemporalGaussianSmoothing",
    "TiffVideoReader",
    "ToDtype",
    "ToFloat32",
    "ToUint8",
    "ToUint16",
    "Video",
    "VideoPreprocessor",
    "VideoReader",
    "VideoTransformConfig",
    "Zoom",
    "save_frames_to_tiff",
    "video_dtype",
    "video_length",
    "video_shape",
]
