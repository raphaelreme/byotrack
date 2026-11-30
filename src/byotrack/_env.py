import os
import warnings


def parse_bool_from_env(key: str, *, default: bool) -> bool:
    """Parse a boolean environment variable."""
    if key not in os.environ:
        return default

    value = os.environ[key].strip().lower()

    if value in ["0", "false", "no", "f", "n"]:
        return False

    if value in ["1", "true", "yes", "t", "y"]:
        return True

    warnings.warn(
        f"Environment variable {key} expects a boolean value (found {value}) => Defaults to {default}.", stacklevel=2
    )
    return default


# Default for compressing segmentation mask in Detections to reduce RAM usage
ZSTD_SEG = parse_bool_from_env("ZSTD_SEG", default=False)

# Default for compressing cached video frames (byotrack.video.Caching) to reduce RAM/disk usage
ZSTD_VIDEO = parse_bool_from_env("ZSTD_VIDEO", default=False)

# Cache numba compilation to improve future runtime
NUMBA_CACHE = parse_bool_from_env("NUMBA_CACHE", default=True)
