"""Per-scanner and per-request output settings, independent of hazard detection."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Literal, get_args

ImageFormat = Literal["passthrough", "jpeg", "png", "webp"]
VideoFormat = Literal["passthrough", "mp4", "webm", "mov", "mkv"]
Quality = int | Literal["passthrough"]
IMAGE_FORMATS = get_args(ImageFormat)
VIDEO_FORMATS = get_args(VideoFormat)
VIDEO_MIME_TYPES = {
    "mp4": "video/mp4",
    "webm": "video/webm",
    "mov": "video/quicktime",
    "mkv": "video/x-matroska",
}
VIDEO_EXTENSIONS = {mime: ext for ext, mime in VIDEO_MIME_TYPES.items()}
MAX_ANIMATION_FRAMES = 600


def animation_mime(source, image_format):
    """JPEG is a still-only preference. Keep the original animation in that case."""
    if source not in ("image/gif", "image/webp", "image/png"):
        return None
    return f"image/{image_format}" if image_format in ("webp", "png") else source


@dataclass(frozen=True)
class DownscaleSettings:
    """Output limits and encoding preferences for resized copies."""

    max_image_side: int = 4096
    max_image_bytes: int = 16 * 1024**2
    max_video_long_side: int = 1920
    max_video_short_side: int = 1080
    max_video_bytes: int = 32 * 1024**2
    max_video_seconds: int = 120
    max_video_fps: int = 60
    image_format: ImageFormat = "passthrough"
    image_quality: Quality = "passthrough"
    video_format: VideoFormat = "passthrough"
    video_quality: Quality = "passthrough"

    def __post_init__(self):
        if self.image_format not in IMAGE_FORMATS:
            raise ValueError("image_format must be passthrough, jpeg, png or webp")
        if self.video_format not in VIDEO_FORMATS:
            raise ValueError("video_format must be passthrough, mp4, webm, mov or mkv")
        for name in ("image_quality", "video_quality"):
            quality = getattr(self, name)
            if quality != "passthrough" and (type(quality) is not int or not 1 <= quality <= 100):
                raise ValueError(f"{name} must be passthrough or an integer from 1 to 100")
        for field in fields(self):
            if not field.name.startswith("max_"):
                continue
            value = getattr(self, field.name)
            minimum = 2 if field.name in {"max_video_long_side", "max_video_short_side"} else 1
            if type(value) is not int or not minimum <= value <= field.default:
                raise ValueError(f"{field.name} must be an integer from {minimum} to {field.default}")

    def override(self, values=None):
        if values is None:
            return self
        if isinstance(values, DownscaleSettings):
            return values
        if not isinstance(values, Mapping) or values.keys() - vars(self).keys():
            raise ValueError("Expected a mapping of downscale settings")
        return replace(self, **values)

    def restricted(self, values):
        """Remote requests may tighten the host's limits."""
        requested = self.override(values)
        return replace(requested, **{
            key: min(limit, getattr(requested, key)) for key, limit in vars(self).items() if key.startswith("max_")
        })


DEFAULT_DOWNSCALE = DownscaleSettings()
