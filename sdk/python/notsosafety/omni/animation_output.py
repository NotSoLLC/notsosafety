"""Bounded, full-sequence image resizing after the original passes its checks."""

from __future__ import annotations

import math
import time
from concurrent.futures import CancelledError
from io import BytesIO
from struct import error as StructError

from PIL import GifImagePlugin, Image

from .. import video
from .downscale import MAX_ANIMATION_FRAMES, animation_mime
from .result import DownscaledImage, _BoundedBuffer, _FrameLimit

# Bound both the work of decoding all source frames and the RGBA sequence
# retained for Pillow's encoders. Count the full canvas even for delta frames.
_MAX_SOURCE_PIXELS = 512 * 1024**2
_MAX_OUTPUT_PIXELS = 32 * 1024**2
_MAX_SECONDS = 120


def _check(cancelled, deadline):
    if cancelled is not None and cancelled.is_set():
        raise CancelledError
    if time.monotonic() > deadline:
        raise TimeoutError


def _save_gif(stream, frames, durations, loop, cancelled, deadline):
    # Write each composited canvas separately. The multi-frame GIF encoder
    # otherwise merges identical neighbours and can discard their delays.
    for index, (frame, duration) in enumerate(zip(frames, durations, strict=True)):
        _check(cancelled, deadline)
        colors = frame.convert("RGB").quantize(255, method=Image.Quantize.FASTOCTREE)
        # Reserve index zero for transparent pixels and clear the canvas
        # between frames so moving objects leave no trails.
        indexed = colors.point([min(i + 1, 255) for i in range(256)])
        palette = colors.getpalette()[:3 * (colors.getextrema()[1] + 1)]
        indexed.putpalette([0, 0, 0] + palette)
        indexed.paste(0, mask=frame.getchannel("A").point(lambda a: 255 if a < 128 else 0))
        if index == 0:
            info = {"transparency": 0, "background": 0}
            if loop is not None:
                info["loop"] = loop
            for chunk in GifImagePlugin.getheader(indexed, info=info)[0]:
                stream.write(chunk)
        for chunk in GifImagePlugin.getdata(
            indexed, duration=duration, disposal=2, transparency=0, include_color_table=index > 0,
        ):
            stream.write(chunk)
    stream.write(b";")


def _encode(frames, fmt, durations, loop, poster, limits, cancelled, deadline):
    with _BoundedBuffer(limits.max_image_bytes) as stream:
        if fmt == "GIF":
            _save_gif(stream, frames, durations, loop, cancelled, deadline)
        else:
            if fmt == "WEBP":
                quality = limits.image_quality
                options = {"lossless": True} if quality == "passthrough" else {"quality": quality}
            else:
                # Each frame is already composited. Replace the previous pixels.
                options = {"default_image": poster, "disposal": 0, "blend": 0}
            frames[0].save(stream, format=fmt, save_all=True, append_images=frames[1:],
                           duration=durations, loop=loop, **options)
        return stream.getvalue()


def _verify(data, fmt, size, durations, loop, poster, cancelled, deadline):
    with Image.open(BytesIO(data)) as copy:
        if (copy.format != fmt or not copy.is_animated or copy.n_frames != len(durations) + poster
                or copy.info.get("loop") != loop or bool(copy.info.get("default_image")) != poster):
            return False
        for index in range(copy.n_frames):
            _check(cancelled, deadline)
            copy.seek(index)
            copy.load()
            if copy.size != size:
                return False
            if index >= poster and abs(copy.info.get("duration", 0) - durations[index - poster]) > 1:
                return False
    return True


def resize_animation(data, source_mime, meta, limits, cancelled):
    side = max(meta.width, meta.height)
    if side <= limits.max_image_side and len(data) <= limits.max_image_bytes:
        return None, None
    mime = animation_mime(source_mime, limits.image_format)
    pixels = meta.width * meta.height * meta.frame_count
    if (not mime or not meta.is_animated_image or video._check_metadata_bounds(meta)
            or not 2 <= meta.frame_count <= MAX_ANIMATION_FRAMES or pixels > _MAX_SOURCE_PIXELS
            or not 0 < meta.duration_s <= _MAX_SECONDS):
        return None, "source_limit"

    deadline = time.monotonic() + 60
    fmt = mime.split("/")[1].upper()
    def fit(scale):
        return tuple(max(1, round(x * scale)) for x in (meta.width, meta.height))

    size = fit(min(1, limits.max_image_side / side, math.sqrt(_MAX_OUTPUT_PIXELS / pixels)))
    frames, durations = [], []
    try:
        with Image.open(BytesIO(data)) as source:
            if source.format != source_mime.split("/")[1].upper() or source.n_frames != meta.frame_count:
                return None, "stream_validation_failed"
            poster = bool(source.info.get("default_image"))
            if poster and fmt != "PNG":
                # A separate, non-playing APNG poster has no WebP equivalent.
                return None, "unsupported_animation_format"
            loop = source.info.get("loop")
            if source.format == "GIF" and fmt != "GIF":
                # GIF counts repeats after the first play. WebP and APNG
                # count all plays. Zero means infinite in all three formats.
                loop = 1 if loop is None else loop + 1 if loop else 0
            for index in range(meta.frame_count):
                _check(cancelled, deadline)
                source.seek(index)
                if source.size != (meta.width, meta.height):
                    return None, "stream_validation_failed"
                # Seeking in order applies the source's disposal and blending.
                with source.convert("RGBA") as canvas:
                    frame = canvas.resize(size, Image.Resampling.LANCZOS)
                    frame.info.clear()
                    frames.append(frame)
                if index >= poster:
                    durations.append(source.info.get("duration", 0))

        for _ in range(8):
            _check(cancelled, deadline)
            try:
                payload = _encode(frames, fmt, durations, loop, poster, limits, cancelled, deadline)
            except _FrameLimit:
                if max(size) == 1:
                    break
                # Recompute the aspect ratio from the source on each retry.
                size = fit((max(size) * 3 // 4) / side)
                for i, frame in enumerate(frames):
                    _check(cancelled, deadline)
                    frames[i] = frame.resize(size, Image.Resampling.LANCZOS)
                    frame.close()
                continue
            if not _verify(payload, fmt, size, durations, loop, poster, cancelled, deadline):
                return None, "stream_validation_failed"
            return DownscaledImage(*size, payload, mime), None
        return None, "byte_limit_exceeded"
    except (EOFError, OSError, KeyError, ValueError, TypeError, IndexError, OverflowError, StructError, SyntaxError):
        return None, "animation_encoding_failed"
    finally:
        for frame in frames:
            frame.close()
