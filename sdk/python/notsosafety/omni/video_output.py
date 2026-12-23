"""Optional video delivery copies. Run only after the original passes its checks."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from concurrent.futures import CancelledError
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from .. import video
from .downscale import DEFAULT_DOWNSCALE, VIDEO_EXTENSIONS, VIDEO_MIME_TYPES
from .files import detect_type
from .media import _has_audio
from .result import MAX_VIDEO_SECONDS, DownscaledVideo

_MAX_FRAMES = MAX_VIDEO_SECONDS * 60


def target_size(meta, limits=DEFAULT_DOWNSCALE, source_bytes=0):
    """Fit a landscape or portrait clip into the requested box without upscaling."""
    long, short = sorted((meta.width, meta.height), reverse=True)
    scale = min(1, limits.max_video_long_side / long, limits.max_video_short_side / short)
    over_bytes = limits.max_video_bytes < DEFAULT_DOWNSCALE.max_video_bytes and source_bytes > limits.max_video_bytes
    if scale == 1 and not over_bytes:
        return None
    return tuple(max(2, 2 * int(side * scale / 2)) for side in (long, short))


def _encoding_options(fmt, quality, rate, source_rate):
    """Translate the shared quality scale to codec-specific constrained quality."""
    webm = fmt == "webm"
    if quality == "passthrough":
        # The original encoder quality generally isn't stored. Use a high
        # quality target constrained by the measured source video bitrate.
        if source_rate > 0:
            rate = min(rate, max(32, source_rate))
        crf = 22 if webm else 16
    else:
        # Higher SDK quality means lower quantization for both encoders.
        worst, best = (55, 14) if webm else (45, 12)
        crf = round(worst - (quality - 1) * (worst - best) / 99)
    options = ["-crf", str(crf), "-maxrate", f"{rate}k", "-bufsize", f"{rate * 2}k"]
    if webm:
        # Keep VP9 from spending unused bitrate on quality above the request.
        options.extend(["-c:v", "libvpx-vp9", "-qmin", str(crf), "-b:v", f"{rate}k", "-deadline", "realtime",
                        "-cpu-used", "5", "-lag-in-frames", "0", "-c:a", "libopus"])
    else:
        options.extend(["-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac"])
    if fmt in ("mp4", "mov"):
        options.extend(["-movflags", "+faststart"])
    else:
        options.extend(["-avoid_negative_ts", "disabled"])
    return options


@lru_cache(maxsize=1)
def _frame_sync(ffmpeg):
    # Probe without input. Older builds only accept -vsync, which FFmpeg 9 removed.
    mode = ("-fps_mode", "passthrough")
    probe = subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", *mode, "-version"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
    )
    return mode if probe.returncode == 0 else ("-vsync", "0")


def _encode(source, output, size, cancelled, budget, options):
    long, short = size
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    # Use the actual orientation after FFmpeg applies any display rotation.
    scale = f"scale='if(gte(iw,ih),{long},{short})':'if(gte(iw,ih),{short},{long})'"
    command = [
        ffmpeg, "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "file",
        "-max_pixels", str(video.MAX_DELIVERY_PIXELS), "-threads", "2", "-filter_threads", "1",
        "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?", "-map_metadata", "-1",
        "-map_metadata:s", "-1", "-map_chapters", "-1", "-sn", "-dn", "-vf", scale, *_frame_sync(ffmpeg),
        *options, "-threads:v", "2", "-pix_fmt", "yuv420p", "-b:a", "128k", "-ac", "2", "-fflags", "+bitexact",
        "-frames:v", str(_MAX_FRAMES + 1), "-fs", str(budget + 1), str(output),
    ]
    deadline = time.monotonic() + 60
    with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as process:
        try:
            while process.poll() is None:
                if cancelled is not None and cancelled.is_set():
                    raise CancelledError
                if time.monotonic() >= deadline:
                    raise TimeoutError
                try:
                    process.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    continue
            if process.returncode:
                raise ValueError("Video encoding failed")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def _video_duration(stream, container):
    # Prefer the track's end tag over a duration inferred from the whole container.
    end = stream.get("tags", {}).get("DURATION")
    if end:
        h, m, s = end.split(":")
        return int(h) * 3600 + int(m) * 60 + float(s) - float(stream.get("start_time", 0))
    if "duration" in stream:
        return float(stream["duration"])
    return float(container["duration"])


def _verify(output, meta, size, count, has_audio, limits, fmt):
    # A partial file can still have a valid header. Count the muxed packets
    # since WebM and Matroska often omit the frame count from their headers.
    options = video._WEBM_PROBE_OPTIONS if fmt == "webm" else ()
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-protocol_whitelist", "file", *options, "-count_packets", "-show_entries",
         "stream=codec_name,width,height,nb_read_packets,duration,start_time:stream_tags=DURATION:format=duration",
         "-of", "json", str(output)],
        capture_output=True, check=True, timeout=10,
    )
    info = json.loads(probe.stdout)
    streams = info["streams"]
    picture = streams[0]
    width, height = picture["width"], picture["height"]
    duration = _video_duration(picture, info["format"])
    codecs = ["vp9", "opus"] if fmt == "webm" else ["h264", "aac"]
    if (
        probe.stderr or [s["codec_name"] for s in streams] != (codecs if has_audio else codecs[:1])
        or sorted((width, height), reverse=True) != list(size)
        or int(picture["nb_read_packets"]) != count
        or not 0 < duration <= limits.max_video_seconds
        or not math.isclose(duration, meta.duration_s, abs_tol=max(0.1, 1 / meta.fps))
        or not 0 < float(info["format"]["duration"]) <= limits.max_video_seconds + 0.1
        or (has_audio and int(streams[1]["nb_read_packets"]) < 1)
    ):
        raise ValueError("Video output did not match the source")
    data = output.read_bytes()
    mime = VIDEO_MIME_TYPES[fmt]
    if detect_type(data) != mime:
        raise ValueError("Unexpected video container")
    return DownscaledVideo(width, height, duration, has_audio, data, mime)


def transcode(data, meta, size, cancelled, limits):
    """Inspect all source frames within a bounded budget, then encode once."""
    if not (0 < meta.duration_s <= limits.max_video_seconds and 0 < meta.frame_count <= _MAX_FRAMES
            and 0 < meta.fps <= limits.max_video_fps) or video._check_metadata_bounds(meta):
        return None, "source_limit"
    try:
        with TemporaryDirectory(prefix="notsosafety-") as directory:
            source = Path(directory) / "upload"
            mime = detect_type(data)
            fmt = limits.video_format
            if fmt == "passthrough":
                fmt = VIDEO_EXTENSIONS.get(mime, "mp4")
            output = Path(directory) / f"resized.{fmt}"
            source.write_bytes(data)
            scan = video._probe_frame_count_and_stream(
                str(source), meta, timeout_s=20, full_scan=True, max_frames=_MAX_FRAMES,
                webm=mime == "video/webm",
            )
            if scan["timeout"] or scan["stream_changed"] or not scan["seen_frames"]:
                return None, "stream_validation_failed"
            if cancelled is not None and cancelled.is_set():
                raise CancelledError
            has_audio = _has_audio(str(source))
            # Reserve room for the container and the audio track. The
            # encoder's rate control is approximate, so enforce the final size.
            budget = limits.max_video_bytes
            rate = int(budget * 8 * 0.9 / meta.duration_s / 1000) - (128 if has_audio else 0)
            if rate <= 0:
                return None, "byte_limit_exceeded"
            source_rate = round(scan["video_bytes"] * 8 / meta.duration_s / 1000)
            options = _encoding_options(fmt, limits.video_quality, min(rate, 50_000), source_rate)
            _encode(source, output, size, cancelled, budget, options)
            if output.stat().st_size > budget:
                return None, "byte_limit_exceeded"
            return _verify(output, meta, size, scan["seen_frames"], has_audio, limits, fmt), None
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, TypeError, OverflowError):
        return None, "video_encoding_failed"
