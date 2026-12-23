"""Adaptive full-duration video frame sampler and deterministic CPU video hazard detectors.

Provides zero-GPU-VRAM safety checks and sampling for images, animated GIF/WebP/APNG, and video
containers (MP4, WebM, MOV, MKV, etc.):
  - `hazard/client_crasher`: empty/corrupt payloads, extreme dimensions/aspect, header bombs,
    and mid-stream resolution/pixel-format changes.
  - `hazard/oversized_image`: a still above the delivery pixel limit that fits the decoder limits.
  - `hazard/flashing_epilepsy`: ITU-R BT.1702 / WCAG 2.3.1 luminance and saturated-red
    transition tracking on an 8x6 tile grid (> 3.0 flashes/sec over >= 25% of frame area).
  - `sample_video_frames`: `fast` / `balanced` / `thorough` presets with guaranteed frame-0
    and last-frame endpoints (even on < 2s loops), full-duration baseline spacing, and
    time-bucketed scene-cut spike allocation so fast-cut long videos never lose tail coverage.
"""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from io import BytesIO
import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Iterator

import numpy as np
from PIL import Image, ImageOps, ImageSequence

FLASHING_HAZARD_LABEL = "hazard/flashing_epilepsy"
CRASHER_HAZARD_LABEL = "hazard/client_crasher"
OVERSIZED_IMAGE_HAZARD_LABEL = "hazard/oversized_image"

SAMPLING_PRESETS: dict[str, dict[str, float | int | None]] = {
    "fast": {"fps": 0.5, "min_frames": 8, "max_frames": 24, "scene_threshold": None},
    "balanced": {"fps": 1.0, "min_frames": 16, "max_frames": 120, "scene_threshold": 0.20},
    "thorough": {"fps": 2.0, "min_frames": 16, "max_frames": 600, "scene_threshold": 0.15},
}

VALID_DECODE_MODES = ("auto", "cuda", "cpu")
_NVDEC_CONCURRENCY = max(1, int(os.getenv("NOTSOSAFETY_NVDEC_CONCURRENCY", "2")))
_NVDEC_SEMAPHORE = threading.BoundedSemaphore(_NVDEC_CONCURRENCY)
_NVDEC_PROBE_LOCK = threading.Lock()
_NVDEC_AVAILABLE: bool | None = None
_DEFAULT_SENTINEL = object()

DEFAULT_MAX_FRAMES_CAP = 1200
DEFAULT_FLASH_SECONDS = 120.0
MAX_DIMENSION = 16384
MAX_PIXELS = 67_108_864
MAX_DELIVERY_PIXELS = 36_000_000
OVERSIZED_IMAGE_MAX_SIDE = 4096
# Some decoders load the full canvas before resizing. Keep simultaneous
# oversized decodes from multiplying that memory cost across a batch.
_OVERSIZED_IMAGE_LOCK = threading.Lock()
MAX_ASPECT_RATIO = 32.0
MAX_HEADER_DURATION_S = 86_400.0
MAX_HEADER_FRAMES = 1_000_000
MAX_HEADER_FPS = 1000.0

_FLASH_GRID_W = 8
_FLASH_GRID_H = 6
_FLASH_AREA_FRACTION = 0.25
_FLASH_LUM_DELTA = 0.10
_FLASH_LUM_DARK_CAP = 0.80
_FLASH_RED_DELTA = 20.0
_FLASH_RED_RATIO = 0.80
_FLASH_RED_MIN_R = 0.20
_FLASH_MAX_PER_SEC = 3.0

_IMAGE_FORMATS = {"GIF", "WEBP", "PNG", "JPEG", "MPO", "BMP", "TIFF", "AVIF"}

# Precomputed sRGB [0..255] -> linear RGB [0..1] lookup table for fast per-frame luminance.
_SRGB_NORM = np.arange(256, dtype=np.float32) / 255.0
_SRGB_TO_LINEAR_LUT = np.where(
    _SRGB_NORM <= 0.04045,
    _SRGB_NORM / 12.92,
    ((_SRGB_NORM + 0.055) / 1.055) ** 2.4,
).astype(np.float32)


@dataclass(frozen=True)
class VideoMetadata:
    width: int
    height: int
    duration_s: float
    frame_count: int
    fps: float
    codec: str
    pix_fmt: str
    is_animated_image: bool

    @property
    def is_still(self) -> bool:
        return not self.is_animated_image and self.frame_count == 1 and self.codec.upper() in _IMAGE_FORMATS


@dataclass(frozen=True)
class CrasherReport:
    triggered: bool
    reasons: tuple[str, ...]
    metadata: VideoMetadata | None

    @property
    def oversized_image(self) -> bool:
        """A size-only finding in the probed header, subject to successful pixel decoding."""
        meta = self.metadata
        return (
            not self.triggered and meta is not None and meta.is_still
            and meta.width * meta.height > MAX_DELIVERY_PIXELS
        )


@dataclass(frozen=True)
class FlashingReport:
    triggered: bool
    max_flashes_per_sec: float
    max_red_flashes_per_sec: float
    worst_window_start_s: float
    affected_area_fraction: float
    analyzed_duration_s: float


@dataclass(frozen=True)
class SampledFrame:
    index: int
    timestamp_s: float
    image: Image.Image
    reason: str
    jpeg_options: dict | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class VideoSampleResult:
    frames: tuple[SampledFrame, ...]
    metadata: VideoMetadata | None
    hazards: tuple[str, ...]
    crasher: CrasherReport
    flashing: FlashingReport | None
    elapsed_ms: float
    decode_backend: str = "cpu"


def resolve_decode_mode(decode: str | None = None) -> str:
    """Resolve `auto | cuda | cpu` from explicit arg or `NOTSOSAFETY_VIDEO_DECODE` env var."""
    raw = os.getenv("NOTSOSAFETY_VIDEO_DECODE", "auto") if decode is None else decode
    mode = str(raw).strip().lower()
    if mode not in VALID_DECODE_MODES:
        raise ValueError(f"Unknown decode mode: {mode!r} (expected one of {VALID_DECODE_MODES})")
    return mode


def is_nvdec_available() -> bool:
    """Lazily check whether PyTorch CUDA + PyNvVideoCodec (NVDEC) are importable and usable."""
    global _NVDEC_AVAILABLE
    if _NVDEC_AVAILABLE is not None:
        return _NVDEC_AVAILABLE
    with _NVDEC_PROBE_LOCK:
        if _NVDEC_AVAILABLE is not None:
            return _NVDEC_AVAILABLE
        try:
            import PyNvVideoCodec  # noqa: F401
            import torch

            _NVDEC_AVAILABLE = bool(torch.cuda.is_available())
        except Exception:
            _NVDEC_AVAILABLE = False
        return _NVDEC_AVAILABLE


def _get_shared_cuda_handles() -> tuple[int, int]:
    """Bind PyTorch's primary CUDA context to this thread and return `(cu_ctx, cu_stream)`."""
    import ctypes
    import torch

    torch.cuda.set_device(0)
    _ = torch.empty(0, device="cuda")
    libcuda = ctypes.CDLL("libcuda.so.1")
    cu_ctx = ctypes.c_void_p()
    rc = libcuda.cuCtxGetCurrent(ctypes.byref(cu_ctx))
    if rc != 0 or not cu_ctx.value:
        raise RuntimeError(f"cuCtxGetCurrent failed (rc={rc})")
    cu_stream = int(torch.cuda.current_stream().cuda_stream)
    return int(cu_ctx.value), cu_stream


def _gpu_resize_chw_to_hwc_u8(
    t_gpu: object,
    out_h: int,
    out_w: int,
    *,
    pre_stride: bool = False,
) -> np.ndarray:
    """Downscale a CHW uint8 GPU tensor to HWC uint8 numpy without full-res float32 allocation."""
    import torch
    import torch.nn.functional as F

    _, h, w = t_gpu.shape  # type: ignore[attr-defined]
    if h == out_h and w == out_w:
        return t_gpu.permute(1, 2, 0).contiguous().cpu().numpy()  # type: ignore[attr-defined]
    src = t_gpu
    if pre_stride:
        sy = max(1, h // max(1, out_h * 2))
        sx = max(1, w // max(1, out_w * 2))
        if sy > 1 or sx > 1:
            src = t_gpu[:, ::sy, ::sx]  # type: ignore[index]
    resized = F.interpolate(
        src.unsqueeze(0).to(torch.float16),  # type: ignore[attr-defined]
        size=(out_h, out_w),
        mode="bilinear",
        align_corners=False,
    )
    return resized.squeeze(0).to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()


def _gpu_thumb_chw_u8(t_gpu: object, th: int, tw: int) -> object:
    """Pre-stride a CHW uint8 GPU frame and resize on GPU to tiny [3, th, tw] uint8 (<0.2 MiB temp)."""
    import torch
    import torch.nn.functional as F

    _, h, w = t_gpu.shape  # type: ignore[attr-defined]
    sy = max(1, h // max(1, th * 2))
    sx = max(1, w // max(1, tw * 2))
    sub = t_gpu[:, ::sy, ::sx].unsqueeze(0).to(torch.float16)  # type: ignore[index]
    return F.interpolate(sub, size=(th, tw), mode="bilinear", align_corners=False).squeeze(0).to(torch.uint8)


def _gpu_fit_max_side_hwc_u8(t_gpu: object, max_side: int) -> np.ndarray:
    """Downscale one CHW uint8 GPU tensor so longest side <= max_side (single-frame float16)."""
    _, h, w = t_gpu.shape  # type: ignore[attr-defined]
    if max(h, w) <= max_side:
        return t_gpu.permute(1, 2, 0).contiguous().cpu().numpy()  # type: ignore[attr-defined]
    scale = max_side / float(max(h, w))
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    return _gpu_resize_chw_to_hwc_u8(t_gpu, nh, nw, pre_stride=False)


def _nearest_index(timestamps: Sequence[float], target_s: float) -> int:
    if not timestamps:
        return 0
    best_i = 0
    best_d = abs(timestamps[0] - target_s)
    for i in range(1, len(timestamps)):
        d = abs(timestamps[i] - target_s)
        if d < best_d:
            best_d = d
            best_i = i
    return best_i


def _scan_and_extract_nvdec(
    path: str,
    meta: VideoMetadata,
    *,
    mode: str = "balanced",
    fps: float | None = None,
    min_frames: int | None = None,
    max_frames: int | None = None,
    scene_threshold: object = _DEFAULT_SENTINEL,
    max_frames_cap: int = DEFAULT_MAX_FRAMES_CAP,
    max_side: int = 1280,
    scan_fps: float = 24.0,
    max_scan_seconds: float = DEFAULT_FLASH_SECONDS,
    thumb_w: int = 160,
    thumb_h: int = 90,
    need_flashing: bool = True,
    need_scenes: bool = False,
    extract_frames: bool = True,
    timeout_s: float = 30.0,
) -> tuple[FlashingReport | None, list[SampledFrame]]:
    """Decode, analyze flashing/scenes, and sample frames in-process on NVDEC sharing PyTorch's CUDA context."""
    import PyNvVideoCodec as nvvc
    import torch

    tw = max(_FLASH_GRID_W, (thumb_w // _FLASH_GRID_W) * _FLASH_GRID_W)
    th = max(_FLASH_GRID_H, (thumb_h // _FLASH_GRID_H) * _FLASH_GRID_H)
    deadline = time.monotonic() + max(5.0, float(timeout_s))
    end_pad = (1.0 / meta.fps) if meta.fps > 0.0 else 0.05

    with _NVDEC_SEMAPHORE:
        cu_ctx, _ = _get_shared_cuda_handles()
        nv_stream = torch.cuda.Stream()
        cu_stream = int(nv_stream.cuda_stream)
        dmx = None
        dec = None
        sd = None
        flashing: FlashingReport | None = None
        out_frames: list[SampledFrame] = []
        try:
            native_fps = meta.fps if meta.fps > 0.0 else 24.0
            cand_times: list[float] = []
            scene_scores: list[float] = []
            all_timestamps: list[float] = []
            duration_s = meta.duration_s
            total_seen = 0

            options = dict(
                mode=mode, fps=fps, min_frames=min_frames, max_frames=max_frames,
                scene_threshold=scene_threshold, max_frames_cap=max_frames_cap,
            )
            saved: dict[int, np.ndarray] = {}
            saved_bytes = 0
            if need_flashing or need_scenes:
                # The baseline is fixed before the first packet. Keep both
                # neighbours of a fractional target until nearest-index ties
                # can be resolved against actual frame timestamps.
                baseline = {0}
                if extract_frames:
                    for t, _ in select_adaptive_timestamps(duration_s, end_pad_s=end_pad, **options):
                        baseline.update((math.floor(t * native_fps), math.ceil(t * native_fps)))
                _, _, _, threshold = resolve_sampling_config(**options)

                def keep(index: int, pixels: object) -> None:
                    nonlocal saved_bytes
                    if index in saved:
                        return
                    with torch.cuda.stream(nv_stream):
                        arr = _gpu_fit_max_side_hwc_u8(pixels, max_side)
                    saved_bytes += arr.nbytes
                    if saved_bytes > 512 << 20:
                        raise RuntimeError("NVDEC candidate storage limit")
                    saved[index] = arr

                eff_flash_fps = max(1.0, min(native_fps, scan_fps))
                flash_step = 1.0 / eff_flash_fps
                cover_full = need_scenes and (duration_s <= max_scan_seconds)
                scene_fps = min(4.0, max(2.0, 2400.0 / max(1.0, duration_s))) if (need_scenes and not cover_full) else eff_flash_fps
                scene_step = 1.0 / max(1.0, scene_fps)
                lum_acc = _FlashAccumulator(_FLASH_LUM_DELTA, dark_cap=_FLASH_LUM_DARK_CAP)
                red_acc = _FlashAccumulator(_FLASH_RED_DELTA, dark_cap=None)
                prev_thumb: np.ndarray | None = None
                next_flash_t = 0.0
                next_scene_t = 0.0
                last_flash_t = 0.0
                pending_thumbs: list[tuple[float, bool, bool, object, int, Any]] = []
                pending_bytes = 0

                def _flush_thumbs() -> None:
                    nonlocal prev_thumb, last_flash_t, pending_bytes
                    if not pending_thumbs:
                        return
                    with torch.cuda.stream(nv_stream):
                        stacked = torch.stack([item[3] for item in pending_thumbs], dim=0)  # type: ignore[arg-type]
                        host = stacked.permute(0, 2, 3, 1).contiguous().cpu().numpy()
                    for (ts_i, do_fl, do_sc, _, idx, pixels), arr in zip(pending_thumbs, host, strict=True):
                        if do_fl:
                            last_flash_t = ts_i
                            lum, red = _tile_flash_stats(arr)
                            lum_acc.update(lum, ts_i)
                            red_acc.update(red, ts_i)
                        if do_sc:
                            if prev_thumb is None:
                                diff = 0.0
                            else:
                                diff = float(np.mean(np.abs(arr.astype(np.int16) - prev_thumb.astype(np.int16)))) / 255.0
                            if pixels is not None and threshold is not None and diff >= threshold * 0.55:
                                keep(idx, pixels)
                            cand_times.append(ts_i)
                            scene_scores.append(diff)
                            prev_thumb = arr
                    pending_thumbs.clear()
                    pending_bytes = 0

                dmx = nvvc.CreateDemuxer(filename=path)
                dec = nvvc.CreateDecoder(
                    gpuid=0,
                    codec=dmx.GetNvCodecId(),
                    cudacontext=cu_ctx,
                    cudastream=cu_stream,
                    usedevicememory=True,
                    outputColorType=nvvc.OutputColorType.RGBP,
                )
                for pkt in dmx:
                    if time.monotonic() > deadline:
                        raise TimeoutError("NVDEC decode timed out")
                    for frame in dec.Decode(pkt):
                        with torch.cuda.stream(nv_stream):
                            t_gpu = torch.from_dlpack(frame)
                        if extract_frames and (total_seen in baseline or duration_s <= 0):
                            keep(total_seen, t_gpu)
                        ts = total_seen / native_fps
                        all_timestamps.append(ts)
                        do_flash = need_flashing and ts <= max_scan_seconds + 1e-6 and ts + 1e-6 >= next_flash_t
                        do_scene = need_scenes and (
                            (cover_full and ts + 1e-6 >= next_flash_t)
                            or ((not cover_full) and ts + 1e-6 >= next_scene_t)
                        )
                        if do_flash:
                            next_flash_t = ts + flash_step
                        if do_scene and not cover_full:
                            next_scene_t = ts + scene_step
                        if do_flash or do_scene:
                            with torch.cuda.stream(nv_stream):
                                thumb_t = _gpu_thumb_chw_u8(t_gpu, th, tw)
                                pixels = None
                                if extract_frames and do_scene and threshold is not None and total_seen not in saved:
                                    # NVDEC may recycle the surface on the next packet.
                                    pixels = t_gpu.clone()
                                    pending_bytes += pixels.numel()
                            pending_thumbs.append((ts, do_flash, do_scene, thumb_t, total_seen, pixels))
                            if len(pending_thumbs) >= 64 or pending_bytes >= 32 << 20:
                                _flush_thumbs()
                        total_seen += 1
                _flush_thumbs()
                if extract_frames and total_seen:
                    keep(total_seen - 1, t_gpu)
                del dec, dmx
                dec = None
                dmx = None

                if total_seen == 0:
                    raise RuntimeError("NVDEC decoded 0 frames")
                if duration_s <= 0.0 and all_timestamps:
                    duration_s = all_timestamps[-1]
                if need_flashing:
                    lum_fps, lum_start, lum_area = lum_acc.summarize()
                    red_fps, red_start, red_area = red_acc.summarize()
                    triggered = (lum_fps > _FLASH_MAX_PER_SEC) or (red_fps > _FLASH_MAX_PER_SEC)
                    worst_start = lum_start if lum_fps >= red_fps else red_start
                    flashing = FlashingReport(
                        triggered=triggered,
                        max_flashes_per_sec=float(lum_fps),
                        max_red_flashes_per_sec=float(red_fps),
                        worst_window_start_s=float(worst_start),
                        affected_area_fraction=float(max(lum_area, red_area)),
                        analyzed_duration_s=float(last_flash_t),
                    )
                if not extract_frames:
                    return flashing, []

                picks = select_adaptive_timestamps(
                    duration_s, end_pad_s=end_pad, candidate_times=cand_times,
                    scene_scores=scene_scores, **options,
                )
                sd_frames = total_seen
            else:
                if not extract_frames:
                    return None, []
                # No scene or flashing scan. This is the only decoder for this path.
                picks = select_adaptive_timestamps(duration_s, end_pad_s=end_pad, **options)
                sd = nvvc.SimpleDecoder(
                    path, use_device_memory=True, output_color_type=nvvc.OutputColorType.RGBP,
                    cuda_context=cu_ctx, cuda_stream=cu_stream,
                )
                sd_meta = sd.get_stream_metadata()
                sd_frames = int(sd_meta.num_frames or meta.frame_count)
                sd_fps = float(sd_meta.average_fps or native_fps)
                if sd_frames <= 0:
                    raise RuntimeError("SimpleDecoder reported 0 frames")

            # Deduplicate by index, preferring endpoints over other picks.
            by_fidx: dict[int, tuple[float, str]] = {}
            for target_t, reason in picks:
                if all_timestamps:
                    fidx = min(sd_frames - 1, max(0, _nearest_index(all_timestamps, target_t)))
                else:
                    fidx = min(sd_frames - 1, max(0, int(round(target_t * sd_fps))))
                prev = by_fidx.get(fidx)
                if prev is None or (reason == "endpoint" and prev[1] != "endpoint"):
                    by_fidx[fidx] = (float(target_t), reason)
            # Guarantee frame 0 and last frame endpoints survive rounding on short clips.
            if 0 not in by_fidx:
                by_fidx[0] = (0.0, "endpoint")
            if sd_frames - 1 not in by_fidx and picks:
                by_fidx[sd_frames - 1] = (float(duration_s), "endpoint")
            pick_items: list[tuple[int, float, str]] = [
                (fidx, t_val, rsn) for fidx, (t_val, rsn) in sorted(by_fidx.items())
            ]

            if sd is None:
                for idx, target_t, reason in pick_items:
                    if time.monotonic() > deadline:
                        raise TimeoutError("NVDEC frame selection timed out")
                    if idx not in saved:
                        raise RuntimeError("NVDEC timeline does not match retained frames")
                    out_frames.append(SampledFrame(len(out_frames), target_t, Image.fromarray(saved[idx]), reason))
                return flashing, out_frames

            for start in range(0, len(pick_items), 16):
                if time.monotonic() > deadline:
                    raise TimeoutError("NVDEC seek extraction timed out")
                chunk = pick_items[start : start + 16]
                batch = sd.get_batch_frames_by_index([it[0] for it in chunk])
                with torch.cuda.stream(nv_stream):
                    for (_, target_t, reason), fr in zip(chunk, batch, strict=True):
                        t_gpu = torch.from_dlpack(fr)
                        nv_stream.synchronize()
                        arr_hwc = _gpu_fit_max_side_hwc_u8(t_gpu, max_side)
                        out_frames.append(
                            SampledFrame(
                                index=len(out_frames),
                                timestamp_s=target_t,
                                image=Image.fromarray(arr_hwc),
                                reason=reason,
                            )
                        )
            return flashing, out_frames
        finally:
            if sd is not None:
                del sd
            if dec is not None:
                del dec
            if dmx is not None:
                del dmx
            nv_stream = None


def _guess_ext(data: bytes) -> str:
    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return ".gif"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return ".webp"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return ".webm"
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return ".mp4"
    return ".bin"


@contextmanager
def _materialize_source(
    source: str | os.PathLike[str] | bytes | BytesIO,
) -> Iterator[tuple[str | BytesIO, bool]]:
    """Yield (path, is_empty). Bytes are written to a temp file cleaned up on exit."""
    if isinstance(source, BytesIO):
        yield source, source.getbuffer().nbytes == 0
        return
    if isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
        if not raw:
            yield "", True
            return
        ext = _guess_ext(raw)
        fd, tmp_path = tempfile.mkstemp(prefix="nss_vid_", suffix=ext)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
            yield tmp_path, False
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        return
    path = os.fspath(source)
    if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
        yield path, True
        return
    yield path, False


def _parse_ratio(value: str | float | int | None) -> float:
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else 0.0
    text = str(value).strip()
    if not text or text in ("N/A", "0/0"):
        return 0.0
    if "/" in text:
        num_s, den_s = text.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
        except ValueError:
            return 0.0
        if den == 0 or not math.isfinite(num) or not math.isfinite(den):
            return 0.0
        return num / den
    try:
        val = float(text)
    except ValueError:
        return 0.0
    return val if math.isfinite(val) else 0.0


def _parse_int(value: str | float | int | None) -> int:
    if value is None:
        return 0
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return int(value) if math.isfinite(float(value)) else 0
    text = str(value).strip()
    if not text or text == "N/A":
        return 0
    try:
        return int(float(text))
    except ValueError:
        return 0


def _check_metadata_bounds(meta: VideoMetadata) -> list[str]:
    reasons: list[str] = []
    if meta.width <= 0 or meta.height <= 0:
        reasons.append("extreme_dimensions")
    else:
        pixel_limit = MAX_PIXELS if meta.is_still else min(MAX_PIXELS, MAX_DELIVERY_PIXELS)
        if max(meta.width, meta.height) > MAX_DIMENSION or meta.width * meta.height > pixel_limit:
            reasons.append("extreme_dimensions")
        if max(meta.width, meta.height) / max(1, min(meta.width, meta.height)) > MAX_ASPECT_RATIO:
            reasons.append("extreme_aspect_ratio")
    if (
        not math.isfinite(meta.duration_s)
        or meta.duration_s < 0.0
        or meta.duration_s > MAX_HEADER_DURATION_S
        or meta.frame_count < 0
        or meta.frame_count > MAX_HEADER_FRAMES
        or not math.isfinite(meta.fps)
        or meta.fps < 0.0
        or meta.fps > MAX_HEADER_FPS
    ):
        reasons.append("header_bomb")
    if meta.frame_count == 0 and meta.duration_s <= 0.0:
        reasons.append("corrupt_or_undecodable")
    return reasons


def _probe_pil_image(path: str | BytesIO, timeout_s: float = 15.0) -> tuple[VideoMetadata | None, list[str], bool]:
    """Try inspecting path as a static or animated PIL image.

    Returns (metadata, crasher_reasons, handled). handled=False means try video container probing.
    """
    deadline = time.monotonic() + timeout_s
    try:
        with Image.open(path) as im:
            fmt = (im.format or "").upper()
            if fmt not in _IMAGE_FORMATS:
                return None, [], False
            w, h = im.size
            header = VideoMetadata(w, h, 0.0, 1, 0.0, fmt.lower(), im.mode, False)
            if reasons := _check_metadata_bounds(header):
                return header, reasons, True
            n_frames = int(getattr(im, "n_frames", 1) or 1)
            is_anim = bool(getattr(im, "is_animated", False)) or n_frames > 1
            if is_anim and w * h > MAX_DELIVERY_PIXELS:
                # Reject the canvas before walking the animation for timing.
                meta = VideoMetadata(w, h, 0.0, n_frames, 0.0, fmt.lower(), im.mode, True)
                return meta, _check_metadata_bounds(meta), True
            if n_frames > MAX_HEADER_FRAMES:
                meta = VideoMetadata(w, h, 0.0, n_frames, 0.0, fmt.lower(), im.mode, is_anim)
                return meta, ["header_bomb"], True
            duration_s = 0.0
            fps = 0.0
            if is_anim:
                total_ms = 0.0
                for idx, frame in enumerate(ImageSequence.Iterator(im)):
                    if idx >= MAX_HEADER_FRAMES or time.monotonic() > deadline:
                        meta = VideoMetadata(w, h, total_ms / 1000.0, idx + 1, 0.0, fmt.lower(), im.mode, True)
                        return meta, ["header_bomb"], True
                    if fmt == "WEBP":
                        # Pillow publishes WebP timestamps only after decoding.
                        frame.load()
                    if idx == 0 and frame.info.get("default_image"):
                        continue  # An APNG poster is outside the playback timeline.
                    d_ms = frame.info.get("duration", 100)
                    try:
                        d_val = float(d_ms)
                    except (TypeError, ValueError):
                        d_val = 100.0
                    if not math.isfinite(d_val) or d_val < 0.0:
                        d_val = 100.0
                    if d_val == 0.0:
                        d_val = 100.0
                    total_ms += d_val
                duration_s = total_ms / 1000.0
                fps = (n_frames / duration_s) if duration_s > 0.0 else 0.0
            meta = VideoMetadata(
                width=int(w),
                height=int(h),
                duration_s=float(duration_s),
                frame_count=max(1, n_frames),
                fps=float(fps),
                codec=fmt.lower(),
                pix_fmt=str(im.mode),
                is_animated_image=is_anim,
            )
            return meta, _check_metadata_bounds(meta), True
    except Image.DecompressionBombError:
        return VideoMetadata(0, 0, 0.0, 0, 0.0, "image", "", False), ["extreme_dimensions"], True
    except Exception:
        return None, [], False


def _probe_ffprobe(path: str, timeout_s: float) -> tuple[VideoMetadata | None, list[str]]:
    cmd = [
        "ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,codec_name,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames,duration",
        "-show_entries", "format=duration,format_name",
        "-of", "json", path,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return None, ["header_bomb"]
    except Exception:
        return None, ["corrupt_or_undecodable"]
    if proc.returncode != 0:
        return None, ["corrupt_or_undecodable"]
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return None, ["corrupt_or_undecodable"]
    streams = data.get("streams") or []
    if not streams:
        return None, ["corrupt_or_undecodable"]
    st = streams[0]
    fmt = data.get("format") or {}
    w = _parse_int(st.get("width"))
    h = _parse_int(st.get("height"))
    codec = str(st.get("codec_name") or "")
    pix_fmt = str(st.get("pix_fmt") or "")
    fps = _parse_ratio(st.get("avg_frame_rate")) or _parse_ratio(st.get("r_frame_rate"))
    dur_raw = st.get("duration") if st.get("duration") not in (None, "N/A") else fmt.get("duration")
    duration_s = _parse_ratio(dur_raw)
    nb_frames = _parse_int(st.get("nb_frames"))
    if nb_frames <= 0 and duration_s > 0.0 and fps > 0.0:
        nb_frames = max(1, int(round(duration_s * fps)))
    if duration_s <= 0.0 and nb_frames > 0 and fps > 0.0:
        duration_s = nb_frames / fps
    # Some containers omit duration and nb_frames; check single decode before calling corrupt.
    is_anim = codec in ("gif", "webp", "apng") or "gif" in str(fmt.get("format_name") or "")
    meta = VideoMetadata(
        width=w,
        height=h,
        duration_s=float(duration_s),
        frame_count=int(nb_frames),
        fps=float(fps),
        codec=codec,
        pix_fmt=pix_fmt,
        is_animated_image=is_anim,
    )
    reasons = _check_metadata_bounds(meta)
    if reasons == ["corrupt_or_undecodable"] and w > 0 and h > 0:
        # Matroska/WebM can omit header duration/nb_frames while remaining decodable.
        chk = _probe_frame_count_and_stream(path, meta, timeout_s=timeout_s, full_scan=True)
        if chk["seen_frames"] > 0:
            reasons = [r for r in reasons if r != "corrupt_or_undecodable"]
            meta = VideoMetadata(
                width=meta.width,
                height=meta.height,
                duration_s=float(chk["max_pts"] or meta.duration_s),
                frame_count=int(chk["seen_frames"]),
                fps=meta.fps or (chk["seen_frames"] / chk["max_pts"] if chk["max_pts"] > 0 else 0.0),
                codec=meta.codec,
                pix_fmt=meta.pix_fmt,
                is_animated_image=meta.is_animated_image,
            )
            if chk["stream_changed"]:
                reasons.append("mid_stream_stream_change")
            return meta, list(dict.fromkeys(reasons))
    return meta, list(dict.fromkeys(reasons))


# WebM supplies packet boundaries. FFmpeg 8.0's extra Opus parser reports
# a spurious packet error at EOF. Keep decoding and checking the video frames.
_WEBM_PROBE_OPTIONS = ("-fflags", "+noparse+nofillin")


def _probe_frame_count_and_stream(
    path: str,
    meta: VideoMetadata,
    *,
    timeout_s: float,
    full_scan: bool = False,
    max_frames: int | None = None,
    webm: bool = False,
) -> dict:
    entries = "frame=width,height,pix_fmt,best_effort_timestamp_time"
    if max_frames is not None:
        # Measure only compressed video bytes during the bounded scan for a copy.
        entries += ",pkt_size"
    cmd = [
        "ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe", "-select_streams", "v:0",
        "-show_entries", entries,
    ]
    if webm:
        cmd.extend(_WEBM_PROBE_OPTIONS)
    if max_frames is not None:
        cmd.extend(["-threads", "2", "-max_pixels", str(MAX_DELIVERY_PIXELS),
                    "-read_intervals", f"%+#{max_frames + 1}"])
    elif not full_scan and meta.duration_s > 20.0:
        cmd.extend(["-read_intervals", "%+#40,50%+#25,95%+#25"])
    cmd.extend(["-of", "json", path])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return {"seen_frames": 0, "stream_changed": False, "max_pts": 0.0, "timeout": True}
    except Exception:
        return {"seen_frames": 0, "stream_changed": False, "max_pts": 0.0, "timeout": False}
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return {"seen_frames": 0, "stream_changed": True, "max_pts": 0.0, "timeout": False}
    frames = data.get("frames") or []
    seen_specs: set[tuple[int, int, str]] = set()
    invalid = False
    max_pts = 0.0
    for fr in frames:
        fw = fr.get("width")
        fh = fr.get("height")
        pf = str(fr.get("pix_fmt") or "")
        if fw is None or fh is None or _parse_int(fw) <= 0 or _parse_int(fh) <= 0:
            invalid = True
        else:
            seen_specs.add((_parse_int(fw), _parse_int(fh), pf))
        pts = _parse_ratio(fr.get("best_effort_timestamp_time"))
        if pts > max_pts:
            max_pts = pts
    stream_changed = invalid or len(seen_specs) > 1
    if max_frames is not None and (proc.returncode or proc.stderr or len(frames) > max_frames):
        stream_changed = True
    if not stream_changed and seen_specs and meta.width > 0 and meta.height > 0:
        only_w, only_h, only_pf = next(iter(seen_specs))
        if (only_w, only_h) != (meta.width, meta.height):
            stream_changed = True
        elif meta.pix_fmt and only_pf and only_pf != meta.pix_fmt:
            stream_changed = True
    return {
        "seen_frames": len(frames),
        "video_bytes": sum(_parse_int(fr.get("pkt_size")) for fr in frames) if max_frames is not None else 0,
        "stream_changed": stream_changed,
        "max_pts": max_pts,
        "timeout": False,
    }


def _probe_nvdec(path: str) -> tuple[VideoMetadata | None, list[str]]:
    import PyNvVideoCodec as nvvc

    sd = None
    try:
        cu_ctx, _ = _get_shared_cuda_handles()
        sd = nvvc.SimpleDecoder(path, use_device_memory=True, cuda_context=cu_ctx)
        m = sd.get_stream_metadata()
        w = int(m.width or 0)
        h = int(m.height or 0)
        fps = float(m.average_fps or 0.0)
        n_frames = int(m.num_frames or 0)
        duration_s = float(m.duration or ((n_frames / fps) if (n_frames > 0 and fps > 0.0) else 0.0))
        codec = str(getattr(m, "codec_name", "") or "")
        meta = VideoMetadata(w, h, duration_s, max(0, n_frames), fps, codec, "", False)
        return meta, _check_metadata_bounds(meta)
    except Exception:
        return None, ["corrupt_or_undecodable"]
    finally:
        if sd is not None:
            del sd


def _probe_cv2(path: str) -> tuple[VideoMetadata | None, list[str]]:
    try:
        import cv2
    except ImportError:
        if is_nvdec_available():
            return _probe_nvdec(path)
        return None, ["corrupt_or_undecodable"]

    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return None, ["corrupt_or_undecodable"]
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_s = (n_frames / fps) if (n_frames > 0 and fps > 0.0) else 0.0
        meta = VideoMetadata(w, h, duration_s, max(0, n_frames), fps, "", "", False)
        return meta, _check_metadata_bounds(meta)
    finally:
        cap.release()


def _detect_client_crasher_path(
    path: str | BytesIO, is_empty: bool, timeout_s: float, *, inspect_stream: bool = True
) -> CrasherReport:
    if is_empty:
        return CrasherReport(True, ("empty_payload",), None)
    meta, reasons, handled = _probe_pil_image(path, timeout_s)
    if handled:
        uniq = tuple(dict.fromkeys(reasons))
        return CrasherReport(bool(uniq), uniq, meta)
    if isinstance(path, BytesIO):
        return CrasherReport(True, ("corrupt_or_undecodable",), None)
    has_ffprobe = shutil.which("ffprobe") is not None
    if has_ffprobe:
        meta, reasons = _probe_ffprobe(path, timeout_s=timeout_s)
        if inspect_stream and meta is not None and not reasons and not meta.is_animated_image and meta.frame_count > 1:
            chk = _probe_frame_count_and_stream(
                path, meta, timeout_s=timeout_s, full_scan=(meta.duration_s <= 20.0)
            )
            if chk["timeout"]:
                reasons.append("header_bomb")
            elif chk["stream_changed"]:
                reasons.append("mid_stream_stream_change")
            elif not chk["seen_frames"]:
                reasons.append("corrupt_or_undecodable")
    else:
        meta, reasons = _probe_cv2(path)
    uniq = tuple(dict.fromkeys(reasons))
    return CrasherReport(bool(uniq), uniq, meta)


def _load_still(path, *, oversized: bool, side: int, extract: bool, keep_encoding: bool = False) -> SampledFrame | None:
    """Validate compressed pixels and optionally return a bounded, oriented frame."""
    with _OVERSIZED_IMAGE_LOCK if oversized else nullcontext():
        with Image.open(path) as im:
            if oversized:
                side = min(side, OVERSIZED_IMAGE_MAX_SIDE)
                # JPEG can reduce during decode. Other formats may ignore draft.
                scale = side / max(im.size)
                im.draft("RGB", (max(1, int(im.width * scale)), max(1, int(im.height * scale))))
            im.load()
            if not extract:
                return None
            jpeg_options = None
            if keep_encoding and im.format == "JPEG":
                from PIL.JpegImagePlugin import get_sampling

                # A resize discards the JPEG container. Keep only the encoder
                # parameters we can reuse, never EXIF or other source metadata.
                tables = im.quantization
                if (set(tables) in ({0}, {0, 1})
                        and all(1 <= value <= 255 for table in tables.values() for value in table)):
                    jpeg_options = {"qtables": tables, "subsampling": get_sampling(im)}
            if oversized:
                im.thumbnail((side, side), Image.Resampling.BICUBIC)
            if keep_encoding and ("A" in im.getbands() or "transparency" in im.info):
                image = ImageOps.exif_transpose(im).convert("RGBA")
            else:
                image = _downscale_rgb(ImageOps.exif_transpose(im), side)
            return SampledFrame(0, 0.0, image, "endpoint", jpeg_options)


def detect_client_crasher(
    source: str | os.PathLike[str] | bytes | BytesIO,
    *,
    timeout_s: float = 15.0,
) -> CrasherReport:
    """Report hard failures separately from oversized, decodable stills."""
    with _materialize_source(source) as (path, is_empty):
        report = _detect_client_crasher_path(path, is_empty, timeout_s)
        if report.oversized_image:
            # A readable header alone cannot distinguish a large photo from a
            # truncated image. The sampler validates during its own single decode.
            try:
                _load_still(path, oversized=True, side=OVERSIZED_IMAGE_MAX_SIDE, extract=False)
            except (OSError, ValueError):
                return CrasherReport(True, ("corrupt_or_undecodable",), report.metadata)
        return report


class _FlashAccumulator:
    """ITU-R BT.1702 / WCAG 2.3.1 extremum-accumulating flash tracker on an 8x6 tile grid."""

    def __init__(self, delta_thresh: float, *, dark_cap: float | None = None) -> None:
        self.delta_thresh = float(delta_thresh)
        self.dark_cap = dark_cap
        self.ext: np.ndarray | None = None
        self.tile_dir: np.ndarray | None = None
        self.last_global_dir = 0
        self.event_times: list[float] = []
        self.max_area = 0.0

    def update(self, values: np.ndarray, ts: float) -> None:
        if self.ext is None:
            self.ext = values.copy()
            self.tile_dir = np.zeros_like(values, dtype=np.int8)
            return

        ext = self.ext
        tdir = self.tile_dir
        assert tdir is not None

        if self.dark_cap is None:
            up_mask = (tdir <= 0) & ((values - ext) >= self.delta_thresh)
            dn_mask = (tdir >= 0) & ((ext - values) >= self.delta_thresh)
        else:
            up_mask = (tdir <= 0) & ((values - ext) >= self.delta_thresh) & (ext < self.dark_cap)
            dn_mask = (tdir >= 0) & ((ext - values) >= self.delta_thresh) & (values < self.dark_cap)

        # Keep extending running extrema in the current direction for multi-frame ramps.
        rise_hold = (tdir > 0) & (values > ext)
        fall_hold = (tdir < 0) & (values < ext)
        ext[rise_hold] = values[rise_hold]
        ext[fall_hold] = values[fall_hold]

        if np.any(up_mask):
            ext[up_mask] = values[up_mask]
            tdir[up_mask] = 1
        if np.any(dn_mask):
            ext[dn_mask] = values[dn_mask]
            tdir[dn_mask] = -1

        up_frac = float(np.mean(up_mask))
        dn_frac = float(np.mean(dn_mask))
        if up_frac >= _FLASH_AREA_FRACTION and dn_frac >= _FLASH_AREA_FRACTION:
            if self.last_global_dir <= 0:
                self.event_times.append(ts)
                self.last_global_dir = 1
                self.max_area = max(self.max_area, up_frac)
            else:
                self.event_times.append(ts)
                self.last_global_dir = -1
                self.max_area = max(self.max_area, dn_frac)
        elif up_frac >= _FLASH_AREA_FRACTION and self.last_global_dir != 1:
            self.event_times.append(ts)
            self.last_global_dir = 1
            self.max_area = max(self.max_area, up_frac)
        elif dn_frac >= _FLASH_AREA_FRACTION and self.last_global_dir != -1:
            self.event_times.append(ts)
            self.last_global_dir = -1
            self.max_area = max(self.max_area, dn_frac)

    def summarize(self) -> tuple[float, float, float]:
        """Return (max_flashes_per_sec, worst_window_start_s, max_area_fraction)."""
        times = self.event_times
        if len(times) < 2:
            return 0.0, 0.0, self.max_area
        best_count = 0
        best_start = 0.0
        left = 0
        for right, t_r in enumerate(times):
            # Half-open 1.0s window: exact 3.0 Hz yields 6 transitions (3.0 flashes/sec), not 7.
            while t_r - times[left] >= 1.0 - 1e-6:
                left += 1
            count = right - left + 1
            if count > best_count:
                best_count = count
                best_start = times[left]
        return best_count / 2.0, float(best_start), float(self.max_area)


def _tile_flash_stats(frame_rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute (luminance [48], saturated_red_val [48]) on an 8x6 grid from an RGB uint8 frame."""
    h, w, _ = frame_rgb_u8.shape
    lin = _SRGB_TO_LINEAR_LUT[frame_rgb_u8]
    gh, gw = _FLASH_GRID_H, _FLASH_GRID_W
    bh, bw = h // gh, w // gw
    cropped = lin[: bh * gh, : bw * gw, :]
    tiles = cropped.reshape(gh, bh, gw, bw, 3).mean(axis=(1, 3)).reshape(gh * gw, 3)
    r, g, b = tiles[:, 0], tiles[:, 1], tiles[:, 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    red_ratio = r / (r + g + b + 1e-6)
    is_red = (red_ratio >= _FLASH_RED_RATIO) & (r >= _FLASH_RED_MIN_R)
    red_val = np.where(is_red, np.maximum(0.0, (r - g - b) * 320.0), 0.0)
    return lum, red_val


def _iter_lowres_stream(
    path: str,
    meta: VideoMetadata,
    *,
    target_fps: float,
    max_seconds: float | None,
    thumb_w: int = 160,
    thumb_h: int = 90,
    timeout_s: float = 30.0,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (timestamp_s, rgb_uint8 [thumb_h, thumb_w, 3]) from animated image or video."""
    # Ensure exact divisibility by the 8x6 flash grid.
    tw = max(_FLASH_GRID_W, (thumb_w // _FLASH_GRID_W) * _FLASH_GRID_W)
    th = max(_FLASH_GRID_H, (thumb_h // _FLASH_GRID_H) * _FLASH_GRID_H)
    if meta.is_animated_image:
        with Image.open(path) as im:
            t_cur = 0.0
            for frame in ImageSequence.Iterator(im):
                if max_seconds is not None and t_cur > max_seconds:
                    break
                rgb = frame.convert("RGB").resize((tw, th), Image.BILINEAR)
                yield t_cur, np.asarray(rgb, dtype=np.uint8)
                if frame.tell() == 0 and frame.info.get("default_image"):
                    continue
                d_ms = frame.info.get("duration", 100)
                try:
                    d_s = max(0.01, float(d_ms) / 1000.0)
                except (TypeError, ValueError):
                    d_s = 0.1
                t_cur += d_s
        return

    if shutil.which("ffmpeg") is not None:
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", path]
        if max_seconds is not None and max_seconds > 0.0:
            cmd.extend(["-t", f"{max_seconds:.3f}"])
        cmd.extend([
            "-vf", f"fps={target_fps:.4f},scale={tw}:{th}:flags=bilinear",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ])
        frame_bytes = tw * th * 3
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        # A blocked pipe read also needs a deadline, even if no frame ever arrives.
        timeout = threading.Timer(timeout_s, proc.kill)
        timeout.start()
        idx = 0
        try:
            assert proc.stdout is not None
            while True:
                buf = bytearray()
                while len(buf) < frame_bytes:
                    chunk = proc.stdout.read(frame_bytes - len(buf))
                    if not chunk:
                        break
                    buf.extend(chunk)
                if len(buf) < frame_bytes:
                    break
                arr = np.frombuffer(buf, dtype=np.uint8).reshape(th, tw, 3)
                yield idx / target_fps, arr
                idx += 1
            if proc.wait(timeout=5) or not idx:
                raise ValueError("Video thumbnail decoding failed")
        finally:
            timeout.cancel()
            timeout.join()
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)
        return

    import cv2

    cap = cv2.VideoCapture(path)
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or meta.fps or 24.0
        step = max(1, int(round(native_fps / max(0.5, target_fps))))
        frame_i = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            ts = frame_i / native_fps
            if max_seconds is not None and ts > max_seconds:
                break
            if frame_i % step == 0:
                small = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_LINEAR)
                yield ts, cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            frame_i += 1
    finally:
        cap.release()


def _scan_flashing_and_scenes_path(
    path: str,
    meta: VideoMetadata,
    *,
    scan_fps: float = 24.0,
    max_scan_seconds: float = DEFAULT_FLASH_SECONDS,
    thumb_w: int = 160,
    thumb_h: int = 90,
    need_flashing: bool = True,
    need_scenes: bool = False,
    timeout_s: float = 25.0,
) -> tuple[FlashingReport | None, list[float], list[float]]:
    eff_flash_fps = min(meta.fps, scan_fps) if meta.fps > 0.0 else scan_fps
    eff_flash_fps = max(1.0, eff_flash_fps)
    if need_flashing:
        lum_acc = _FlashAccumulator(_FLASH_LUM_DELTA, dark_cap=_FLASH_LUM_DARK_CAP)
        red_acc = _FlashAccumulator(_FLASH_RED_DELTA, dark_cap=None)
    cand_times: list[float] = []
    scene_scores: list[float] = []
    prev_frame: np.ndarray | None = None
    last_ts = 0.0

    cover_full = need_scenes and (meta.duration_s <= max_scan_seconds or meta.is_animated_image)
    stream_limit = None if (meta.is_animated_image or cover_full) else max_scan_seconds
    for ts, arr in _iter_lowres_stream(
        path,
        meta,
        target_fps=eff_flash_fps,
        max_seconds=stream_limit,
        thumb_w=thumb_w,
        thumb_h=thumb_h,
        timeout_s=timeout_s,
    ):
        last_ts = ts
        if need_flashing:
            lum, red = _tile_flash_stats(arr)
            lum_acc.update(lum, ts)
            red_acc.update(red, ts)
        if cover_full or (need_scenes and meta.duration_s <= max_scan_seconds):
            if prev_frame is None:
                diff = 0.0
            else:
                diff = float(np.mean(np.abs(arr.astype(np.int16) - prev_frame.astype(np.int16)))) / 255.0
            cand_times.append(ts)
            scene_scores.append(diff)
            prev_frame = arr

    # For long videos (> max_scan_seconds), do a fast full-duration low-res pass for scene cuts.
    if need_scenes and not cover_full and meta.duration_s > max_scan_seconds:
        scene_fps = min(4.0, max(2.0, 2400.0 / max(1.0, meta.duration_s)))
        prev_frame = None
        cand_times = []
        scene_scores = []
        for ts, arr in _iter_lowres_stream(
            path,
            meta,
            target_fps=scene_fps,
            max_seconds=None,
            thumb_w=thumb_w,
            thumb_h=thumb_h,
            timeout_s=max(timeout_s, 45.0),
        ):
            if prev_frame is None:
                diff = 0.0
            else:
                diff = float(np.mean(np.abs(arr.astype(np.int16) - prev_frame.astype(np.int16)))) / 255.0
            cand_times.append(ts)
            scene_scores.append(diff)
            prev_frame = arr

    report: FlashingReport | None = None
    if need_flashing:
        lum_fps, lum_start, lum_area = lum_acc.summarize()
        red_fps, red_start, red_area = red_acc.summarize()
        triggered = (lum_fps > _FLASH_MAX_PER_SEC) or (red_fps > _FLASH_MAX_PER_SEC)
        worst_start = lum_start if lum_fps >= red_fps else red_start
        report = FlashingReport(
            triggered=triggered,
            max_flashes_per_sec=float(lum_fps),
            max_red_flashes_per_sec=float(red_fps),
            worst_window_start_s=float(worst_start),
            affected_area_fraction=float(max(lum_area, red_area)),
            analyzed_duration_s=float(last_ts),
        )
    return report, cand_times, scene_scores


def detect_flashing_epilepsy(
    source: str | os.PathLike[str] | bytes,
    *,
    scan_fps: float = 24.0,
    max_scan_seconds: float = DEFAULT_FLASH_SECONDS,
    thumb_w: int = 160,
    thumb_h: int = 90,
    timeout_s: float = 20.0,
    decode: str | None = None,
) -> FlashingReport:
    """Detect photosensitive flashing (> 3.0 flashes/sec over >= 25% area, luminance or red)."""
    eff_decode = resolve_decode_mode(decode)
    with _materialize_source(source) as (path, is_empty):
        if is_empty:
            return FlashingReport(False, 0.0, 0.0, 0.0, 0.0, 0.0)
        crasher = _detect_client_crasher_path(path, is_empty, timeout_s)
        meta = crasher.metadata
        if crasher.triggered or meta is None or (meta.frame_count <= 1 and meta.duration_s <= 0.05):
            return FlashingReport(False, 0.0, 0.0, 0.0, 0.0, 0.0)
        if eff_decode in ("auto", "cuda") and not meta.is_animated_image and is_nvdec_available():
            try:
                report, _ = _scan_and_extract_nvdec(
                    path,
                    meta,
                    scan_fps=scan_fps,
                    max_scan_seconds=max_scan_seconds,
                    thumb_w=thumb_w,
                    thumb_h=thumb_h,
                    need_flashing=True,
                    need_scenes=False,
                    extract_frames=False,
                    timeout_s=timeout_s,
                )
                if report is not None:
                    return report
            except Exception:
                if os.getenv("NOTSOSAFETY_VIDEO_DECODE_STRICT") == "1":
                    raise
        report, _, _ = _scan_flashing_and_scenes_path(
            path,
            meta,
            scan_fps=scan_fps,
            max_scan_seconds=max_scan_seconds,
            thumb_w=thumb_w,
            thumb_h=thumb_h,
            need_flashing=True,
            need_scenes=False,
            timeout_s=timeout_s,
        )
        assert report is not None
        return report


def resolve_sampling_config(
    *,
    mode: str = "balanced",
    fps: float | None = None,
    min_frames: int | None = None,
    max_frames: int | None = None,
    scene_threshold: object = _DEFAULT_SENTINEL,
    max_frames_cap: int = DEFAULT_MAX_FRAMES_CAP,
) -> tuple[float, int, int, float | None]:
    if mode not in SAMPLING_PRESETS:
        raise ValueError(f"Unknown sampling mode: {mode!r} (expected one of {sorted(SAMPLING_PRESETS)})")
    preset = SAMPLING_PRESETS[mode]
    eff_fps = float(preset["fps"] if fps is None else fps)
    eff_min = int(preset["min_frames"] if min_frames is None else min_frames)
    raw_max = int(preset["max_frames"] if max_frames is None else max_frames)
    eff_max = max(1, min(raw_max, int(max_frames_cap)))
    eff_min = max(1, min(eff_min, eff_max))
    if scene_threshold is _DEFAULT_SENTINEL:
        eff_scene = preset["scene_threshold"]
        eff_scene_f = float(eff_scene) if eff_scene is not None else None
    elif scene_threshold is None:
        eff_scene_f = None
    else:
        eff_scene_f = float(scene_threshold)  # type: ignore[arg-type]
    if eff_fps <= 0.0 or not math.isfinite(eff_fps):
        raise ValueError(f"fps must be positive finite, got {eff_fps!r}")
    return eff_fps, eff_min, eff_max, eff_scene_f


def select_adaptive_timestamps(
    duration_s: float,
    *,
    end_pad_s: float = 0.05,
    mode: str = "balanced",
    fps: float | None = None,
    min_frames: int | None = None,
    max_frames: int | None = None,
    scene_threshold: object = _DEFAULT_SENTINEL,
    max_frames_cap: int = DEFAULT_MAX_FRAMES_CAP,
    candidate_times: Sequence[float] | None = None,
    scene_scores: Sequence[float] | None = None,
    scene_scale: float = 0.55,
) -> list[tuple[float, str]]:
    """Select sorted (timestamp_s, reason) pairs covering the full duration with endpoints.

    Reasons are "endpoint" (frame 0 & last frame), "baseline", or "scene_cut".
    Scene spikes are allocated round-robin across time buckets so dense cuts in the first
    half of a long video cannot starve tail coverage.
    """
    eff_fps, eff_min, budget, eff_scene = resolve_sampling_config(
        mode=mode,
        fps=fps,
        min_frames=min_frames,
        max_frames=max_frames,
        scene_threshold=scene_threshold,
        max_frames_cap=max_frames_cap,
    )
    if duration_s <= 0.05:
        return [(0.0, "endpoint")]
    end_t = max(0.0, duration_s - min(end_pad_s, duration_s * 0.05))
    if budget == 1:
        return [(0.0, "endpoint")]

    desired = max(eff_min, int(math.ceil(duration_s * eff_fps)) + 1)
    if eff_scene is not None and duration_s > 2.0 and desired > int(round(budget * 0.65)):
        base_budget = max(2, min(budget, max(eff_min, int(round(budget * 0.65)))))
    else:
        base_budget = max(2, min(budget, desired))

    chosen: dict[float, str] = {0.0: "endpoint", end_t: "endpoint"}
    if base_budget > 2:
        for t in np.linspace(0.0, end_t, base_budget):
            tf = float(t)
            if not any(abs(tf - k) < 1e-4 for k in chosen):
                chosen[tf] = "baseline"

    remaining = budget - len(chosen)
    if (
        remaining > 0
        and eff_scene is not None
        and candidate_times
        and scene_scores
        and len(candidate_times) == len(scene_scores)
    ):
        diff_cut = eff_scene * scene_scale
        min_gap_s = max(0.08, duration_s / (budget * 4.0))
        existing = list(chosen.keys())
        spikes: list[tuple[float, float]] = []
        for t, s in zip(candidate_times, scene_scores):
            tf = max(0.0, min(end_t, float(t)))
            sf = float(s)
            if sf < diff_cut:
                continue
            if any(abs(tf - k) < min_gap_s for k in existing):
                continue
            spikes.append((sf, tf))

        # Round-robin strongest spikes across equal timeline buckets for uniform tail recall.
        num_buckets = min(16, max(4, remaining))
        buckets: list[list[tuple[float, float]]] = [[] for _ in range(num_buckets)]
        for sf, tf in spikes:
            b = min(num_buckets - 1, int((tf / max(1e-6, duration_s)) * num_buckets))
            buckets[b].append((sf, tf))
        for b_list in buckets:
            b_list.sort(key=lambda item: item[0], reverse=True)

        selected_spikes: list[float] = []
        round_idx = 0
        while len(selected_spikes) < remaining:
            progressed = False
            for b_list in buckets:
                while round_idx < len(b_list):
                    _, tf = b_list[round_idx]
                    if all(abs(tf - prev) >= min_gap_s for prev in selected_spikes) and all(
                        abs(tf - prev) >= min_gap_s for prev in existing
                    ):
                        selected_spikes.append(tf)
                        progressed = True
                        break
                    b_list.pop(round_idx)
                if len(selected_spikes) >= remaining:
                    break
            round_idx += 1
            if not progressed:
                break

        for tf in selected_spikes:
            chosen[tf] = "scene_cut"

    out = sorted(chosen.items(), key=lambda item: item[0])
    return out[:budget]




def _downscale_rgb(img: Image.Image, max_side: int) -> Image.Image:
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        rgb = rgb.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)
    return rgb


def _extract_animated_frames(
    path: str,
    picks: Sequence[tuple[float, str]],
    max_side: int,
) -> list[SampledFrame]:
    # Picks are sorted. Retain only the nearest selected frames, even on long GIFs.
    out: list[SampledFrame] = []
    with Image.open(path) as im:
        t_cur = 0.0
        for frame in ImageSequence.Iterator(im):
            if im.format == "WEBP":
                frame.load()
            d_ms = frame.info.get("duration", 100)
            try:
                d_s = max(0.01, float(d_ms) / 1000.0)
            except (TypeError, ValueError):
                d_s = 0.1
            if frame.tell() == 0 and frame.info.get("default_image"):
                d_s = 0.0
            end = math.inf if frame.tell() == im.n_frames - 1 else t_cur + d_s / 2
            img = None
            while len(out) < len(picks) and picks[len(out)][0] <= end:
                _, reason = picks[len(out)]
                if img is None:
                    img = _downscale_rgb(frame, max_side)
                out.append(SampledFrame(len(out), t_cur, img.copy(), reason))
            if len(out) == len(picks):
                break
            t_cur += d_s
    return out


def _extract_video_frame_ffmpeg(path: str, ts: float, max_side: int, timeout_s: float) -> Image.Image | None:
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
        "-ss", f"{max(0.0, ts):.3f}", "-i", path,
        "-frames:v", "1", "-vf",
        f"scale='min({max_side},iw)':'min({max_side},ih)':force_original_aspect_ratio=decrease",
        "-f", "image2pipe", "-vcodec", "png", "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout_s, check=False)
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    try:
        with Image.open(BytesIO(proc.stdout)) as im:
            return _downscale_rgb(im, max_side)
    except Exception:
        return None


def _extract_video_frames(
    path: str,
    meta: VideoMetadata,
    picks: Sequence[tuple[float, str]],
    max_side: int,
    timeout_s: float,
) -> list[SampledFrame]:
    if meta.is_animated_image:
        return _extract_animated_frames(path, picks, max_side)
    out: list[SampledFrame] = []
    use_ffmpeg = shutil.which("ffmpeg") is not None
    try:
        import cv2
    except ImportError:
        if not use_ffmpeg:
            raise RuntimeError("Video decoding requires FFmpeg")
        cap = None
    else:
        cap = cv2.VideoCapture(path)
    deadline = time.monotonic() + timeout_s
    try:
        native_fps = (float(cap.get(cv2.CAP_PROP_FPS) or 0.0) if cap is not None else 0.0) or meta.fps
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if cap is not None else 0
        for ts, reason in picks:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Video frame decoding timed out")
            img: Image.Image | None = None
            if cap is not None and cap.isOpened():
                if total > 0 and native_fps > 0.0:
                    fidx = min(total - 1, max(0, int(round(ts * native_fps))))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                else:
                    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, ts * 1000.0))
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    img = _downscale_rgb(Image.fromarray(rgb), max_side)
            if img is None and use_ffmpeg:
                seek = min(ts, max(0.0, meta.duration_s - 1 / native_fps)) if native_fps > 0 else ts
                img = _extract_video_frame_ffmpeg(path, seek, max_side, timeout_s=min(10.0, remaining))
            if img is not None:
                out.append(SampledFrame(index=len(out), timestamp_s=float(ts), image=img, reason=reason))
    finally:
        if cap is not None:
            cap.release()
    return out


def sample_video_frames(
    source: str | os.PathLike[str] | bytes | BytesIO,
    *,
    mode: str = "balanced",
    fps: float | None = None,
    min_frames: int | None = None,
    max_frames: int | None = None,
    scene_threshold: object = _DEFAULT_SENTINEL,
    max_frames_cap: int = DEFAULT_MAX_FRAMES_CAP,
    max_side: int = 1280,
    check_hazards: bool = True,
    check_flashing: bool | None = None,
    check_oversized_image: bool | None = None,
    extract_frames: bool = True,
    extract_oversized_still: bool = False,
    extract_still_above: int | None = None,
    max_frame_pixels: int | None = None,
    preserve_still_size: bool = False,
    timeout_s: float = 30.0,
    decode: str | None = None,
) -> VideoSampleResult:
    """Sample media with mandatory decode limits and selectable hazard reporting.

    Flashing and oversized-image reporting default to check_hazards and can
    be selected independently. extract_oversized_still keeps a bounded frame
    with its alpha channel even if normal frame extraction is disabled.
    """
    t0 = time.monotonic()
    eff_decode = resolve_decode_mode(decode)
    if check_flashing is None:
        check_flashing = check_hazards
    if check_oversized_image is None:
        check_oversized_image = check_hazards
    with _materialize_source(source) as (path, is_empty):
        probe = _detect_client_crasher_path(
            path, is_empty, timeout_s=min(15.0, timeout_s), inspect_stream=check_hazards,
        )
        crasher = probe if check_hazards else CrasherReport(False, (), probe.metadata)
        hazards: list[str] = []
        meta = probe.metadata
        if probe.triggered or meta is None:
            if not check_hazards:
                raise ValueError("Media input rejected by decoder limits or validation")
            return VideoSampleResult(
                frames=(),
                metadata=meta,
                hazards=(CRASHER_HAZARD_LABEL,),
                crasher=crasher,
                flashing=None,
                elapsed_ms=(time.monotonic() - t0) * 1000.0,
                decode_backend="cpu",
            )

        if meta.is_still:
            still_frames = ()
            try:
                keep_still = (extract_oversized_still and probe.oversized_image) or (
                    extract_still_above is not None and max(meta.width, meta.height) > extract_still_above
                )
                if extract_frames or check_hazards or check_oversized_image or keep_still:
                    still = _load_still(
                        path, oversized=probe.oversized_image, extract=extract_frames or keep_still,
                        side=MAX_DIMENSION if preserve_still_size else max_side,
                        keep_encoding=keep_still,
                    )
                    if still is not None:
                        still_frames = (still,)
                    if check_oversized_image and probe.oversized_image:
                        hazards.append(OVERSIZED_IMAGE_HAZARD_LABEL)
            except (OSError, ValueError) as exc:
                if not check_hazards:
                    raise ValueError("Image decoding failed") from exc
                crasher = CrasherReport(True, ("corrupt_or_undecodable",), meta)
                hazards.append(CRASHER_HAZARD_LABEL)
            return VideoSampleResult(
                frames=still_frames,
                metadata=meta,
                hazards=tuple(hazards),
                crasher=crasher,
                flashing=None,
                elapsed_ms=(time.monotonic() - t0) * 1000.0,
                decode_backend="pil",
            )
        if not extract_frames and not check_flashing:
            return VideoSampleResult((), meta, (), crasher, None, (time.monotonic() - t0) * 1000.0)

        _, _, _, eff_scene = resolve_sampling_config(
            mode=mode,
            fps=fps,
            min_frames=min_frames,
            max_frames=max_frames,
            scene_threshold=scene_threshold,
            max_frames_cap=max_frames_cap,
        )
        if not extract_frames:
            eff_scene = None

        if eff_decode in ("auto", "cuda") and not meta.is_animated_image and is_nvdec_available():
            try:
                nv_flash, nv_frames = _scan_and_extract_nvdec(
                    path,
                    meta,
                    mode=mode,
                    fps=fps,
                    min_frames=min_frames,
                    max_frames=max_frames,
                    scene_threshold=scene_threshold,
                    max_frames_cap=max_frames_cap,
                    max_side=max_side,
                    need_flashing=check_flashing,
                    need_scenes=(eff_scene is not None),
                    extract_frames=extract_frames,
                    timeout_s=timeout_s,
                )
                if nv_flash is not None and nv_flash.triggered:
                    hazards.append(FLASHING_HAZARD_LABEL)
                return VideoSampleResult(
                    frames=tuple(nv_frames),
                    metadata=meta,
                    hazards=tuple(dict.fromkeys(hazards)),
                    crasher=crasher,
                    flashing=nv_flash,
                    elapsed_ms=(time.monotonic() - t0) * 1000.0,
                    decode_backend="nvdec",
                )
            except Exception:
                if os.getenv("NOTSOSAFETY_VIDEO_DECODE_STRICT") == "1":
                    raise

        flashing: FlashingReport | None = None
        cand_times: list[float] = []
        scene_scores: list[float] = []
        if check_flashing or eff_scene is not None:
            flashing, cand_times, scene_scores = _scan_flashing_and_scenes_path(
                path,
                meta,
                need_flashing=check_flashing,
                need_scenes=(eff_scene is not None),
                timeout_s=timeout_s,
            )
            if flashing is not None and flashing.triggered:
                hazards.append(FLASHING_HAZARD_LABEL)

        if not extract_frames:
            return VideoSampleResult((), meta, tuple(hazards), crasher, flashing, (time.monotonic() - t0) * 1000.0)
        end_pad = (1.0 / meta.fps) if meta.fps > 0.0 else 0.05
        picks = select_adaptive_timestamps(
            meta.duration_s,
            end_pad_s=end_pad,
            mode=mode,
            fps=fps,
            min_frames=min_frames,
            max_frames=max_frames,
            scene_threshold=scene_threshold,
            max_frames_cap=max_frames_cap,
            candidate_times=cand_times,
            scene_scores=scene_scores,
        )
        scale = min(1.0, max_side / max(meta.width, meta.height))
        pixels = max(1, round(meta.width * scale)) * max(1, round(meta.height * scale))
        if max_frame_pixels is not None and len(picks) * pixels > max_frame_pixels:
            raise ValueError("Selected frames exceed the decoded pixel budget")
        frames = _extract_video_frames(path, meta, picks, max_side=max_side, timeout_s=timeout_s)
        if max_frame_pixels is not None and len(frames) != len(picks):
            raise ValueError("Failed to decode all selected frames")
        return VideoSampleResult(
            frames=tuple(frames),
            metadata=meta,
            hazards=tuple(dict.fromkeys(hazards)),
            crasher=crasher,
            flashing=flashing,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
            decode_backend="pil" if meta.is_animated_image else "cpu",
        )
