"""GPU-accelerated NotSoSafety (s1-v5.3.1) image scorer with single-thread CUDA execution and lost-GPU watchdog."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import math
import os
import tempfile
import threading
import time

from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor, wait as wait_futures
from contextlib import closing
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PIL import Image, ImageOps

from .tile_batches import TileBatches, TileKey, normalize_tiles
from .video_hybrid import HybridDecoder, Prepared, RetryNVDEC
from .vision_graph import VisionGraph

try:
    from importlib import import_module
    _native = import_module('._video_native', __package__)
except ModuleNotFoundError as exc:
    if exc.name != __package__ + '._video_native':
        raise
    _native = None


PINNED_SHA256S = {
    'config.json': '73fe11bf80b096e298e4eb3a910ce6575069aa94670b5f37fa2399615caa842f',
    'model.safetensors': '8b1d2dfdda6010e08b08e2ffbb36328410464bb578521161ce522b3e52d4f2da',
    'eval_report.json': '4b5c8b228593517d6f38d1cf50baf9e4debc774a0ee41230292eb9810905f9e9',
}

PAD_RGB = (128, 128, 128)
MAX_ASPECT = 2.5
TILE_OVERLAP = 0.25
MAX_PIXELS = 36_000_000
MAX_SIDE = 24_000
MAX_STRIP_ASPECT = 22

# The HTTP client waits 15s for upload, processing and the full response.
# Bound queued + running work together and reserve time for serialization.
NVDEC_TIMEOUT_SECONDS = 12.0
NVDEC_QUEUE_SECONDS = 1.0
VALID_VIDEO_DECODE_MODES = ('auto', 'cuda', 'cpu')
CRASHER_MAX_SIDE = 24_000
CRASHER_MAX_PIXELS = 36_000_000
CRASHER_MAX_STRIP_ASPECT = 32.0
CRASHER_MAX_DURATION_S = 86_400.0
CRASHER_MAX_FRAMES = 1_000_000
CRASHER_MAX_FPS = 1000.0

THUMB_W = 160
THUMB_H = 96
VIDEO_MIN_FRAMES = 16
VIDEO_TARGET_FPS = 1.0
VIDEO_SCENE_THRESHOLD = 0.20
VIDEO_SCENE_SCALE = 0.55
VIDEO_PRE_FPS_THRESHOLD_S = 90.0
VISION_MAX_EDGE = 768
VISION_TILE_SHORT_EDGE = 384
VISION_MAX_STRIP_EDGE = 4096

_FLASH_GRID_W = 8
_FLASH_GRID_H = 6
_FLASH_AREA_FRACTION = 0.25
_FLASH_LUM_DELTA = 0.10
_FLASH_LUM_DARK_CAP = 0.80
_FLASH_RED_DELTA = 20.0
_FLASH_RED_RATIO = 0.80
_FLASH_RED_MIN_R = 0.20
_FLASH_MAX_PER_SEC = 3.0
_SRGB_TO_LINEAR_LUT: Any = None

# one forward pass for this long before the scorer counts as lost: a gpu that froze inside it fails nothing,
# every request queues behind it. /health then says `lost`, /score 503s at once and whoever waits gives up.
# Over by itself once the run returns.
LOST_AFTER_SECONDS = float(os.getenv('NOTSOSAFETY_LOST_AFTER_SECONDS', '30'))
# runs failing one after another before /health says lost: a sticky cuda error fails every one
LOST_AFTER_FAILURES = 5
# once lost by failures /score 503s for this long after the last one, then lets requests try again
LOST_RETRY_SECONDS = 10.0
# how often a request waiting on the inference thread checks whether it's lost
LOST_POLL_SECONDS = 0.5


class ScorerLost(Exception):
    """The inference thread stopped answering, the app answers 503."""


class UnsupportedVideoDecode(Exception):
    """Non-fatal condition (mode=cpu, unsupported codec, benign resize): caller falls back to CPU FFmpeg."""


class _DecoderAllocation(UnsupportedVideoDecode):
    """NVDEC failed to create its decoding surfaces."""


def _decoder_memory_error(error: Exception, *, creation_only=False) -> bool:
    # The pinned decoder reports allocation failures either by CUDA name or
    # as the numeric driver status returned during creation of the surfaces.
    message = str(error)
    if creation_only:
        return any(
            'cuvidCreateDecoder(' in line and (
                line.rstrip().endswith('returned error 2') or 'CUDA_ERROR_OUT_OF_MEMORY' in line
            )
            for line in message.splitlines()
        )
    return 'CUDA_ERROR_OUT_OF_MEMORY' in message or (
        'cuvidCreateDecoder(' in message and any(
            line.rstrip().endswith('returned error 2') for line in message.splitlines()
        )
    )


def _check_deadline(deadline: Optional[float]) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise UnsupportedVideoDecode('nvdec_timeout')


def _start_decoder(open_frames, release, guard, deadline):
    """Only the first frame may trigger recovery. Never replay an observed frame."""
    frames = open_frames()
    try:
        first = next(frames, None)
    except _DecoderAllocation:
        frames = None

    if frames is None:
        # Leave the exception scope first so its traceback cannot pin GPU resources.
        release()
        _check_deadline(deadline)
        if not guard.recover_decoder(deadline):
            _check_deadline(deadline)
            raise UnsupportedVideoDecode('nvdec_memory')
        first = None
        try:
            _check_deadline(deadline)
            frames = open_frames()
            first = next(frames, None)
        finally:
            guard.decoder_result(first is not None)
    if first is not None:
        yield first
        del first
        yield from frames


def _encode_frame(arr: np.ndarray, max_edge: int, deadline: Optional[float]) -> str:
    _check_deadline(deadline)
    im_out = Image.fromarray(arr)
    if max(im_out.size) > max_edge:
        sc = max_edge / float(max(im_out.size))
        im_out = im_out.resize(
            (max(1, round(im_out.size[0] * sc)), max(1, round(im_out.size[1] * sc))),
            Image.BILINEAR,
        )
    buf = io.BytesIO()
    im_out.save(buf, format='PNG', compress_level=1)
    return base64.b64encode(buf.getvalue()).decode('ascii')


def _guess_video_ext(data: bytes) -> str:
    if data.startswith(b'\x1a\x45\xdf\xa3'):
        return '.webm'
    if len(data) >= 12 and data[4:8] == b'ftyp':
        return '.mp4'
    return '.bin'


def _write_video_temp(buffer: bytes) -> str:
    """NVDEC needs a path. Retry on disk if the private tmpfs is full or unavailable."""
    preferred = os.getenv('NOTSOSAFETY_VIDEO_TMPDIR')
    suffix = _guess_video_ext(buffer)

    def write(directory: Optional[str]) -> str:
        fh = tempfile.NamedTemporaryFile(dir=directory, prefix='nss_nvdec_', suffix=suffix, delete=False)
        try:
            with fh:
                fh.write(buffer)
        except BaseException:
            os.unlink(fh.name)
            raise
        return fh.name

    if preferred:
        try:
            return write(preferred)
        except OSError:
            pass
    return write(None)


def _get_srgb_lut() -> np.ndarray:
    global _SRGB_TO_LINEAR_LUT
    if _SRGB_TO_LINEAR_LUT is None:
        norm = np.arange(256, dtype=np.float32) / 255.0
        _SRGB_TO_LINEAR_LUT = np.where(
            norm <= 0.04045,
            norm / 12.92,
            ((norm + 0.055) / 1.055) ** 2.4,
        ).astype(np.float32)
    return _SRGB_TO_LINEAR_LUT


def _check_video_crasher_metadata(
    width: int,
    height: int,
    *,
    duration_s: float = 0.0,
    frame_count: int = 1,
    fps: float = 0.0,
) -> list[str]:
    reasons: list[str] = []
    if width > 0 and height > 0:
        if max(width, height) > CRASHER_MAX_SIDE or width * height > CRASHER_MAX_PIXELS:
            reasons.append('extreme_dimensions')
        if max(width, height) / max(1, min(width, height)) > CRASHER_MAX_STRIP_ASPECT:
            reasons.append('extreme_aspect_ratio')
    if (
        not math.isfinite(duration_s)
        or duration_s < 0.0
        or duration_s > CRASHER_MAX_DURATION_S
        or frame_count > CRASHER_MAX_FRAMES
        or not math.isfinite(fps)
        or fps < 0.0
        or fps > CRASHER_MAX_FPS
    ):
        reasons.append('header_bomb')
    return list(dict.fromkeys(reasons))


class _FlashAccumulator:
    """ITU-R BT.1702 / WCAG 2.3.1 extremum-accumulating flash tracker on an 8x6 tile grid."""

    def __init__(self, delta_thresh: float, *, dark_cap: float | None = None) -> None:
        self.delta_thresh = float(delta_thresh)
        self.dark_cap = dark_cap
        self.ext: Any = None
        self.tile_dir: Any = None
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

        self.record(float(np.mean(up_mask)), float(np.mean(dn_mask)), ts)

    def record(self, up_frac: float, dn_frac: float, ts: float) -> None:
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
        times = self.event_times
        if len(times) < 2:
            return 0.0, 0.0, self.max_area
        best_count = 0
        best_start = 0.0
        left = 0
        for right, t_r in enumerate(times):
            while t_r - times[left] >= 1.0 - 1e-6:
                left += 1
            count = right - left + 1
            if count > best_count:
                best_count = count
                best_start = times[left]
        return best_count / 2.0, float(best_start), float(self.max_area)


def _tile_flash_stats(frame_rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w, _ = frame_rgb_u8.shape
    lin = _get_srgb_lut()[frame_rgb_u8]
    gh, gw = _FLASH_GRID_H, _FLASH_GRID_W
    bh, bw = max(1, h // gh), max(1, w // gw)
    cropped = lin[: bh * gh, : bw * gw, :]
    tiles = cropped.reshape(gh, bh, gw, bw, 3).mean(axis=(1, 3)).reshape(gh * gw, 3)
    r, g, b = tiles[:, 0], tiles[:, 1], tiles[:, 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    red_ratio = r / (r + g + b + 1e-6)
    is_red = (red_ratio >= _FLASH_RED_RATIO) & (r >= _FLASH_RED_MIN_R)
    red_val = np.where(is_red, np.maximum(0.0, (r - g - b) * 320.0), 0.0)
    return lum, red_val


class _ThumbnailAnalysis:
    """Keep flash event indices on the flash clock, independent of scene sampling."""

    def __init__(self, *, gpu: bool = False):
        self.lum = _FlashAccumulator(_FLASH_LUM_DELTA, dark_cap=_FLASH_LUM_DARK_CAP)
        self.red = _FlashAccumulator(_FLASH_RED_DELTA)
        self.previous: Optional[np.ndarray] = None
        self.flash_times: list[float] = []
        self.tracker = None
        if not gpu and _native is not None:
            self.tracker = _native.VideoSafetyTracker(
                _get_srgb_lut().tolist(), _FLASH_AREA_FRACTION, _FLASH_LUM_DELTA, _FLASH_LUM_DARK_CAP,
                _FLASH_RED_DELTA, _FLASH_RED_RATIO, _FLASH_RED_MIN_R,
            )

    def push(self, rgb: np.ndarray, ts: float, flash: bool, scene: bool) -> float:
        if self.tracker is not None:
            if flash:
                self.flash_times.append(ts)
            return self.tracker.push(rgb.tobytes(), flash, scene)
        if flash:
            lum, red = _tile_flash_stats(rgb)
            self.lum.update(lum, ts)
            self.red.update(red, ts)
        diff = 0.0
        if scene:
            if self.previous is not None:
                diff = float(np.mean(np.abs(rgb.astype(np.int16) - self.previous.astype(np.int16)))) / 255.0
            self.previous = rgb
        return diff

    def gpu_batch(self, gpu: Any, pending: list[tuple[float, bool, Any, Any]]):
        tiles = _FLASH_GRID_H * _FLASH_GRID_W
        thumbs = [row[2] for row in pending]
        stats = gpu.batch(thumbs, [row[1] for row in pending], [row[3] is not None for row in pending])
        for (ts, flash, _, _), (diff, lu, ld, ru, rd) in zip(pending, stats, strict=True):
            if flash:
                self.lum.record(lu / tiles, ld / tiles, ts)
                self.red.record(ru / tiles, rd / tiles, ts)
            yield diff / (3 * THUMB_H * THUMB_W) / 255.0

    def summarize(self) -> dict[str, Any]:
        if self.tracker is not None:
            for acc, (indices, area) in zip((self.lum, self.red), self.tracker.events(), strict=True):
                acc.event_times = [self.flash_times[i] for i in indices]
                acc.max_area = area
        lum_fps, lum_start, lum_area = self.lum.summarize()
        red_fps, red_start, red_area = self.red.summarize()
        return {
            'triggered': bool((lum_fps > _FLASH_MAX_PER_SEC) or (red_fps > _FLASH_MAX_PER_SEC)),
            'max_flashes_per_sec': float(lum_fps),
            'max_red_flashes_per_sec': float(red_fps),
            'worst_window_start_s': float(lum_start if lum_fps >= red_fps else red_start),
            'affected_area_fraction': float(max(lum_area, red_area)),
        }


def _select_timeline_indices(
    timestamps_s: Sequence[float],
    scene_scores: Sequence[float],
    *,
    max_frames: int = 120,
    min_frames: int = VIDEO_MIN_FRAMES,
    target_fps: float = VIDEO_TARGET_FPS,
    scene_threshold: float = VIDEO_SCENE_THRESHOLD,
    scene_scale: float = VIDEO_SCENE_SCALE,
) -> list[int]:
    n = len(timestamps_s)
    if n <= 1:
        return list(range(n))
    budget = max(1, int(max_frames))
    if n <= budget and n <= min_frames:
        return list(range(n))
    if budget == 1:
        return [0]

    duration_s = max(0.0, float(timestamps_s[-1]) - float(timestamps_s[0]))
    eff_fps = max(target_fps, 4.0) if duration_s < 2.0 else target_fps
    desired = max(min_frames, int(math.ceil(duration_s * eff_fps)) + 1)
    if duration_s > 2.0 and desired > int(round(budget * 0.65)):
        base_budget = max(2, min(budget, max(min_frames, int(round(budget * 0.65)))))
    else:
        base_budget = max(2, min(budget, min(n, desired)))

    chosen: set[int] = {0, n - 1}
    if base_budget > 2:
        for i in range(base_budget):
            chosen.add(int(round(i * (n - 1) / (base_budget - 1))))

    remaining = min(budget, n) - len(chosen)
    if remaining > 0 and len(scene_scores) == n:
        diff_cut = float(scene_threshold) * float(scene_scale)
        min_gap = max(1, n // (budget * 4))
        if _native is not None:
            chosen.update(_native.video_scene_spikes(list(scene_scores), list(chosen), remaining, min_gap, diff_cut))
            return sorted(chosen)[:budget]
        existing_sorted = sorted(chosen)

        def _far_from(idx: int, refs: Sequence[int]) -> bool:
            return all(abs(idx - r) >= min_gap for r in refs)

        spikes: list[tuple[float, int]] = []
        for idx, score in enumerate(scene_scores):
            if idx in chosen:
                continue
            sf = float(score)
            if sf >= diff_cut and _far_from(idx, existing_sorted):
                spikes.append((sf, idx))

        num_buckets = min(16, max(4, remaining))
        buckets: list[list[tuple[float, int]]] = [[] for _ in range(num_buckets)]
        for sf, idx in spikes:
            b = min(num_buckets - 1, int((idx / max(1, n - 1)) * num_buckets))
            buckets[b].append((sf, idx))
        for b_list in buckets:
            b_list.sort(key=lambda item: item[0], reverse=True)

        selected_spikes: list[int] = []
        round_idx = 0
        while len(selected_spikes) < remaining:
            progressed = False
            for b_list in buckets:
                while round_idx < len(b_list):
                    _, cand_idx = b_list[round_idx]
                    if _far_from(cand_idx, selected_spikes) and _far_from(cand_idx, existing_sorted):
                        selected_spikes.append(cand_idx)
                        progressed = True
                        break
                    b_list.pop(round_idx)
                if len(selected_spikes) >= remaining:
                    break
            round_idx += 1
            if not progressed:
                break
        chosen.update(selected_spikes)

    return sorted(chosen)[:budget]


def _get_shared_cuda_handles() -> tuple[int, int]:
    """Share PyTorch's active CUDA context and stream so NVDEC adds +0 MiB persistent context VRAM."""
    import ctypes
    import torch

    torch.cuda.set_device(0)
    _ = torch.empty(0, device='cuda')
    libcuda = ctypes.CDLL('libcuda.so.1')
    cu_ctx = ctypes.c_void_p()
    rc = libcuda.cuCtxGetCurrent(ctypes.byref(cu_ctx))
    if rc != 0 or not cu_ctx.value:
        raise RuntimeError(f'cuCtxGetCurrent failed (rc={rc})')
    return int(cu_ctx.value), int(torch.cuda.current_stream().cuda_stream)


def _gpu_thumb_chw_u8(t_gpu: Any, th: int, tw: int) -> Any:
    import torch
    import torch.nn.functional as F

    _, h, w = t_gpu.shape
    sy = max(1, h // max(1, th * 2))
    sx = max(1, w // max(1, tw * 2))
    sub = t_gpu[:, ::sy, ::sx].unsqueeze(0).to(torch.float16)
    return F.interpolate(sub, size=(th, tw), mode='bilinear', align_corners=False).squeeze(0).to(torch.uint8)


def _fit_candidate(t_gpu: Any, max_edge: int) -> Any:
    import torch
    import torch.nn.functional as F

    _, h, w = t_gpu.shape
    if max(h, w) <= max_edge:
        # Own the pixels. NVDEC recycles its output surfaces on the next packet.
        return t_gpu.permute(1, 2, 0).clone(memory_format=torch.contiguous_format)
    scale = max_edge / float(max(h, w))
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    resized = F.interpolate(
        t_gpu.unsqueeze(0).to(torch.float16),
        size=(nh, nw),
        mode='bilinear',
        align_corners=False,
    )
    return resized.squeeze(0).to(torch.uint8).permute(1, 2, 0).contiguous()


def _forecast_baseline(
    demux: Any, fps: float, step: float, budget: int, deadline: Optional[float],
) -> tuple[set[int], int]:
    """Predict uniform positions using the compressed packet index only.

    A packet is usually a frame, but never use this estimate for the actual
    decision. After decode, require every pick from the real timeline.
    """
    count = 0
    for packet in demux:
        _check_deadline(deadline)
        if packet.bsl:
            count += 1
        if count > CRASHER_MAX_FRAMES:
            raise UnsupportedVideoDecode('packet_count_limit')
    return _baseline_from_count(count, fps, step, budget)


def _baseline_from_count(count: int, fps: float, step: float, budget: int) -> tuple[set[int], int]:
    times = []
    next_t = 0.0
    for index in range(count):
        ts = index / fps
        if ts + 1e-6 >= next_t:
            times.append(ts)
            next_t = ts + step
    base = set(_select_timeline_indices(times, (), max_frames=budget))
    return base, max(1, len(times) // (max(1, budget) * 4))


class _CandidateFrames:
    """Lossless candidate pixels, independent of NVDEC's recycling surfaces.

    Use bounded device and host budgets per active decoder. Keep every frame
    for small clips. For larger clips keep the baseline and all potential cuts.
    Never substitute a different frame if a stream's packet count was wrong.
    """
    DEVICE_LIMIT = 128 << 20
    HOST_LIMIT = 384 << 20

    def __init__(self):
        self.device_bytes = self.host_bytes = 0
        self.frames = {}

    def add(self, pos: int, pixels: Any) -> None:
        size = pixels.numel()  # packed HWC uint8
        if self.device_bytes + size <= self.DEVICE_LIMIT:
            self.frames[pos] = pixels
            self.device_bytes += size
        elif self.host_bytes + size <= self.HOST_LIMIT:
            self.frames[pos] = pixels.cpu().numpy()
            self.host_bytes += size
        else:
            raise UnsupportedVideoDecode('candidate_storage_limit')

    def host(self, index: int) -> np.ndarray:
        saved = self.frames[index]
        if isinstance(saved, np.ndarray):
            return saved
        arr = saved.cpu().numpy()
        if self.host_bytes + arr.nbytes <= self.HOST_LIMIT:
            self.frames[index] = arr
            self.host_bytes += arr.nbytes
            self.device_bytes -= arr.nbytes
        return arr

    def read(self, index: int) -> np.ndarray:
        saved = self.frames.pop(index)
        return saved if isinstance(saved, np.ndarray) else saved.cpu().numpy()


def _detect_nvdec_available() -> bool:
    try:
        import PyNvVideoCodec  # noqa: F401
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _sha256_file(path: str) -> str:
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def tile_boxes(
    w: int,
    h: int,
    max_aspect: float = MAX_ASPECT,
    overlap: float = TILE_OVERLAP,
) -> list[tuple[int, int, int, int]]:
    """Overlapping square crops for extreme aspect-ratio strips, else the whole image."""
    long_side, short_side = max(w, h), min(w, h)
    if short_side <= 0 or long_side <= max_aspect * short_side:
        return [(0, 0, w, h)]
    side = short_side
    stride = max(1, int(side * (1.0 - overlap)))
    starts = list(range(0, long_side - side + 1, stride))
    if not starts or starts[-1] != long_side - side:
        starts.append(long_side - side)
    if w >= h:
        return [(s, 0, s + side, h) for s in starts]
    return [(0, s, w, s + side) for s in starts]


def _letterbox_pixels(img: Image.Image, size: int, fill: tuple[int, int, int] = PAD_RGB) -> np.ndarray:
    """Keep the padded RGB bytes until we know which tiles need a forward pass."""
    rgb = img.convert('RGB')
    w, h = rgb.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = rgb.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new('RGB', (size, size), fill)
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return np.asarray(canvas, dtype=np.uint8)


def letterbox_rgb(img: Image.Image, size: int, fill: tuple[int, int, int] = PAD_RGB) -> np.ndarray:
    """Fit and normalize an individual RGB image to [-1, 1] CHW."""
    return normalize_tiles(_letterbox_pixels(img, size, fill)[None])[0]


def _decode_rgb(buffer: bytes) -> Image.Image:
    """Use identical orientation, transparency and bounds for stills and animation frames."""
    if not buffer:
        raise ValueError('Empty image buffer')
    with Image.open(io.BytesIO(buffer)) as src:
        if src.width <= 0 or src.height <= 0:
            raise ValueError('Invalid image dimensions')
        if src.width * src.height > MAX_PIXELS or max(src.size) > MAX_SIDE:
            raise ValueError('Image exceeds maximum dimensions')
        if max(src.size) > min(src.size) * MAX_STRIP_ASPECT:
            raise ValueError('Image aspect ratio exceeds limit')
        im = ImageOps.exif_transpose(src)
        has_alpha = getattr(im, 'has_transparency_data', False) or im.mode in ('RGBA', 'LA', 'PA')
        if has_alpha:
            rgba = im.convert('RGBA')
            rgb = Image.new('RGB', rgba.size, (255, 255, 255))
            rgb.paste(rgba, mask=rgba.getchannel('A'))
        else:
            rgb = im.convert('RGB')

    return rgb


def _decode_tile_pixels(buffer: bytes, size: int) -> list[np.ndarray]:
    """Decode one image buffer and return letterboxed RGB tiles."""
    return _rgb_tiles(_decode_rgb(buffer), size)


def _rgb_tiles(rgb: Image.Image, size: int) -> list[np.ndarray]:
    boxes = tile_boxes(*rgb.size)
    tiles: list[np.ndarray] = []
    full = (0, 0, rgb.size[0], rgb.size[1])
    for box in boxes:
        crop = rgb if box == full else rgb.crop(box)
        tiles.append(_letterbox_pixels(crop, size))
    return tiles


def _load_network(
    model_dir: str,
    verify_sha256: bool,
    requested_device: str,
    metrics=None, *, temporal=False, graphs=True,
) -> dict[str, Any]:
    """Load offline s1-v5.1 SigLIP2 backbone + calibrated multi-label head from model_dir."""
    import torch
    from safetensors.torch import load_file
    from transformers import SiglipVisionConfig, SiglipVisionModel

    if verify_sha256:
        for name, expected in PINNED_SHA256S.items():
            path = os.path.join(model_dir, name)
            if not os.path.exists(path):
                raise FileNotFoundError(f'Missing required model file: {path}')
            actual = _sha256_file(path)
            if actual != expected:
                raise ValueError(f'SHA-256 mismatch for {name}: expected {expected}, got {actual}')

    with open(os.path.join(model_dir, 'config.json'), encoding='utf-8') as f:
        cfg = json.load(f)
    with open(os.path.join(model_dir, 'eval_report.json'), encoding='utf-8') as f:
        report = json.load(f)

    block_rule = report['nsfw_profiles']['block']
    if block_rule.get('mode') != 'style' or block_rule.get('style_label') not in ('vision/medium/photo', 'medium/photo'):
        raise ValueError('Expected style-aware vision/medium/photo block profile in eval_report.json')

    labels = list(cfg['labels'])
    image_size = int(cfg['image_size'])
    backbone_cfg = SiglipVisionConfig(**cfg['backbone_config'])
    backbone = SiglipVisionModel(backbone_cfg)
    width = int(backbone_cfg.hidden_size)
    dropout = float(cfg.get('dropout', 0.1))

    class _VisionNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = backbone
            self.head = torch.nn.Sequential(
                torch.nn.LayerNorm(width),
                torch.nn.Dropout(dropout),
                torch.nn.Linear(width, len(labels)),
            )
            self.register_buffer('temperature', torch.ones(len(labels), dtype=torch.float32))

        def forward(self, pixels: torch.Tensor) -> torch.Tensor:
            pooled = self.backbone(pixel_values=pixels).pooler_output
            return self.head(pooled)

    net = _VisionNet()
    state = load_file(os.path.join(model_dir, 'model.safetensors'))
    missing, unexpected = net.load_state_dict(state, strict=False)
    allowed_missing = {'temperature'} if 'temperature' in cfg else set()
    bad_missing = [k for k in missing if k not in allowed_missing]
    if bad_missing or unexpected:
        raise ValueError(f'Weight key mismatch: missing={bad_missing}, unexpected={unexpected}')
    if 'temperature' in cfg and 'temperature' not in state:
        net.temperature.copy_(torch.tensor(cfg['temperature'], dtype=torch.float32))

    use_cuda = requested_device != 'cpu' and torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    if use_cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32

    temperature = net.temperature.detach().float().to(device)
    net.backbone.to(device=device, dtype=dtype)
    net.head.to(device=device, dtype=dtype)
    net.eval().requires_grad_(False)

    graph = VisionGraph(lambda pixels: torch.sigmoid(net(pixels).float() / temperature))
    # The temporal graph reuses the resident weights. The
    # ordinary graph and score cache never hold embeddings or raw logits.
    def features(pixels):
        pooled = net.backbone(pixel_values=pixels).pooler_output
        logits = net.head(pooled).float()
        return torch.cat((torch.sigmoid(logits / temperature), logits, pooled.float()), dim=1)

    feature_graph = VisionGraph(features) if temporal else None
    if graphs:
        graph.capture(device, dtype, image_size)
        if feature_graph is not None:
            feature_graph.capture(device, dtype, image_size)

    def forward_fn(inputs_np: np.ndarray, *, with_features=False) -> np.ndarray:
        with torch.inference_mode():
            pixels = torch.from_numpy(inputs_np).to(device=device, dtype=dtype, non_blocking=False)
            timed = metrics is not None and use_cuda
            if timed:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
            probs = feature_graph(pixels) if with_features else graph(pixels)
            if timed:
                end.record()
            result = probs.cpu().numpy()
            if timed:
                # The synchronous CPU result already completed the recorded stream.
                metrics.last_gpu_seconds = start.elapsed_time(end) / 1000
            return result

    return {
        'model_name': str(cfg.get('model') or 's1-v5.3.1'),
        'device': f'{device.type}:{str(dtype).removeprefix("torch.")}',
        'labels': labels,
        'image_size': image_size,
        'block_rule': block_rule,
        'forward': forward_fn,
        'graph': graph,
        'feature_graph': feature_graph,
    }


def _stop_video_frame(progress, scores, adult):
    if progress.trial is not None:
        return progress.trial.should_stop(scores, adult)
    from .vision_review import VisionFramePolicy

    return any(VisionFramePolicy.default_frame_status(scores, adult))


class _PrefixScoring:
    """Overlap complete uniform batches only until the first possible extra cut.

    The compressed index is a forecast. Never publish results until every
    submitted position is matched against the actual selected prefix.
    """
    def __init__(self, model, progress, stop, adult, deadline):
        self.model = model
        self.progress = progress
        self.stop = stop
        self.adult = adult
        self.deadline = deadline
        self.positions = []
        self.scores = []
        self.pending = None
        self.blocked = False
        self.limit = None
        self.prepared = {}

    def _prepare(self, pixels):
        _check_deadline(self.deadline)
        return _letterbox_pixels(Image.fromarray(pixels), self.model.image_size)

    def _prefetch(self, candidates, ready):
        # A possible cut changes batch positions, but never the preprocessing
        # of a uniform frame. Cap the additional letterboxes at 36 MiB.
        for pos in ready:
            if pos in self.prepared:
                continue
            if (len(self.prepared) + 1) * self.model.image_size**2 * 3 > 36 << 20:
                return
            arr = candidates.host(pos)
            self.prepared[pos] = self.model.png_executor.submit(self._prepare, arr)

    def _join(self):
        if self.pending is not None:
            batch = self.pending.result()
            self.pending = None
            self.scores.extend(batch)
            if self.stop:
                self.blocked = any(
                    row is not None and _stop_video_frame(self.progress, row['scores'], self.adult)
                    for row in batch
                )

    def offer(self, candidates, baseline, seen):
        if self.blocked or (self.pending is not None and not self.pending.done()):
            return
        self._join()
        if self.blocked:
            return
        # A potential cut may insert a frame into any later batch. We cannot
        # change a tile's batch size or row, even for a single-frame prediction.
        if self.limit is None:
            self.limit = next((p for p in candidates.frames if p not in baseline), None)
        ready = sorted(pos for pos in baseline if pos < seen)[len(self.positions):]
        if not ready:
            return
        # Resizing can push even a borderline aspect ratio into strip mode.
        # All frames in this stream have identical fitted dimensions.
        h, w = candidates.frames[ready[0]].shape[:2]
        if len(tile_boxes(w, h)) != 1:
            return
        batch = ready[:self.model.batch_size]
        if self.limit is not None and batch[-1] >= self.limit:
            self._prefetch(candidates, ready)
            return
        if len(batch) < self.model.batch_size:
            return
        frames = []
        for pos in batch:
            pixels = candidates.host(pos)
            item = Future()
            item.set_result(pixels)
            frames.append(item)
        self.positions.extend(batch)
        self.pending = self.model.video_score_executor.submit(
            self.model._score_selected_frames, frames, self.progress, self.stop, self.adult, self.deadline,
        )

    def offer_prepared(self, ready, order=None):
        """Submit at most one complete batch from a confirmed timeline prefix."""
        if self.blocked or (self.pending is not None and not self.pending.done()):
            return
        self._join()
        start = len(self.positions)
        if order is None:
            order = list(ready)
        if self.blocked or len(order) - start < self.model.batch_size or order[:start] != self.positions:
            return
        batch = order[start:start + self.model.batch_size]
        self.positions.extend(batch)
        self.pending = self.model.video_score_executor.submit(
            self.model._score_selected_frames, [ready[pos] for pos in batch],
            self.progress, self.stop, self.adult, self.deadline,
        )

    def finish(self, picks):
        self._join()
        if picks[:len(self.positions)] != self.positions:
            return [], False
        return self.scores, self.blocked

    def close(self):
        running = [job for job in self.prepared.values() if not job.cancel()]
        if self.pending is not None and not self.pending.cancel():
            running.append(self.pending)
        if running:
            wait_futures(running)


class _VideoProgress:
    __slots__ = ('durations', 'prepared', 'previous_features', 'scoring', 'stage', 'started', 'submitted', 'trial')

    def __init__(self, stage: str = 'queued'):
        self.stage = stage
        self.started = 0.0
        self.submitted = time.monotonic()
        self.previous_features = None
        self.durations = Counter()
        self.scoring = 'preprocess'
        self.prepared = {}
        self.trial = None


class NotSoSafetyScorer:
    """NotSoSafety calibrated vision scorer with single-thread GPU execution and lost watchdog."""

    def __init__(
        self,
        model_dir: str = '/models',
        *,
        batch_size: int = 8,
        device: str = 'cuda',
        verify_sha256: bool = True,
        video_decode_mode: Optional[str] = None,
        metrics=None,
        temporal=False,
        graphs=True,
    ) -> None:
        self.metrics = metrics
        self.memory_guard = None
        loaded = _load_network(model_dir, verify_sha256=verify_sha256, requested_device=device,
                               metrics=metrics, temporal=temporal, graphs=graphs)
        self.model_name: str = loaded['model_name']
        self.device: str = loaded['device']
        self.labels: list[str] = list(loaded['labels'])
        self.image_size: int = int(loaded['image_size'])
        self.block_rule: dict[str, Any] = dict(loaded['block_rule'])
        self._forward: Callable[[np.ndarray], np.ndarray] = loaded['forward']
        self._graph = loaded.get('graph')
        self.feature_graph = loaded.get('feature_graph')
        self.batch_size: int = max(1, int(batch_size))
        self.tile_batches = TileBatches(len(self.labels), int(os.getenv('NOTSOSAFETY_TILE_CACHE_SIZE', '32768')))
        raw_decode = os.getenv('NOTSOSAFETY_VIDEO_DECODE', 'auto') if video_decode_mode is None else video_decode_mode
        eff_decode = str(raw_decode).strip().lower()
        if eff_decode not in VALID_VIDEO_DECODE_MODES:
            raise ValueError(f'Invalid NOTSOSAFETY_VIDEO_DECODE: {eff_decode!r}')
        self.video_decode_mode: str = eff_decode
        self._nvdec_ok: Optional[bool] = None
        self.video_cuda = (
            self.device.startswith('cuda') and self.video_decode_mode != 'cpu'
            and os.getenv('NOTSOSAFETY_VIDEO_PIPELINE', '1') == '1'
        )

        self.video_overlap = True
        self.hybrid = HybridDecoder(_native)
        self.label_idx: dict[str, int] = {lbl: i for i, lbl in enumerate(self.labels)}
        self.explicit_labels: list[str] = list(self.block_rule['labels'])
        self.explicit_idx: list[int] = [self.label_idx[k] for k in self.explicit_labels]
        self.photo_idx: int = self.label_idx[self.block_rule['style_label']]
        self.style_cut: float = float(self.block_rule['style_cut'])
        self.photo_cut: float = float(self.block_rule['photo'])
        self.drawn_cut: float = float(self.block_rule['drawn'])

        # every forward pass goes through this one thread so CUDA/cuBLAS state stays bound to one thread
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='notsosafety-inference')
        self._inference_lock = threading.Lock()
        self._inference_active = False
        self._pending_images = deque()
        self._pending_video = deque()
        self.png_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix='notsosafety-png')
        self._video_stats_lock = threading.Lock()
        self._video_outcomes: Counter[str] = Counter()
        self._scan_counts: Counter[str] = Counter()
        self._video_stage_seconds: Counter[str] = Counter()
        self._active_videos: set[_VideoProgress] = set()
        # NVDEC runs on its own bounded executor so video decodes never starve 5 ms image /score or uvicorn /health
        self.video_max_inflight: int = max(1, int(os.getenv('NOTSOSAFETY_NVDEC_INFLIGHT', '2')))
        self.video_workers = min(2, self.video_max_inflight, max(1, int(os.getenv('NOTSOSAFETY_NVDEC_WORKERS', '1'))))
        self._surface_condition = threading.Condition()
        self._surface_units = 0
        self.video_executor = ThreadPoolExecutor(max_workers=self.video_workers, thread_name_prefix='notsosafety-nvdec')
        # A decoder may wait on its consumer, which in turn waits on the single
        # inference owner. Never schedule a consumer on either of those pools.
        self.video_score_executor = ThreadPoolExecutor(max_workers=self.video_workers, thread_name_prefix='notsosafety-tiles')
        self.video_slots = threading.BoundedSemaphore(self.video_max_inflight)
        # API-decoded animations share inference, but never reserve NVDEC surfaces.
        self.animation_slots = threading.BoundedSemaphore(self.video_max_inflight)
        self.video_busy_rejects: int = 0
        self.running_since: Optional[float] = None
        self.failures = 0
        self.last_failure = 0.0
        self.last_error: Optional[str] = None

    @property
    def stuck(self) -> bool:
        running_since = self.running_since
        return running_since is not None and LOST_AFTER_SECONDS < time.monotonic() - running_since

    @property
    def lost(self) -> bool:
        return self.stuck or LOST_AFTER_FAILURES <= self.failures

    @property
    def refusing(self) -> bool:
        failing = LOST_AFTER_FAILURES <= self.failures and time.monotonic() - self.last_failure < LOST_RETRY_SECONDS
        return self.stuck or failing

    def stats(self) -> dict[str, Any]:
        running_since = self.running_since
        return {
            'failures_in_row': self.failures,
            'graph': self._graph.stats() if self._graph else None,
            'last_error': self.last_error,
            'running_seconds': round(time.monotonic() - running_since, 1) if running_since is not None else None,
        }

    def session_run(self, inputs: np.ndarray, *, features=False) -> np.ndarray:
        self.running_since = time.monotonic()
        try:
            outputs = self._forward(inputs, with_features=True) if features else self._forward(inputs)
        except BaseException as error:
            self.failures += 1
            self.last_failure = time.monotonic()
            self.last_error = repr(error)[:500]
            raise
        finally:
            self.running_since = None
        self.failures = 0
        self.last_error = None
        return outputs

    def _drain_inference(self) -> None:
        """One CUDA owner, FIFO within each lane and round-robin between them.

        CPU fallback videos use /score too. With one FIFO a video can wait
        behind every fallback request once for *each* of its tile batches.
        """
        served_video = False
        while True:
            with self._inference_lock:
                if not self._pending_images and not self._pending_video:
                    self._inference_active = False
                    return
                video = bool(self._pending_video) and (not served_video or not self._pending_images)
                pending = self._pending_video if video else self._pending_images
                future, inputs, deadline, keys, submitted, features = pending.popleft()
            if not future.set_running_or_notify_cancel():
                continue
            try:
                lane = 'video' if video else 'images'
                wait = time.monotonic() - submitted
                if self.metrics is not None:
                    self.metrics.wait.labels(lane).observe(wait)
                _check_deadline(deadline)
                served_video = video

                def forward(batch):
                    if self.metrics is None:
                        return self.session_run(batch, features=features)
                    self.metrics.last_gpu_seconds = None
                    start = time.monotonic()
                    rows = self.session_run(batch, features=features)
                    self.metrics.forward(lane, len(batch), start, wait)
                    return rows

                if keys is None:
                    future.set_result(forward(inputs))
                else:
                    future.set_result(self.tile_batches.forward(inputs, keys, forward))
            except BaseException as error:
                future.set_exception(error)
            finally:
                del inputs, future, keys

    def run(
        self, inputs: np.ndarray, lost_check: bool = True, *, deadline: Optional[float] = None,
        keys: Optional[list[TileKey]] = None, features: bool = False,
    ) -> np.ndarray:
        _check_deadline(deadline)
        if features and (self.feature_graph is None or keys is not None or deadline is None):
            raise ValueError('Feature collection requires an uncached temporal batch with a deadline')
        future = Future()
        with self._inference_lock:
            pending = self._pending_images if deadline is None else self._pending_video
            pending.append((future, inputs, deadline, keys, time.monotonic(), features))
            if not self._inference_active:
                try:
                    self.executor.submit(self._drain_inference)
                except BaseException:
                    pending.pop()
                    raise
                self._inference_active = True
        while not future.done():
            timeout = LOST_POLL_SECONDS
            if deadline is not None:
                timeout = min(timeout, deadline - time.monotonic())
                if timeout <= 0:
                    future.cancel()
                    raise UnsupportedVideoDecode('nvdec_timeout')
            wait_futures((future,), timeout)
            if lost_check and not future.done() and self.stuck and (future.cancel() or not future.done()):
                raise ScorerLost('The scorer is not responding')
        return future.result()

    def warmup(self) -> None:
        self.run(np.zeros((1, 3, self.image_size, self.image_size), dtype=np.float32), lost_check=False)
        if self.video_cuda:
            try:
                from .video_cuda import kernels

                # The kernels specialize the tracker layout and thresholds.
                if (THUMB_W, THUMB_H, _FLASH_GRID_W, _FLASH_GRID_H, _FLASH_LUM_DELTA,
                        _FLASH_LUM_DARK_CAP, _FLASH_RED_DELTA, _FLASH_RED_RATIO,
                        _FLASH_RED_MIN_R) != (160, 96, 8, 6, 0.10, 0.80, 20.0, 0.80, 0.20):
                    raise RuntimeError('GPU tracker incompatible with configured flash analysis')
                _get_shared_cuda_handles()
                kernels()
            except (ImportError, OSError, RuntimeError, AttributeError) as err:
                logging.getLogger(__name__).warning('Using RGB video and CPU hazard analysis: %s', err)
                self.video_cuda = False

    def _predict_tiles(
        self, tiles: list[np.ndarray], batch_size: int, deadline: Optional[float] = None,
    ) -> np.ndarray:
        return self.tile_batches.predict(
            tiles, batch_size,
            lambda inputs, keys: self.run(inputs, deadline=deadline, keys=keys),
            lambda: _check_deadline(deadline),
        )

    def _score_frames(
        self, tiles: list[np.ndarray], slices: list[tuple[int, int, int]], count: int,
        batch_size: int, *, stop_on_flag: bool, scan_adult: bool, deadline: Optional[float] = None,
    ) -> list[Optional[dict[str, Any]]]:
        """Keep tile boundaries fixed and stop submitting batches after a confirmed block."""
        results = [None] * count
        if not tiles:
            return results
        if not stop_on_flag:
            probs = self._predict_tiles(tiles, batch_size, deadline)
            for index, start, end in slices:
                results[index] = self._summarize(probs[start:end].max(axis=0))
            return results

        from .vision_review import VisionFramePolicy

        # An unusually wide frame can span several forwards. Decide only
        # after pooling every tile belonging to that frame.
        probs = np.empty((len(tiles), len(self.labels)), dtype=np.float32)
        next_frame = 0
        for pos in range(0, len(tiles), batch_size):
            end = min(pos + batch_size, len(tiles))
            probs[pos:end] = self._predict_tiles(tiles[pos:end], batch_size, deadline)
            while next_frame < len(slices) and slices[next_frame][2] <= end:
                index, lo, hi = slices[next_frame]
                next_frame += 1
                result = self._summarize(probs[lo:hi].max(axis=0))
                results[index] = result
                if any(VisionFramePolicy.default_frame_status(result['scores'], scan_adult)):
                    with self._video_stats_lock:
                        self._scan_counts['blocking_hits'] += 1
                        self._scan_counts['skipped_frames'] += count - index - 1
                        self._scan_counts['skipped_tiles'] += len(tiles) - end
                    return results
        return results

    def _summarize(self, probs: np.ndarray) -> dict[str, Any]:
        if not np.isfinite(probs).all():
            raise ValueError('Non-finite probabilities from NotSoSafety model')
        is_photo = bool(probs[self.photo_idx] >= self.style_cut)
        threshold = self.photo_cut if is_photo else self.drawn_cut
        ex_scores = probs[self.explicit_idx]
        best_pos = int(np.argmax(ex_scores))
        top_score = float(ex_scores[best_pos])
        top_label = self.explicit_labels[best_pos]
        return {
            'scores': {label: float(probs[i]) for i, label in enumerate(self.labels)},
            'photo': is_photo,
            'explicit': bool(top_score >= threshold),
            'explicit_label': top_label,
            'explicit_score': top_score,
            'explicit_threshold': float(threshold),
        }

    def _nvdec_available(self) -> bool:
        if self._nvdec_ok is None:
            if self.video_decode_mode == 'cpu' or self.device.startswith('cpu'):
                self._nvdec_ok = False
            else:
                self._nvdec_ok = _detect_nvdec_available()
        return self._nvdec_ok

    def video_decode_info(self) -> dict[str, Any]:
        with self._inference_lock:
            waiting = {'images': len(self._pending_images), 'video': len(self._pending_video)}
        with self._video_stats_lock:
            active = Counter(job.stage for job in self._active_videos)
            return {
                'workers': self.video_workers,
                'mode': self.video_decode_mode,
                'nvdec_available': self._nvdec_available(),
                'gpu_analysis': self.video_cuda,
                'hybrid': self.hybrid.info(),
                'inflight_cap': self.video_max_inflight,
                'busy_fallbacks': self.video_busy_rejects,
                'outcomes': dict(self._video_outcomes),
                'scan_counts': dict(self._scan_counts),
                'stage_seconds': {k: round(v, 3) for k, v in self._video_stage_seconds.items()},
                'active_stage': next(iter(active), 'idle') if len(active) <= 1 else 'mixed',
                'active_stages': dict(active),
                'inference_waiting': waiting,
                'video_scoring': any(job.scoring == 'inference' for job in self._active_videos),
            }

    def _video_phase(self, job: _VideoProgress, stage: str, *, scoring: bool = False) -> None:
        # Charge overlapping work to the timeline or extraction until the decoder releases
        # its surfaces. Then measure only the remaining scoring and PNG tails.
        with self._video_stats_lock:
            if scoring:
                job.scoring = stage
                if job.stage in ('timeline', 'extract'):
                    return
            if stage == 'scoring':
                stage = job.scoring
            now = time.monotonic()
            if job in self._active_videos:
                self._video_stage_seconds[job.stage] += now - job.started
                job.durations[job.stage] += now - job.started
            if stage == 'idle':
                self._active_videos.discard(job)
            else:
                self._active_videos.add(job)
                job.stage = stage
                job.started = now

    def _reserve_surfaces(self, width: int, height: int, deadline: Optional[float]) -> int:
        # NVDEC allocates surfaces at the original resolution. Share the GPU
        # for two ordinary clips, serialize larger or unknown formats.
        units = 1 if 0 < width * height <= 1920 * 1080 else 2
        with self._surface_condition:
            timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
            if not self._surface_condition.wait_for(lambda: self._surface_units + units <= 2, timeout):
                raise UnsupportedVideoDecode('nvdec_timeout')
            _check_deadline(deadline)
            self._surface_units += units
        return units

    def _release_surfaces(self, units: int) -> None:
        with self._surface_condition:
            self._surface_units -= units
            self._surface_condition.notify_all()

    def _run_video(self, progress: _VideoProgress, *args, **kwargs) -> dict[str, Any]:
        if self.metrics is not None:
            self.metrics.wait.labels('decoder').observe(time.monotonic() - progress.submitted)
        self._video_phase(progress, 'timeline')
        try:
            result = self._decode_video_nvdec_sync(*args, progress=progress, **kwargs)
            if progress.trial is not None and result.get('vision_results'):
                self._video_phase(progress, 'temporal')
                progress.trial.finish(result, kwargs['stop_on_flag'], kwargs['scan_adult'])
                _check_deadline(kwargs['deadline'])
            return result
        finally:
            self._video_phase(progress, 'idle')
            if self.metrics is not None:
                for stage, seconds in progress.durations.items():
                    if stage == 'queued':
                        self.metrics.wait.labels('surfaces').observe(seconds)
                    else:
                        self.metrics.stage.labels(stage).observe(seconds)

    def score_animation(self, frames: list[bytes], timestamps: list[float], clip, *, stop_on_flag: bool):
        """Score the API's composited samples on their original clock, without a video transcode."""
        if not self.animation_slots.acquire(blocking=False):
            raise UnsupportedVideoDecode('animation_busy')
        try:
            deadline = time.monotonic() + NVDEC_TIMEOUT_SECONDS
            progress = _VideoProgress()
            progress.trial = clip
            self._video_phase(progress, 'preprocess')
            try:
                rows = self._score_selected_frames(frames, progress, stop_on_flag, True, deadline)
                self._video_phase(progress, 'temporal')
                clip.finish({'vision_results': rows, 'timestamps_s': timestamps}, stop_on_flag, True)
                _check_deadline(deadline)
                rows[0]['video_evidence'] = clip.payload
                return rows
            finally:
                self._video_phase(progress, 'idle')
        finally:
            self.animation_slots.release()

    def _temporal_features(self, tiles, progress, deadline):
        """Reuse only consecutive, byte-identical batches within one clip.

        Keep every timestamp and frame decision. Shape, row order and all RGB
        pixels must match. The ordinary result cache never stores embeddings.
        """
        pixels = np.stack(tiles)
        _check_deadline(deadline)
        previous = progress.previous_features
        if (previous is not None and pixels.shape == previous[0].shape
                and np.array_equal(pixels, previous[0])):
            if self.refusing:
                raise ScorerLost("Vision scorer unavailable")
            with self._video_stats_lock:
                self._scan_counts['reused_temporal_batches'] += 1
            return previous[1]
        progress.previous_features = None
        output = self.run(normalize_tiles(pixels), deadline=deadline, features=True)
        # A single bounded batch belongs to this request's progress object.
        if pixels.nbytes <= 4 << 20 and np.isfinite(output).all():
            progress.previous_features = (pixels, output)
        return output

    def _score_selected_frames(
        self, frames: list[Future] | list[bytes], progress: _VideoProgress, stop_on_flag: bool,
        scan_adult: bool, deadline: Optional[float],
    ) -> list[Optional[dict[str, Any]]]:
        """Consume CPU frames in timeline order, retaining only one tile batch."""
        results = [None] * len(frames)
        tiles = []
        owners = []
        pooled = []
        skipped_frames = None
        skipped = 0

        for index, frame in enumerate(frames):
            _check_deadline(deadline)
            cpu_tile = prepared = None
            if isinstance(frame, bytes):
                if skipped_frames is not None:
                    break
                image = _decode_rgb(frame)
                boxes = tile_boxes(*image.size)
            else:
                # A stalled native read must not pin a scoring worker beyond its deadline.
                try:
                    timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
                    arr = frame.result(timeout)
                except TimeoutError as error:
                    raise UnsupportedVideoDecode('nvdec_timeout') from error
                if isinstance(arr, Prepared):
                    arr, cpu_tile = arr
                boxes = tile_boxes(arr.shape[1], arr.shape[0])
                if skipped_frames is not None:
                    skipped += len(boxes)
                    continue
                prepared = progress.prepared.get(index) if len(boxes) == 1 else None
                image = None if prepared is not None or cpu_tile is not None else Image.fromarray(arr)
            for pos, box in enumerate(boxes):
                _check_deadline(deadline)
                if cpu_tile is not None:
                    tiles.append(cpu_tile)
                elif prepared is not None:
                    tiles.append(prepared.result())
                else:
                    crop = image if box == (0, 0, *image.size) else image.crop(box)
                    tiles.append(_letterbox_pixels(crop, self.image_size))
                last = pos == len(boxes) - 1
                owners.append((index, last))
                if len(tiles) < self.batch_size and not (last and index == len(frames) - 1):
                    continue

                # A failed extraction cancels all unfilled promises.
                if not isinstance(frames[-1], bytes) and frames[-1].cancelled():
                    return results
                self._video_phase(progress, 'inference', scoring=True)
                if progress.trial is None:
                    probs = self._predict_tiles(tiles, self.batch_size, deadline)
                else:
                    probs = self._temporal_features(tiles, progress, deadline)
                self._video_phase(progress, 'preprocess', scoring=True)
                for (owner, complete), row in zip(owners, probs):
                    pooled.append(row)
                    if not complete:
                        continue
                    if progress.trial is None:
                        result = self._summarize(np.max(pooled, axis=0))
                    else:
                        # Keep features on the selected row so discarded prefixes,
                        # decoder retries and partial batches cannot shift the timeline.
                        n = len(self.labels)
                        values = np.stack(pooled)
                        result = self._summarize(values[:, :n].max(axis=0))
                        result['_trial'] = (values[:, 2*n:].mean(axis=0), values[:, n:2*n].max(axis=0))
                    results[owner] = result
                    pooled.clear()
                    if stop_on_flag and _stop_video_frame(progress, result['scores'], scan_adult):
                        skipped = len(boxes) - pos - 1
                        skipped_frames = len(frames) - owner - 1
                        break
                owners.clear()
                tiles.clear()
                if skipped_frames is not None:
                    break
        if skipped_frames is not None:
            with self._video_stats_lock:
                self._scan_counts['blocking_hits'] += 1
                self._scan_counts['skipped_frames'] += skipped_frames
                self._scan_counts['skipped_tiles'] += skipped
        return results

    def _decode_video_nvdec_sync(
        self,
        buffer: bytes,
        *,
        progress: _VideoProgress,
        max_frames: int,
        max_edge: int,
        score_frames: bool,
        stop_on_flag: bool = False,
        scan_adult: bool = True,
        compact: bool = False,
        deadline: Optional[float] = None,
    ) -> dict[str, Any]:
        """Run single-pass streaming NVDEC + ITU-R BT.1702 flashing + adaptive pick (+ optional s1-v5.1 scoring)."""
        import PyNvVideoCodec as nvvc
        import torch

        _check_deadline(deadline)
        compact = compact and score_frames
        encoded: list[Future] = []
        selected: list[Future] = []
        scoring = None
        prefix = None
        dmx = None
        dec = None
        candidates = _CandidateFrames()
        nv_stream = None
        surface_units = 0
        tmp_path = _write_video_temp(buffer)
        try:
            cu_ctx, _ = _get_shared_cuda_handles()
            nv_stream = torch.cuda.Stream()
            cu_stream = int(nv_stream.cuda_stream)
            try:
                dmx = nvvc.CreateDemuxer(filename=tmp_path)
            except Exception as err:
                raise UnsupportedVideoDecode(f'demuxer_unsupported: {err}') from err

            meta_w = int(dmx.Width()) if callable(getattr(dmx, 'Width', None)) else 0
            meta_h = int(dmx.Height()) if callable(getattr(dmx, 'Height', None)) else 0
            meta_fps_raw = float(dmx.FrameRate()) if callable(getattr(dmx, 'FrameRate', None)) else 0.0
            meta_dur = 0.0
            meta_frames = 0
            if callable(getattr(dmx, 'Duration', None)):
                try:
                    meta_dur = max(0.0, float(dmx.Duration()))
                except Exception:
                    meta_dur = 0.0
            if meta_fps_raw > 0.0 and meta_dur > 0.0:
                meta_frames = max(1, int(round(meta_dur * meta_fps_raw)))

            check_fps = meta_fps_raw if (0.0 < meta_fps_raw <= 240.0) else 0.0
            reasons = _check_video_crasher_metadata(
                meta_w, meta_h, duration_s=meta_dur, frame_count=meta_frames or 1, fps=meta_fps_raw,
            )
            if reasons:
                return {'crasher_reasons': reasons}

            if self.video_workers > 1:
                self._video_phase(progress, 'queued')
                surface_units = self._reserve_surfaces(meta_w, meta_h, deadline)
                self._video_phase(progress, 'timeline')
            timer = None
            if self.metrics is not None:
                from .vision_metrics import StreamTimer

                timer = StreamTimer(self.metrics, torch)
            gpu = None
            packet_count = None
            if self.video_cuda:
                from .video_cuda import Analyzer, native_index

                with torch.cuda.stream(nv_stream):
                    gpu = Analyzer(_get_srgb_lut(), timer)
                packet_count = native_index(
                    tmp_path, dmx, nvvc.__version__, lambda: _check_deadline(deadline), CRASHER_MAX_FRAMES,
                )
            native = packet_count is not None
            native_fps = check_fps if check_fps > 0.0 else 24.0
            long_video = meta_dur > VIDEO_PRE_FPS_THRESHOLD_S
            flash_fps = min(24.0, max(8.0, native_fps)) if long_video else min(24.0, max(1.0, native_fps))
            scene_fps = min(4.0, max(2.0, 1800.0 / max(1.0, meta_dur))) if long_video else flash_fps
            flash_step = 1.0 / flash_fps
            scene_step = 1.0 / max(1.0, scene_fps)
            flash_limit_s = 60.0 if long_video else float('inf')

            if native and self.hybrid.eligible(meta_w, meta_h, packet_count, check_fps, max_edge, compact):
                if self.hybrid.slots.acquire(blocking=False):
                    try:
                        return self.hybrid.scan(
                            self, tmp_path, progress=progress, fps=native_fps, count=packet_count,
                            flash_step=flash_step, scene_step=scene_step, flash_limit=flash_limit_s,
                            long_video=long_video, max_frames=max_frames, stop=stop_on_flag,
                            adult=scan_adult, deadline=deadline,
                        )
                    except RetryNVDEC as error:
                        # Never reuse provisional CPU scores after an eligibility failure.
                        _check_deadline(deadline)
                        self._video_phase(progress, 'timeline')
                        with self._video_stats_lock:
                            self._scan_counts[f'hybrid_fallback_{error}'] += 1
                    finally:
                        self.hybrid.slots.release()
                else:
                    with self._video_stats_lock:
                        self._scan_counts['hybrid_busy'] += 1

            def _release_decoder():
                nonlocal dec, dmx
                dec = None
                dmx = None

            def _open_frames():
                nonlocal dec, dmx
                if dmx is None:
                    # A failed decoder may have consumed several header packets.
                    try:
                        dmx = nvvc.CreateDemuxer(filename=tmp_path)
                    except Exception as err:
                        raise UnsupportedVideoDecode(f'demuxer_unsupported: {err}') from err
                    _check_deadline(deadline)
                try:
                    codec = dmx.GetNvCodecId()
                except Exception as err:
                    raise UnsupportedVideoDecode(f'decoder_unsupported: {err}') from err
                try:
                    dec = nvvc.CreateDecoder(
                        gpuid=0,
                        codec=codec,
                        cudacontext=cu_ctx,
                        cudastream=cu_stream,
                        usedevicememory=True,
                        outputColorType=nvvc.OutputColorType.NATIVE if native else nvvc.OutputColorType.RGBP,
                    )
                except Exception as err:
                    if _decoder_memory_error(err):
                        raise _DecoderAllocation('nvdec_memory') from err
                    raise UnsupportedVideoDecode(f'decoder_unsupported: {err}') from err
                for pkt in dmx:
                    _check_deadline(deadline)
                    try:
                        yield from dec.Decode(pkt)
                    except nvvc.PyNvVCExceptionUnsupported:
                        raise
                    except nvvc.PyNvVCException as err:
                        # Surface allocation can be lazy. Never retry general CUDA
                        # errors from Decode, even before the first frame.
                        if _decoder_memory_error(err, creation_only=True):
                            raise _DecoderAllocation('nvdec_memory') from err
                        raise

            analysis = _ThumbnailAnalysis(gpu=gpu is not None)
            if score_frames and gpu is not None and self.video_overlap:
                prefix = _PrefixScoring(self, progress, stop_on_flag, scan_adult, deadline)
            frame_edge = max_edge
            cand_times: list[float] = []
            scene_scores: list[float] = []
            pending_thumbs: list[tuple[float, bool, Any, Any]] = []
            pending_bytes = 0
            baseline: Optional[set[int]] = None
            min_gap = 1
            if native:
                baseline, min_gap = _baseline_from_count(packet_count, native_fps, scene_step, max_frames)
            first_dims: Optional[tuple[int, int]] = None
            next_flash_t = 0.0
            next_scene_t = 0.0
            total_seen = 0

            def _keep_candidate(pos: int, score: float) -> bool:
                if baseline is None or pos in baseline:
                    return True
                return (
                    score >= VIDEO_SCENE_THRESHOLD * VIDEO_SCENE_SCALE
                    and all(abs(pos - ref) >= min_gap for ref in baseline)
                )

            def _flush_thumbs() -> None:
                nonlocal pending_bytes, baseline, min_gap
                if not pending_thumbs:
                    return
                _check_deadline(deadline)
                with torch.cuda.stream(nv_stream):
                    if gpu is not None:
                        diffs = list(analysis.gpu_batch(gpu, pending_thumbs))
                    else:
                        stacked = torch.stack([it[2] for it in pending_thumbs], dim=0)
                        host = stacked.permute(0, 2, 3, 1).contiguous().cpu().numpy()
                        diffs = [analysis.push(arr, ts, fl, pixels is not None)
                                 for (ts, fl, _, pixels), arr in zip(pending_thumbs, host, strict=True)]
                if timer:
                    timer.collect()
                if baseline is None and candidates.device_bytes + pending_bytes > _CandidateFrames.DEVICE_LIMIT:
                    # No additional video decode. Count compressed packets lazily,
                    # since small clips never need an index. Drop earlier non-cuts.
                    try:
                        indexer = nvvc.CreateDemuxer(filename=tmp_path)
                        baseline, min_gap = _forecast_baseline(
                            indexer, native_fps, scene_step, max_frames, deadline,
                        )
                        del indexer
                    except UnsupportedVideoDecode:
                        raise
                    except Exception as error:
                        raise UnsupportedVideoDecode('candidate_index_failed') from error
                    for pos, score in enumerate(scene_scores):
                        if not _keep_candidate(pos, score):
                            candidates.device_bytes -= candidates.frames.pop(pos).numel()
                with torch.cuda.stream(nv_stream):
                    for (ts_i, _, _, pixels), diff in zip(pending_thumbs, diffs, strict=True):
                        if pixels is not None:
                            pos = len(cand_times)
                            if _keep_candidate(pos, diff):
                                if timer and gpu is not None:
                                    resize_start = timer.start('resize', every=8)
                                if native:
                                    pixels = gpu.rgb(pixels, meta_h, meta_w)
                                if gpu is not None:
                                    pixels = _fit_candidate(pixels, frame_edge)
                                    if timer:
                                        timer.stop('resize', resize_start)
                                candidates.add(pos, pixels)
                            cand_times.append(ts_i)
                            scene_scores.append(diff)
                    if prefix is not None and baseline is not None:
                        prefix.offer(candidates, baseline, len(cand_times))
                pending_thumbs.clear()
                pending_bytes = 0

            with torch.cuda.stream(nv_stream):
                guard = self.memory_guard
                if guard is not None and deadline is not None:
                    frames = _start_decoder(_open_frames, _release_decoder, guard, deadline)
                else:
                    frames = _open_frames()
                with closing(frames):
                    for frame in frames:
                        t_gpu = torch.from_dlpack(frame)
                        if native:
                            if (t_gpu.dtype != torch.uint8 or t_gpu.shape != (meta_h * 3 // 2, meta_w)
                                    or t_gpu.stride(1) != 1 or frame.format != nvvc.Pixel_Format.NV12):
                                raise UnsupportedVideoDecode('unexpected_nv12_layout')
                            fh, fw = meta_h, meta_w
                        else:
                            _, fh, fw = t_gpu.shape
                        if fw <= 0 or fh <= 0 or max(fw, fh) > CRASHER_MAX_SIDE or fw * fh > CRASHER_MAX_PIXELS:
                            return {'crasher_reasons': ['mid_stream_extreme_dimensions']}
                        if first_dims is None:
                            first_dims = (int(fw), int(fh))
                            d_reasons = _check_video_crasher_metadata(int(fw), int(fh), duration_s=meta_dur, frame_count=meta_frames or 1)
                            if d_reasons:
                                return {'crasher_reasons': d_reasons}
                        elif (int(fw), int(fh)) != first_dims:
                            raise UnsupportedVideoDecode('mid_stream_resize')

                        if total_seen == 0:
                            long_s, short_s = max(fw, fh), max(1, min(fw, fh))
                            if score_frames and long_s > MAX_ASPECT * short_s:
                                prefix = None
                                strip = round(VISION_TILE_SHORT_EDGE * long_s / short_s)
                                frame_edge = max(max_edge, min(VISION_MAX_STRIP_EDGE, max(VISION_MAX_EDGE, strip)))
                        ts = total_seen / native_fps
                        do_fl = ts <= flash_limit_s + 1e-6 and ts + 1e-6 >= next_flash_t
                        do_sc = (ts + 1e-6 >= next_scene_t) if long_video else do_fl
                        if do_fl:
                            next_flash_t = ts + flash_step
                        if do_sc and long_video:
                            next_scene_t = ts + scene_step
                        if do_fl or do_sc:
                            if timer:
                                thumb_start = timer.start('thumbnail', every=16)
                            if native:
                                # Sample the identical strided RGB input without converting the entire surface.
                                import torch.nn.functional as F

                                sub = gpu.rgb(t_gpu, fh, fw, max(1, fh // (THUMB_H * 2)), max(1, fw // (THUMB_W * 2)))
                                thumb_t = F.interpolate(sub[None].half(), size=(THUMB_H, THUMB_W),
                                                        mode='bilinear', align_corners=False)[0].byte()
                            else:
                                thumb_t = _gpu_thumb_chw_u8(t_gpu, THUMB_H, THUMB_W)
                            if timer:
                                timer.stop('thumbnail', thumb_start)
                            pixels = None
                            if do_sc:
                                # NVDEC reuses the surface. Hold an owned copy only through the current batch.
                                pixels = t_gpu.clone() if gpu is not None else _fit_candidate(t_gpu, frame_edge)
                                pending_bytes += pixels.numel()
                            pending_thumbs.append((ts, do_fl, thumb_t, pixels))
                            if len(pending_thumbs) >= 64 or pending_bytes >= 32 << 20:
                                _flush_thumbs()
                        total_seen += 1

            _flush_thumbs()
            del dec, dmx
            dec = None
            dmx = None

            if total_seen == 0:
                raise UnsupportedVideoDecode('decoded_zero_frames')

            flashing_dict = analysis.summarize()
            picked_pos = _select_timeline_indices(cand_times, scene_scores, max_frames=max_frames)
            picked_ts = [round(float(cand_times[p]), 3) for p in picked_pos]
            if not picked_pos:
                raise UnsupportedVideoDecode('no_frames_selected')

            _check_deadline(deadline)
            self._video_phase(progress, 'extract')
            picked_arrays: list[np.ndarray] = []
            if not candidates.frames.keys() >= set(picked_pos):
                raise UnsupportedVideoDecode('incomplete_candidate_frames')
            early, blocked = prefix.finish(picked_pos) if prefix else ([], False)
            if gpu is not None:
                with self._video_stats_lock:
                    self._scan_counts['gpu_timelines'] += 1
                    self._scan_counts['native_timelines'] += int(native)
                    self._scan_counts['overlapped_frames'] += len(early)
                    if blocked:
                        self._scan_counts['skipped_tiles'] += len(picked_pos) - len(early)
                        self._scan_counts['skipped_frames'] += len(picked_pos) - len(early)
            if score_frames and not blocked and len(early) < len(picked_pos):
                if prefix is not None:
                    progress.prepared = {
                        i: prefix.prepared[p] for i, p in enumerate(picked_pos[len(early):]) if p in prefix.prepared
                    }
                    with self._video_stats_lock:
                        self._scan_counts['prefetched_frames'] += len(progress.prepared)
                selected = [Future() for _ in picked_pos[len(early):]]
                scoring = self.video_score_executor.submit(
                    self._score_selected_frames, selected, progress, stop_on_flag, scan_adult, deadline,
                )
            for index, pos in enumerate(picked_pos):
                _check_deadline(deadline)
                with torch.cuda.stream(nv_stream):
                    arr = candidates.read(pos)
                if scoring is not None and index >= len(early):
                    if scoring.done():
                        scoring.result()
                    selected[index - len(early)].set_result(arr)
                picked_arrays.append(arr)
                if not compact:
                    encoded.append(self.png_executor.submit(_encode_frame, arr, max_edge, deadline))
            candidates.frames.clear()
            if timer:
                timer.collect()

            vision_results = None
            if score_frames:
                self._video_phase(progress, 'scoring')
                tail = scoring.result() if scoring is not None else [None] * (len(picked_pos) - len(early))
                vision_results = early + tail

            self._video_phase(progress, 'png')
            indices = list(range(len(picked_arrays)))
            if compact and vision_results is not None:
                indices = self._preview_indices(vision_results, scan_adult, hasattr(progress.trial, 'payload'))
                for index in indices:
                    _check_deadline(deadline)
                    encoded.append(self.png_executor.submit(_encode_frame, picked_arrays[index], max_edge, deadline))
                with self._video_stats_lock:
                    self._scan_counts['skipped_pngs'] += len(picked_arrays) - len(indices)
            frames_b64 = [None] * len(picked_arrays)
            for index, job in zip(indices, encoded):
                _check_deadline(deadline)
                frames_b64[index] = job.result()
            _check_deadline(deadline)

            return {
                'decode_backend': 'nvdec',
                **({'compact': True} if compact else {}),
                'frames_b64': frames_b64,
                'timestamps_s': picked_ts,
                'flashing': flashing_dict,
                'vision_results': vision_results,
            }
        except nvvc.PyNvVCExceptionUnsupported as error:
            # NVDEC can discover an unsupported profile on the first packet.
            # Use the normal FFmpeg fallback instead of reporting a server error.
            raise UnsupportedVideoDecode('unsupported_codec') from error
        except nvvc.PyNvVCException as error:
            if _decoder_memory_error(error):
                raise UnsupportedVideoDecode('nvdec_memory') from error
            raise
        except torch.OutOfMemoryError as error:
            raise UnsupportedVideoDecode('nvdec_memory') from error
        finally:
            if prefix is not None:
                prefix.close()
            # Wake the consumer on every extraction failure. Join before
            # returning the slot so it cannot outlive its decoder request.
            if scoring is not None and not scoring.done():
                for frame in reversed(selected):
                    frame.cancel()
                wait_futures((scoring,))
            for job in encoded:
                job.cancel()
            candidates.frames.clear()
            if dec is not None:
                del dec
            if dmx is not None:
                del dmx
            if nv_stream is not None:
                del nv_stream
            if surface_units:
                self._release_surfaces(surface_units)
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    @staticmethod
    def _preview_indices(results: list[Optional[dict]], scan_adult: bool, temporal: bool = False) -> list[int]:
        """Only the two shadow previews need PNGs. Preserve their original positions."""
        from .vision_review import VisionFramePolicy, shadow_frame_indices

        flagged = []
        scanned = 0
        for index, result in enumerate(results):
            if result is None:
                break
            scanned += 1
            if VisionFramePolicy.default_frame_status(result['scores'], scan_adult)[0]:
                flagged.append(index)
        picks = shadow_frame_indices(scanned, flagged)
        if temporal and flagged:
            # The CPU head runs after preview encoding. A cleared weak flag
            # needs the same independent OCR coverage as an ordinary clear.
            picks = sorted(set(picks) | set(shadow_frame_indices(scanned, [])))
        return picks

    def decode_video(
        self,
        buffer: bytes,
        *,
        max_frames: int = 120,
        max_edge: int = 1024,
        score_frames: bool = False,
        stop_on_flag: bool = False,
        scan_adult: bool = True,
        compact: bool = False,
        trial=None,
    ) -> dict[str, Any]:
        """Decode (and optionally score) a video on the bounded NVDEC executor without starving /score or /health."""
        if trial is not None and (not score_frames or self.feature_graph is None):
            raise ValueError('Temporal diagnostics unavailable')
        if self.video_decode_mode == 'cpu':
            raise UnsupportedVideoDecode('video decode disabled (mode=cpu)')
        if not self._nvdec_available():
            raise UnsupportedVideoDecode('NVDEC unavailable')
        if not buffer:
            raise UnsupportedVideoDecode('Empty video buffer')
        submitted_at = time.monotonic()
        deadline = submitted_at + NVDEC_TIMEOUT_SECONDS
        if not self.video_slots.acquire(blocking=False):
            with self._video_stats_lock:
                self.video_busy_rejects += 1
            if self.metrics is not None:
                self.metrics.outcomes.labels('busy').inc()
            raise UnsupportedVideoDecode('nvdec_busy')
        try:
            progress = _VideoProgress()
            progress.trial = trial
            future = self.video_executor.submit(
                self._run_video, progress, buffer, max_frames=max_frames, max_edge=max_edge,
                score_frames=score_frames, deadline=deadline, stop_on_flag=stop_on_flag,
                scan_adult=scan_adult, compact=compact,
            )
        except BaseException:
            self.video_slots.release()
            raise
        # Running native code cannot be cancelled. Keep the slot until cleanup
        # actually finishes, even when we already returned the fallback response.
        future.add_done_callback(lambda _: self.video_slots.release())
        outcome = 'error'
        result = {}
        try:
            wait_futures((future,), min(NVDEC_QUEUE_SECONDS, NVDEC_TIMEOUT_SECONDS))
            if not future.done() and future.cancel():
                _check_deadline(deadline)
                outcome = 'queue_full'
                with self._video_stats_lock:
                    self.video_busy_rejects += 1
                raise UnsupportedVideoDecode('nvdec_busy')
            if not future.done():
                wait_futures((future,), max(0.0, deadline - time.monotonic()))
            if not future.done():
                raise UnsupportedVideoDecode('nvdec_timeout')
            result = future.result()
            _check_deadline(deadline)
            outcome = 'crasher' if result.get('crasher_reasons') else 'ok'
            return result
        except UnsupportedVideoDecode as error:
            if str(error) == 'nvdec_timeout':
                with self._video_stats_lock:
                    outcome = 'timeout_' + progress.stage
            elif str(error) == 'nvdec_memory':
                outcome = 'memory'
            elif outcome != 'queue_full':
                outcome = 'unsupported'
            raise
        finally:
            with self._video_stats_lock:
                self._video_outcomes[outcome] += 1
            if self.metrics is not None:
                self.metrics.outcomes.labels(outcome).inc()
                rows = result.get('vision_results') or []
                self.metrics.request('video', submitted_at, 'ok' if outcome == 'ok' else 'fallback',
                                     len(result.get('timestamps_s', [])), sum(row is not None for row in rows))

    def score_rgb(self, images: Sequence[Image.Image]):
        """Score already oriented SDK frames without re-encoding or a second decode."""
        tiles, slices = [], []
        for index, image in enumerate(images):
            w, h = image.size
            if (min(w, h) <= 0 or w*h > MAX_PIXELS or max(w, h) > MAX_SIDE
                    or max(w, h) > min(w, h) * MAX_STRIP_ASPECT):
                raise ValueError("Unsupported image dimensions")
            start = len(tiles)
            tiles.extend(_rgb_tiles(image.convert("RGB"), self.image_size))
            slices.append((index, start, len(tiles)))
        return self._score_frames(tiles, slices, len(images), self.batch_size,
                                  stop_on_flag=False, scan_adult=True)

    def close(self):
        """Drain producers before the executors they submit work to."""
        for pool in (self.video_executor, self.hybrid.pool, self.video_score_executor,
                     self.png_executor, self.executor):
            pool.shutdown(wait=True)

    def score(
        self, buffers: list[bytes], batch_size: Optional[int] = None, *,
        stop_on_flag: bool = False, scan_adult: bool = True,
    ) -> list[Optional[dict[str, Any]]]:
        """Score one or more image buffers; returns None for undecodable images without failing the batch."""
        tiles: list[np.ndarray] = []
        image_slices: list[tuple[int, int, int]] = []

        decoded: dict[bytes, list[np.ndarray]] = {}
        for index, buffer in enumerate(buffers):
            if buffer not in decoded:
                try:
                    decoded[buffer] = _decode_tile_pixels(buffer, self.image_size)
                except Exception:
                    decoded[buffer] = []
            img_tiles = decoded[buffer]
            if not img_tiles:
                continue
            start = len(tiles)
            tiles.extend(img_tiles)
            image_slices.append((index, start, len(tiles)))

        bs = max(1, int(batch_size or self.batch_size))
        return self._score_frames(
            tiles, image_slices, len(buffers), bs, stop_on_flag=stop_on_flag, scan_adult=scan_adult,
        )
