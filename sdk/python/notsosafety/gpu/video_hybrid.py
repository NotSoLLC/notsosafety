"""Bounded software AVC decode feeding the same CUDA classifier as NVDEC.

Only the verified 720p grids are eligible. The original NVDEC path remains
available if the format changes, the index disagrees or admission is busy.
"""

from __future__ import annotations

import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image


class RetryNVDEC(Exception):
    """Discard incomplete results and use the reference decoder within the original deadline."""


class Prepared(NamedTuple):
    pixels: np.ndarray
    tile: np.ndarray


def _setting(name, default, low, high):
    value = int(os.getenv('NOTSOSAFETY_HYBRID_' + name, str(default)))
    if not low <= value <= high:
        raise ValueError(f'NOTSOSAFETY_HYBRID_{name} must be in [{low}, {high}]')
    return value


def _cpu_capacity():
    """Bound decoder parallelism by affinity and the Linux container's CPU quota."""
    try:
        capacity = len(os.sched_getaffinity(0))
        quota, period = Path('/sys/fs/cgroup/cpu.max').read_text().split()
        if quota != 'max':
            capacity = min(capacity, max(1, int(quota) // int(period)))
        return capacity
    except (AttributeError, OSError, ValueError, ZeroDivisionError):
        return None


class _CutPrefetch:
    """Guess likely picks only once each time bucket has closed.

    This never selects frames for classification. The final native selector
    resolves cross-bucket conflicts and reallocates any unspent budget.
    """

    def __init__(self, baseline, gap, budget):
        self.remaining = min(48, max(0, budget - len(baseline)))
        self.end = max(baseline, default=0)
        self.gap = gap
        self.buckets = min(16, max(4, self.remaining))
        self.bucket = 0
        self.candidates = []

    def offer(self, pos, score):
        if not self.remaining or not self.end:
            return []
        bucket = min(self.buckets - 1, int(pos / self.end * self.buckets))
        picks = []
        if bucket != self.bucket:
            count, extra = divmod(self.remaining, self.buckets)
            limit = count + (self.bucket < extra)
            for _, idx in sorted(self.candidates):
                if len(picks) >= limit:
                    break
                if all(abs(idx - earlier) >= self.gap for earlier in picks):
                    picks.append(idx)
            self.candidates.clear()
            self.bucket = bucket
        self.candidates.append((-score, pos))
        return picks


class _CutPrefix:
    """Bound how many of the closed buckets' picks can still change."""

    def __init__(self, native, baseline, gap, budget, threshold):
        self.choose = native.video_scene_spikes
        self.base = sorted(baseline)
        self.end = max(baseline, default=0)
        self.gap = gap
        self.threshold = threshold
        self.remaining = min(budget, self.end + 1) - len(baseline)
        self.buckets = min(16, max(4, self.remaining))
        self.closed = 0
        self.order = []

    def bucket(self, pos):
        return min(self.buckets - 1, int(pos / self.end * self.buckets))

    def advance(self, scores, saved):
        if self.remaining <= 0 or not self.end:
            return
        # Wait until the next bucket's guard band is known. A cut across
        # this boundary could otherwise displace an earlier round's pick.
        closed = self.bucket(max(0, len(scores) - self.gap))
        if closed <= self.closed:
            return
        self.closed = closed
        boundary = math.ceil(closed * self.end / self.buckets)
        while self.bucket(boundary) < closed:
            boundary += 1
        left = next((i for i in range(boundary - 1, boundary - self.gap, -1) if i in saved), None)
        if left is not None and any(i in saved for i in range(boundary, left + self.gap)):
            return
        # With no cross-boundary conflicts, unknown buckets can only
        # shorten the exact native round-robin sequence for closed buckets.
        padded = scores[:boundary] + [0.0] * (self.end + 1 - boundary)
        picks = self.choose(padded, self.base, self.remaining, self.gap, self.threshold)
        limit = boundary
        previous = -1
        spent = 0
        for i, pos in enumerate(picks, 1):
            bucket = self.bucket(pos)
            if bucket <= previous:
                # Each open bucket may consume one slot per completed round.
                spent += self.buckets - closed
            previous = bucket
            if i + spent > self.remaining:
                limit = min(limit, pos)
        self.order = sorted(i for i in self.base + picks if i < limit)


class HybridDecoder:
    def __init__(self, native):
        self.workers = _setting('WORKERS', 0, 0, 2)
        self.threads = _setting('THREADS', 16, 1, 32)
        self.burst_threads = _setting('BURST_THREADS', self.threads, 1, 32)
        self.workload = bool(_setting('WORKLOAD', 0, 0, 1))
        self.cut_overlap = bool(_setting('CUT_OVERLAP', 0, 0, 1)) and hasattr(native, 'video_scene_spikes')
        self.native = native
        self.prep_threads = _setting('PREP_THREADS', 6, 1, 12)
        self.min_seconds = _setting('MIN_SECONDS', 90, 0, 86400)
        self.render = getattr(native, 'video_yuv420_720', None)
        self.avx512 = bool(getattr(native, 'VIDEO_THUMBNAIL_AVX512', False))
        self.fused = hasattr(getattr(native, 'VideoSafetyTracker', None), 'push_yuv420_720')
        self.available = bool(self.workers and self.render and hasattr(native, 'VideoSafetyTracker'))
        self.slots = threading.BoundedSemaphore(self.workers)
        self.pool = ThreadPoolExecutor(max_workers=self.prep_threads, thread_name_prefix='video-prepare')

    def info(self):
        return {
            'available': self.available,
            'workers': self.workers,
            'threads': self.threads,
            'burst_threads': self.burst_threads,
            'workload': self.workload,
            'cut_overlap': self.cut_overlap,
            'avx512': self.avx512,
            'fused': self.fused,
            'prep_threads': self.prep_threads,
            'min_seconds': self.min_seconds,
        }

    def decoder_threads(self, codec=None, fps=0):
        # FFmpeg fixes the pool size at codec open. Re-evaluate for each video.
        capacity = _cpu_capacity()
        if not capacity:
            return self.threads
        base = min(capacity, self.threads)
        if (self.workload and codec is not None and not codec.has_b_frames
                and 0 < fps <= 30 and 0 < (codec.bit_rate or 0) <= 2_000_000):
            return base
        try:
            load = os.getloadavg()[0]
        except (AttributeError, OSError):
            return base
        # Reserve the shared preparation pool and room for a second configured job.
        if self.burst_threads > base and capacity - load >= self.burst_threads * self.workers + self.prep_threads:
            return self.burst_threads
        return base

    def eligible(self, width, height, count, fps, edge, compact):
        return (
            self.available
            and compact
            and (width, height, edge) == (1280, 720, 1024)
            and fps > 0
            and count >= fps * self.min_seconds
        )

    @staticmethod
    def _planes(frame):
        planes = frame.planes
        if len(planes) != 3 or any(not 0 < p.line_size <= 4096 for p in planes):
            raise RetryNVDEC('layout')
        return (*(np.frombuffer(p, np.uint8) for p in planes), [p.line_size for p in planes])

    def pixels(self, frame, thumb):
        try:
            rgb = self.render(*self._planes(frame), thumb)
        except (ValueError, BufferError) as exc:
            raise RetryNVDEC('layout') from exc
        return rgb.reshape((96, 160, 3) if thumb else (576, 1024, 3))

    def _analyze(self, tracker, frame, ts, flash, scene):
        if not self.fused:
            return tracker.push(self.pixels(frame, True), ts, flash, scene)
        try:
            diff = tracker.tracker.push_yuv420_720(*self._planes(frame), flash, scene)
        except (ValueError, BufferError) as exc:
            raise RetryNVDEC('layout') from exc
        if flash:
            tracker.flash_times.append(ts)
        return diff

    def scan(
        self,
        model,
        path,
        *,
        progress,
        fps,
        count,
        flash_step,
        scene_step,
        flash_limit,
        long_video,
        max_frames,
        stop,
        adult,
        deadline,
    ):
        import av

        from . import scorer as s

        tracker = s._ThumbnailAnalysis()
        if tracker.tracker is None:
            raise RetryNVDEC('tracker')
        baseline, gap = s._baseline_from_count(count, fps, scene_step, max_frames)
        cuts = _CutPrefetch(baseline, gap, max_frames)
        stable = None
        if self.cut_overlap and model.video_overlap:
            stable = _CutPrefix(self.native, baseline, gap, max_frames, s.VIDEO_SCENE_THRESHOLD * s.VIDEO_SCENE_SCALE)
        times, scores, saved, ready = [], [], {}, {}
        prefix = s._PrefixScoring(model, progress, stop, adult, deadline)
        buffered = 0
        next_flash = next_scene = 0.0
        total = thumbs = 0
        cut_seen = False

        def prepare(frame):
            s._check_deadline(deadline)
            pixels = self.pixels(frame, False)
            return Prepared(pixels, s._letterbox_pixels(Image.fromarray(pixels), model.image_size))

        try:
            try:
                with av.open(path, format='mov', options={'protocol_whitelist': 'file'}) as container:
                    stream = container.streams.video[0]
                    codec = stream.codec_context
                    threads = self.decoder_threads(codec, fps)
                    codec.thread_type = 'FRAME'
                    codec.thread_count = threads
                    for frame in container.decode(stream):
                        s._check_deadline(deadline)
                        if (
                            frame.width != 1280
                            or frame.height != 720
                            or frame.format.name != 'yuv420p'
                            or frame.is_corrupt
                            or frame.interlaced_frame
                            or frame.colorspace not in (1, 2)
                            or frame.color_range not in (0, 1)
                            or total >= count
                        ):
                            raise RetryNVDEC('frame')
                        # Use exactly the reference decoder's clocks, even when duration is unknown.
                        ts = total / fps
                        total += 1
                        flash = ts <= flash_limit + 1e-6 and ts + 1e-6 >= next_flash
                        scene = ts + 1e-6 >= next_scene if long_video else flash
                        if flash:
                            next_flash = ts + flash_step
                        if scene and long_video:
                            next_scene = ts + scene_step
                        if not (flash or scene):
                            continue
                        thumbs += 1
                        diff = self._analyze(tracker, frame, ts, flash, scene)
                        if not scene:
                            continue
                        pos = len(times)
                        times.append(ts)
                        scores.append(diff)
                        if pos in baseline:
                            ready[pos] = self.pool.submit(prepare, frame)
                            if not cut_seen and model.video_overlap:
                                prefix.offer_prepared(ready)
                        elif diff >= s.VIDEO_SCENE_THRESHOLD * s.VIDEO_SCENE_SCALE and all(
                            abs(pos - other) >= gap for other in baseline
                        ):
                            cut_seen = True
                            buffered += sum(p.buffer_size for p in frame.planes)
                            if buffered > s._CandidateFrames.HOST_LIMIT:
                                raise RetryNVDEC('storage')
                            saved[pos] = frame
                            # Keep every eligible candidate until the final pass.
                            if not prefix.blocked:
                                for idx in cuts.offer(pos, diff):
                                    if idx not in ready:
                                        ready[idx] = self.pool.submit(prepare, saved[idx])
                        if cut_seen and stable is not None and not prefix.blocked:
                            stable.advance(scores, saved)
                            start = len(prefix.positions)
                            if len(stable.order) >= start + model.batch_size:
                                for idx in stable.order[start:start + model.batch_size]:
                                    if idx not in ready:
                                        ready[idx] = self.pool.submit(prepare, saved[idx])
                                prefix.offer_prepared(ready, stable.order)
            except av.FFmpegError as exc:
                raise RetryNVDEC('codec') from exc
            if total != count:
                raise RetryNVDEC('count')
            flashing = tracker.summarize()
            picks = s._select_timeline_indices(times, scores, max_frames=max_frames)
            if not picks or any(i not in ready and i not in saved for i in picks):
                raise RetryNVDEC('selection')

            model._video_phase(progress, 'extract')
            early, blocked = prefix.finish(picks)
            prepped = ready.keys() - baseline
            reused = prepped.intersection(picks)
            for i in prepped - reused:
                ready[i].cancel()
            required = picks[:len(early)] if blocked else picks
            for i in required:
                if i not in ready:
                    ready[i] = self.pool.submit(prepare, saved[i])
            saved.clear()
            ordered = [ready[i] for i in required]
            model._video_phase(progress, 'preprocess')
            if blocked:
                tail = [None] * (len(picks) - len(early))
            else:
                tail = model._score_selected_frames(ordered[len(early) :], progress, stop, adult, deadline)
            results = early + tail
            model._video_phase(progress, 'png')
            frames = [None] * len(picks)
            for i in model._preview_indices(results, adult, hasattr(progress.trial, 'payload')):
                s._check_deadline(deadline)
                frames[i] = s._encode_frame(ordered[i].result().pixels, 1024, deadline)
            s._check_deadline(deadline)
            with model._video_stats_lock:
                c = model._scan_counts
                c['hybrid_timelines'] += 1
                c[f'hybrid_threads_{threads}'] += 1
                c['hybrid_cuts_prepared'] += len(prepped)
                c['hybrid_cuts_reused'] += len(reused)
                c['hybrid_decoded_frames'] += total
                c['hybrid_thumbnails'] += thumbs
                c['overlapped_frames'] += len(early)
                c['prefetched_frames'] += len(baseline.difference(picks[:len(early)]))
                if cut_seen:
                    c['hybrid_cut_overlap_frames'] += len(early)
                c['skipped_pngs'] += frames.count(None)
                if blocked:
                    c['skipped_frames'] += len(tail)
                    c['skipped_tiles'] += len(tail)
            return {
                'decode_backend': 'hybrid',
                'compact': True,
                'frames_b64': frames,
                'timestamps_s': [round(times[i], 3) for i in picks],
                'flashing': flashing,
                'vision_results': results,
            }
        finally:
            # Never release a decoder slot with prefetched frames or an inference batch still running.
            prefix.close()
            running = [job for job in ready.values() if not job.cancel()]
            if running:
                wait(running)
