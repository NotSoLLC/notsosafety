"""Optional in-process Large vision backend for the NotSoSafety SDK."""
from __future__ import annotations

import io
import math
from pathlib import Path

from .gpu_memory import GpuMemoryGuard
from .scorer import NotSoSafetyScorer, ScorerLost, UnsupportedVideoDecode
from .video_temporal import VideoEvidence, load_head
from .vision_metrics import VisionMetrics


class NativeVision:
    """One inference owner shared by Scanner and the native HTTP operations.

    Construct once per process. Scanner.close() drains the backend on shutdown.
    """
    size = "large"
    provider = "pytorch"

    def __init__(self, model_dir, *, temporal_dir=None, device="cuda", batch_size=8,
                 graphs=True, video_decode="auto", require_acceleration=False):
        if device not in ("cuda", "cpu"):
            raise ValueError("Expected cuda or cpu")
        self.metrics = VisionMetrics()
        self.require_acceleration = require_acceleration
        self._closed = False
        self._guard = None
        self.scorer = scorer = NotSoSafetyScorer(
            model_dir, metrics=self.metrics, device=device, batch_size=batch_size,
            video_decode_mode=video_decode, graphs=graphs, temporal=temporal_dir is not None,
        )
        try:
            self.revision = scorer.model_name
            self.device, _, self.precision = scorer.device.partition(":")
            if self.device != device:
                raise RuntimeError("Requested vision device unavailable")
            scorer.warmup()
            self.video_head = load_head(temporal_dir, scorer) if temporal_dir is not None else None
            if not self.ready():
                raise RuntimeError("Required vision acceleration unavailable")
            self._guard = GpuMemoryGuard.from_env(self.device)
            if self._guard is not None:
                self._guard.start()
                self.metrics.memory_guard = self._guard
                if self._guard.target:
                    scorer.memory_guard = self._guard
        except BaseException:
            self.close()
            raise

    def ready(self):
        if self._closed or self.scorer.lost:
            return False
        if not self.require_acceleration:
            return True
        video = self.scorer.video_decode_info()
        return (self.device == "cuda" and self.precision == "bfloat16"
                and self.scorer.stats()["graph"]["state"] == "ready"
                and (self.video_head is None or self.scorer.feature_graph.state == "ready")
                and video["nvdec_available"] and video["gpu_analysis"]
                and video["hybrid"]["available"] and video["hybrid"]["fused"])

    def _check(self):
        if self._closed or self.scorer.refusing:
            raise ScorerLost("Vision scorer unavailable")

    def score(self, buffers, *, stop_on_flag=False, scan_adult=True):
        """Score encoded images. Invalid images have a None result in their original slot."""
        self._check()
        return self.scorer.score(buffers, stop_on_flag=stop_on_flag, scan_adult=scan_adult)

    def score_animation(self, frames, timestamps_s, *, stop_on_flag=False):
        """Score ordered, composited samples from a single animation."""
        self._check()
        if self.video_head is None:
            raise ValueError("Temporal model required")
        if (not 2 <= len(frames) <= 128 or len(frames) != len(timestamps_s)
                or not all(math.isfinite(t) and t >= 0 for t in timestamps_s)
                or any(b < a for a, b in zip(timestamps_s, timestamps_s[1:]))):
            raise ValueError("Invalid animation timeline")
        return self.scorer.score_animation(frames, timestamps_s, VideoEvidence(self.video_head),
                                           stop_on_flag=stop_on_flag)

    def decode_video(self, video, *, max_frames=120, max_edge=1024, score=False,
                     stop_on_flag=False, scan_adult=True, compact=False, temporal=False):
        """Decode a bounded clip. Temporal evidence requires compact adult scoring."""
        self._check()
        if temporal and (self.video_head is None or not (score and compact and scan_adult)):
            raise ValueError("Temporal scoring unavailable")
        clip = VideoEvidence(self.video_head) if temporal else None
        result = self.scorer.decode_video(
            video, max_frames=max(1, min(128, int(max_frames))), max_edge=max(64, min(4096, int(max_edge))),
            score_frames=score, stop_on_flag=stop_on_flag, scan_adult=scan_adult, compact=compact, trial=clip,
        )
        if clip is not None and result.get("vision_results"):
            if clip.payload is None:
                raise ScorerLost("Missing temporal evidence")
            result["vision_results"][0]["video_evidence"] = clip.payload
        return result

    def decode_video_for_scan(
        self,
        source,
        *,
        max_frames=120,
        max_edge=1024,
        score=True,
        stop_on_flag=False,
        temporal=True,
        max_bytes=64 * 1024 * 1024,
    ):
        """Decode (and optionally score) a video on NVDEC/hybrid GPU for Scanner, or return None for CPU fallback."""
        self._check()
        if isinstance(source, (bytes, bytearray, memoryview)):
            data = bytes(source)
            if not data or len(data) > max_bytes:
                return None
        elif isinstance(source, (str, Path)):
            path = Path(source)
            try:
                size = path.stat().st_size
            except OSError:
                return None
            if not 0 < size <= max_bytes:
                return None
            data = path.read_bytes()
        else:
            return None
        use_temporal = bool(temporal and score and self.video_head is not None)
        clip = VideoEvidence(self.video_head) if use_temporal else None
        try:
            result = self.scorer.decode_video(
                data,
                max_frames=max(1, min(128, int(max_frames))),
                max_edge=max(64, min(4096, int(max_edge))),
                score_frames=score,
                stop_on_flag=stop_on_flag,
                scan_adult=True,
                compact=False,
                trial=clip,
            )
        except UnsupportedVideoDecode:
            return None
        if clip is not None and result.get("vision_results"):
            if clip.payload is None:
                raise ScorerLost("Missing temporal evidence")
            result["vision_results"][0]["video_evidence"] = clip.payload
        return result

    def score_animation_images(self, images, timestamps_s, *, stop_on_flag=False):
        """Score PIL RGB animation frames with the temporal head, or return None if unavailable."""
        self._check()
        if self.video_head is None or not 2 <= len(images) <= 128 or len(images) != len(timestamps_s):
            return None
        encoded = []
        for image in images:
            buf = io.BytesIO()
            image.save(buf, format="PNG", compress_level=1)
            encoded.append(buf.getvalue())
        rows = self.score_animation(encoded, list(timestamps_s), stop_on_flag=stop_on_flag)
        evidence = rows[0].get("video_evidence") if rows and isinstance(rows[0], dict) else None
        return [row["scores"] for row in rows], evidence

    def vision_batch(self, images):
        self._check()
        return [row["scores"] for row in self.scorer.score_rgb(images)]

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self.scorer.close()
            finally:
                self.metrics.memory_guard = self.scorer.memory_guard = None
                if self._guard is not None:
                    self._guard.stop()
