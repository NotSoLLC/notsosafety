"""Portable scan results. Raw uploads and extracted text never enter these objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO

from .downscale import DEFAULT_DOWNSCALE

MAX_DOWNSCALED_BYTES = DEFAULT_DOWNSCALE.max_image_bytes
MAX_VIDEO_BYTES = DEFAULT_DOWNSCALE.max_video_bytes
MAX_VIDEO_SECONDS = DEFAULT_DOWNSCALE.max_video_seconds


class Record(dict):
    """JSON object with both key and attribute access for SDK users."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None


def _copy(value, factory):
    if isinstance(value, dict):
        return factory((k, _copy(v, factory)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return [_copy(x, factory) for x in value]
    return value


@dataclass(frozen=True)
class FlaggedFrame:
    frame: int
    timestamp_s: float
    scores: dict
    by_source: dict
    flagged_indices: list[int]
    flagged: list[Record]
    buffer: bytes = field(repr=False)
    mime_type: str = "image/png"

    def metadata(self):
        return {key: value for key, value in vars(self).items() if key not in {"buffer", "flagged"}}


@dataclass(frozen=True)
class DownscaledImage:
    """A resized still or animation, separate from the original verdict."""

    width: int
    height: int
    buffer: bytes = field(repr=False)
    mime_type: str = "image/png"

    def metadata(self):
        return {"width": self.width, "height": self.height, "mime_type": self.mime_type}


@dataclass(frozen=True)
class DownscaledVideo:
    """A complete, rechecked video with optional audio."""

    width: int
    height: int
    duration_s: float
    has_audio: bool
    buffer: bytes = field(repr=False)
    mime_type: str = "video/mp4"

    def metadata(self):
        return {key: value for key, value in vars(self).items() if key != "buffer"}


DownscaledMedia = DownscaledImage | DownscaledVideo


@dataclass
class ScanResult:
    decision: str
    coverage: Record
    flagged: list[Record]
    media: Record
    hazards: list[str]
    by_source: Record
    scores_worst: Record
    settings: Record
    errors: list[Record]
    timings: Record
    flagged_frames: list[FlaggedFrame] = field(default_factory=list, repr=False)
    frame_summary: Record | None = None
    schema_version: int = 1
    censored_text: str | None = field(default=None, repr=False)
    censorship: Record | None = None
    spans: list[Record] | None = None
    rescan: Record | None = None
    downscaled_image: DownscaledImage | None = field(default=None, repr=False)
    downscaled_video: DownscaledVideo | None = field(default=None, repr=False)

    @property
    def downscaled_media(self) -> DownscaledMedia | None:
        """The returned image or video, if this policy permits a resized copy."""
        return self.downscaled_image or self.downscaled_video

    def to_dict(self) -> dict:
        data = {
            key: val
            for key, val in vars(self).items()
            if val is not None and key not in {"flagged_frames", "frame_summary", "downscaled_image", "downscaled_video"}
        }
        if self.downscaled_image is not None:
            data["downscaled_image"] = self.downscaled_image.metadata()
        if self.downscaled_video is not None:
            data["downscaled_video"] = self.downscaled_video.metadata()
        if self.frame_summary is not None:
            data["flagged_frames"] = [frame.metadata() for frame in self.flagged_frames]
            data["frame_summary"] = self.frame_summary
        return _copy(data, dict)


def pool(observations):
    sources, worst = {}, {}
    for obs in observations:
        key_source = "video_temporal" if obs.position.get("temporal") else obs.source
        source = sources.setdefault(key_source, {})
        for key, value in obs.scores.items():
            source[key] = max(source.get(key, value), value)
            if key_source != "video_temporal":
                worst[key] = max(worst.get(key, value), value)
    return sources, worst


class _FrameLimit(Exception):
    pass


class _BoundedBuffer(BytesIO):
    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def write(self, data):
        if self.tell() + len(data) > self.limit:
            raise _FrameLimit
        return super().write(data)


def can_return_downscaled_image(result):
    """Allow clear images and stills blocked solely by the delivery pixel limit."""
    if result.media.kind == "animation":
        return _clear_motion(result)
    size = result.coverage.get("oversized_image", {})
    if (result.media.kind != "image" or result.errors or size.get("status") != "ran"
            or any(c.status in {"error", "stopped"} for c in result.coverage.values())):
        return False
    if result.decision == "clear":
        return not result.flagged and not result.hazards and size.get("detected") is False
    return (
        result.decision == "block" and size.get("detected") is True
        and result.hazards == ["hazard/oversized_image"]
        and len(result.flagged) == 1 and result.flagged[0].label == "hazard/oversized_image"
        and result.flagged[0].source == "oversized_image"
    )


def can_return_downscaled_video(result):
    return result.media.kind == "video" and _clear_motion(result)


def _clear_motion(result):
    probe = result.coverage.get("client_crasher", {})
    return (
        result.decision == "clear"
        and not result.errors and not result.hazards and not result.flagged
        and probe.get("status") == "ran" and probe.get("detected") is False
        and not any(c.status in {"error", "stopped"} for c in result.coverage.values())
    )


def _image_encoding(frame, source_mime, limits):
    fmt = limits.image_format
    if fmt == "passthrough":
        fmt = {"image/jpeg": "jpeg", "image/webp": "webp"}.get(source_mime, "png")
    if fmt == "png":
        return fmt, {}
    if limits.image_quality != "passthrough":
        return fmt, {"quality": limits.image_quality}
    if fmt == "webp":
        # WebP does not store an encoder quality number. Avoid further loss.
        return fmt, {"lossless": True}
    return fmt, frame.jpeg_options or {"quality": 90}


def encode_downscaled_image(frames, limits, source_mime):
    """Fit a re-encoded still into both output limits without reopening the original."""
    budget = min(limits.max_image_bytes, MAX_DOWNSCALED_BYTES)
    try:
        (frame,) = frames
        fmt, options = _image_encoding(frame, source_mime, limits)
        with frame.image.copy() as image:
            image.info.clear()
            if frame.alpha is not None:
                if fmt == "jpeg":
                    # Flatten on white before resizing to hide fully transparent RGB.
                    image.paste((255, 255, 255), mask=frame.alpha.point(lambda a: 255 - a))
                else:
                    image.putalpha(frame.alpha)
            side = limits.max_image_side
            for _ in range(8):
                image.thumbnail((side, side))
                try:
                    with _BoundedBuffer(budget) as stream:
                        image.save(stream, format=fmt.upper(), **options)
                        return DownscaledImage(*image.size, stream.getvalue(), f"image/{fmt}"), None
                except _FrameLimit:
                    side = max(image.size) * 3 // 4
                    if not side:
                        break
        return None, "byte_limit_exceeded"
    except (ImportError, KeyError, OSError, ValueError):
        return None, "image_encoding_failed"


def attach_frames(results, frames, observations, max_count, max_bytes):
    """Spend one chronological output budget, independent of policy order."""
    by_frame = {}
    for name, result in results.items():
        for i, hit in enumerate(result.flagged):
            if hit.get("frame") is not None:
                by_frame.setdefault(hit.frame, {}).setdefault(name, []).append(i)
    remaining = max_bytes
    for sample in frames:
        index = sample.index
        if any(hit.get("frame") == index and hit["label"].startswith("secrets/")
               for result in results.values() for hit in result.flagged):
            continue
        if index not in by_frame:
            continue
        if max_count == 0 or remaining == 0:
            break
        owners = by_frame[index]
        try:
            with _BoundedBuffer(remaining) as stream:
                sample.image.save(stream, format="PNG")
                data = stream.getvalue()
        except _FrameLimit:
            break
        except (OSError, ValueError):
            for name in owners:
                results[name].errors.append(
                    Record(stage="flagged_frames", reason="png_encoding_failed", frame=index)
                )
            continue
        max_count -= 1
        remaining -= len(data)
        sources, scores = pool(o for o in observations if o.position.get("frame") == index)
        for name, indices in owners.items():
            result = results[name]
            result.flagged_frames.append(
                FlaggedFrame(
                    index,
                    sample.timestamp_s,
                    scores.copy(),
                    _copy(sources, dict),
                    indices,
                    [result.flagged[i] for i in indices],
                    data,
                )
            )
    for name, result in results.items():
        matched = sum(name in owners for owners in by_frame.values())
        returned = len(result.flagged_frames)
        result.frame_summary = Record(matched=matched, returned=returned, truncated=returned < matched)


def assemble(coverage, evidence, settings, rules, elapsed_ms):
    sources, scores = pool(evidence.observations)
    hits = [*evidence.hits, *rules.evaluate(evidence.observations, scores)]
    temporal = sources.get("video_temporal")
    if temporal:
        for hit in hits:
            label = hit["label"]
            if hit.get("source") == "video_frame" and "frame" not in hit and label in temporal:
                scores[label] = max(scores.get(label, 0.0), float(hit.get("score", temporal[label])))
    errors = [
        Record(stage=key, reason=entry.get("reason", "failed"))
        for key, entry in coverage.items()
        if entry["status"] == "error"
    ]
    if not errors and not any(entry["status"] == "ran" for entry in coverage.values()):
        errors.append(Record(stage="scan", reason="no_applicable_checks"))
    actions = {hit["action"] for hit in hits}
    if "block" in actions:
        decision = "block"
    elif "review" in actions:
        decision = "review"
    else:
        decision = "incomplete" if errors else "clear"
    return ScanResult(
        decision,
        _copy(coverage, Record),
        _copy(hits, Record),
        Record(evidence.media),
        list(evidence.hazards),
        _copy(sources, Record),
        Record(scores),
        _copy({**settings, **rules.describe()}, Record),
        errors,
        Record(total_ms=elapsed_ms),
    )
