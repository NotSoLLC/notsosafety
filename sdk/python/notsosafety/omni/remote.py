"""Pooled HTTP clients for an explicitly selected NotSoSafety server."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import weakref
from collections.abc import Mapping
from concurrent.futures import CancelledError
from contextlib import ExitStack
from dataclasses import fields
from pathlib import Path, PureWindowsPath
from threading import Event, Lock
from urllib.parse import urlsplit

import httpx
from anyio.from_thread import start_blocking_portal

from .client import ScanInput
from .downscale import DEFAULT_DOWNSCALE, MAX_ANIMATION_FRAMES, VIDEO_MIME_TYPES, DownscaleSettings, animation_mime
from .engine import snapshot
from .result import (
    DownscaledImage, DownscaledVideo, FlaggedFrame, Record, ScanResult, _copy,
    can_return_downscaled_image, can_return_downscaled_video,
)
from .rules import Policy

_PLAN = "v1/plan"
_SCAN = "v1/scan"
_FILE = "v1/scan/file"
_BATCH = "v1/scan/batch"
_POLICIES = "v1/scan/policies"
_MAX_UPLOAD = 128 * 1024**2
_MAX_RESPONSE = 64 * 1024**2
_PNG = b"\x89PNG\r\n\x1a\n"
_SHARED = {"thresholds", "disable"}
_SCAN_OPTIONS = _SHARED | {
    "text",
    "filename",
    "mime_type",
    "sampling",
    "fps",
    "min_frames",
    "max_frames",
    "scene_threshold",
    "stop_on_flag",
    "return_flagged_frames",
    "return_downscaled_media",
    "downscale",
    "return_downscaled_image",
    "return_downscaled_video",
    "max_flagged_frames",
    "max_flagged_bytes",
    "censor",
    "censor_words",
    "censor_style",
    "censor_character",
    "contact_rules",
    "censor_patterns",
    "rescan_censored",
}


class RemoteError(RuntimeError):
    """An HTTP failure or invalid server response. No upload or credentials are retained."""

    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def _wire(value):
    if isinstance(value, DownscaleSettings):
        return vars(value).copy()
    if isinstance(value, Policy):
        return {f.name: _wire(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {k: _wire(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_wire(v) for v in value]
    return value


def _basename(value):
    if not isinstance(value, str):
        raise TypeError("filename must be a string")
    name = PureWindowsPath(value).name
    if not name or name in {".", ".."} or any(c in name for c in ("\r", "\n", "\x00")):
        raise ValueError("Invalid filename")
    return name


class _FileRequest:
    """A raw, single-file upload. Only the server's configured policy applies."""

    route = _FILE

    def __init__(self, path):
        self.path = Path(path)
        self.options = {}
        self.digest = hashlib.sha256()
        self.sent = 0

    async def body(self):
        if not await asyncio.to_thread(self.path.is_file):
            raise ValueError("Expected a regular file")
        self.size = (await asyncio.to_thread(self.path.stat)).st_size
        if not 0 < self.size <= 5_000_000_000:
            raise ValueError("Invalid streaming file size")
        return {"headers": {"Content-Length": str(self.size), "Content-Type": "application/octet-stream"},
                "content": self.chunks()}

    async def chunks(self):
        with self.path.open("rb") as stream:
            while chunk := await asyncio.to_thread(stream.read, 1024 * 1024):
                self.sent += len(chunk)
                if self.sent > self.size:
                    raise ValueError("File size changed")
                self.digest.update(chunk)
                yield chunk
        if self.sent != self.size:
            raise ValueError("File size changed")

    def verify(self, headers):
        if (self.sent != self.size or headers.get("x-content-bytes") != str(self.size)
                or headers.get("x-content-sha256") != self.digest.hexdigest()):
            raise RemoteError("Server did not confirm the complete upload")

    def parse(self, content_type, body):
        return _Request.parse(self, content_type, body)


class _Request:
    """Freeze caller-owned buffers now, read paths later outside the event loop."""

    def __init__(self, route, value=None, **options):
        self.route = route
        self.uploads = {}
        self.remaining = _MAX_UPLOAD
        self.names = []
        if route == _PLAN:
            allowed = _SHARED | {"kind", "has_audio", "policy"}
        elif route == _BATCH:
            allowed = {"policy", "items"}
            if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= 32:
                raise ValueError("Provide 1 to 32 inputs")
            items = []
            for i, row in enumerate(value):
                entry = row if isinstance(row, ScanInput) else ScanInput(row)
                opts = {
                    f.name: getattr(entry, f.name)
                    for f in fields(entry)
                    if f.name != "value" and getattr(entry, f.name) is not None
                }
                if not entry.disable:
                    opts.pop("disable", None)
                self._upload(f"file_{i}", entry.value, opts)
                items.append(opts)
            options["items"] = items
        else:
            allowed = _SCAN_OPTIONS | ({"policies"} if route == _POLICIES else {"policy"})
            if route == _POLICIES:
                allowed.discard("thresholds")
                policies = options.get("policies")
                if not isinstance(policies, (list, tuple)) or not 1 <= len(policies) <= 16:
                    raise ValueError("Provide 1 to 16 policies")
                self.names = [p.name if isinstance(p, Policy) else p for p in policies]
                if not all(isinstance(name, str) and name for name in self.names) or len(
                    set(self.names)
                ) != len(self.names):
                    raise ValueError("Each policy must have a unique name")
            self._upload("file", value, options)
        if options.keys() - allowed:
            raise TypeError("Unsupported remote request option")
        self.options = _wire({k: v for k, v in options.items() if v is not None or k == "scene_threshold"})

    def _upload(self, name, value, options):
        if value is None:
            if options.get("text") is None:
                raise ValueError("Provide an attachment or text")
            if options.get("filename") or options.get("mime_type"):
                raise ValueError("File hints require an attachment")
            return
        if isinstance(value, (str, os.PathLike)):
            value = os.fspath(value)
            options["filename"] = options.get("filename") or value
        else:
            value, _ = snapshot(value, self.remaining)
            self.remaining -= len(value)
        if options.get("filename") is not None:
            options["filename"] = _basename(options["filename"])
        self.uploads[name] = value

    def body(self):
        encoded = json.dumps(
            self.options, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
        if len(encoded) > 1024**2:
            raise ValueError("Request options exceed the byte limit")
        if not self.uploads:
            return {"content": encoded, "headers": {"Content-Type": "application/json"}}
        files = {}
        remaining = self.remaining
        for name, value in self.uploads.items():
            if isinstance(value, str):
                try:
                    value, _ = snapshot(value, remaining)
                except OSError:
                    raise ValueError("Cannot read input file") from None
                remaining -= len(value)
            files[name] = ("upload", value, "application/octet-stream")
        return {"data": {"options": encoded}, "files": files}

    def parse(self, content_type, body):
        try:
            options = self.options
            if options.get("return_downscaled_media") is True:
                options = {"return_downscaled_image": True, "return_downscaled_video": True, **options}
            payload, images = _unpack(content_type, body, options)
            used = {}
            if self.route == _PLAN:
                _require(
                    isinstance(payload, dict)
                    and isinstance(payload.get("checks"), list)
                    and isinstance(payload.get("capabilities"), dict)
                    and type(payload["capabilities"].get("schema_version", 1)) is int
                    and payload["capabilities"].get("schema_version", 1) == 1
                    and not images
                )
                _assert_policy(payload, self.options.get("policy"))
                return _copy(payload, Record)

            def result(raw):
                return _result(raw, images, used, options)

            if self.route == _BATCH:
                _require(isinstance(payload, list) and len(payload) == len(self.options["items"]))
                results = [result(item) for item in payload]
                for row, item in zip(results, self.options["items"], strict=True):
                    _assert_policy(row.settings, item.get("policy", self.options.get("policy")))
            elif self.route == _POLICIES:
                _require(isinstance(payload, dict) and set(payload) == set(self.names))
                results = {name: result(payload[name]) for name in self.names}
                _require(all(r.settings.get("policy") == name for name, r in results.items()))
            else:
                results = result(payload)
                _assert_policy(results.settings, self.options.get("policy"))
            _require(images.keys() == used.keys())
            _require(len({sample[0] for sample in used.values()}) == len(images))
            return results
        except (
            KeyError,
            ValueError,
            TypeError,
            AttributeError,
            IndexError,
            OverflowError,
            RecursionError,
        ):
            raise RemoteError("Invalid NotSoSafety response") from None


def _require(condition):
    if not condition:
        raise ValueError("Malformed response")


def _animation_size(data, mime, count):
    """Check the canvas and frame boundaries without importing a decoder."""
    _require(type(count) is int and 2 <= count <= MAX_ANIMATION_FRAMES)
    if mime == "image/png":
        size = _image_size(data, mime, animated=True)
        # An APNG with a separate poster has an IDAT before the first fcTL.
        poster = data[57:61] == b"IDAT"
        _require(int.from_bytes(data[41:45], "big") + poster == count)
        return size
    if mime == "image/webp":
        _require(data.startswith(b"RIFF") and int.from_bytes(data[4:8], "little") == len(data) - 8
                 and data[8:20] == b"WEBPVP8X\x0a\x00\x00\x00" and data[20] in (2, 18)
                 and data[30:38] == b"ANIM\x06\x00\x00\x00")
        offset = 44
        for _ in range(count):
            _require(data[offset:offset + 4] == b"ANMF")
            length = int.from_bytes(data[offset + 4:offset + 8], "little")
            _require(length > 24)
            offset += 8 + length + length % 2
        _require(offset == len(data))
        return int.from_bytes(data[24:27], "little") + 1, int.from_bytes(data[27:30], "little") + 1
    _require(mime == "image/gif" and data.startswith(b"GIF89a") and data.endswith(b";"))
    width, height = int.from_bytes(data[6:8], "little"), int.from_bytes(data[8:10], "little")
    offset = 13 + (6 << (data[10] & 7))
    if data[offset:offset + 14] == b"!\xff\x0bNETSCAPE2.0":
        offset += 19
    for _ in range(count):
        _require(data[offset:offset + 3] == b"!\xf9\x04" and data[offset + 7:offset + 9] == b"\x00,")
        offset += 8
        _require(data[offset + 1:offset + 9] == b"\0\0\0\0" + data[6:10])
        flags = data[offset + 9]
        offset += 11 + ((6 << (flags & 7)) if flags & 128 else 0)
        _require(data[offset] > 0)
        while data[offset]:
            offset += 1 + data[offset]
        offset += 1
    _require(offset == len(data) - 1)
    return width, height


def _image_size(data, mime, animated=False):
    """Check the SDK encoder's still headers without requiring Pillow on HTTP clients."""
    if mime == "image/png":
        _require(len(data) >= 45 and data.startswith(_PNG + b"\x00\x00\x00\rIHDR")
                 and data.endswith(b"\x00\x00\x00\x00IEND\xaeB\x60\x82"))
        _require((data[33:41] == b"\x00\x00\x00\x08acTL") == animated)
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if mime == "image/jpeg":
        _require(data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"))
        offset, size = 2, None
        # Baseline JPEG stores dimensions in SOF0, before the scan (SOS).
        for _ in range(32):
            _require(data[offset] == 255)
            marker = data[offset + 1]
            length = int.from_bytes(data[offset + 2:offset + 4], "big")
            _require(2 <= length and offset + 2 + length < len(data) - 2)
            if marker == 0xC0:
                _require(size is None and length >= 11 and data[offset + 4] == 8)
                size = (int.from_bytes(data[offset + 7:offset + 9], "big"),
                        int.from_bytes(data[offset + 5:offset + 7], "big"))
            elif marker == 0xDA:
                _require(size and length >= 8)
                return size
            else:
                _require(marker in (0xE0, 0xDB, 0xC4))
            offset += length + 2
        raise ValueError("Invalid JPEG header")
    _require(mime == "image/webp" and len(data) >= 26 and data.startswith(b"RIFF")
             and data[8:12] == b"WEBP" and int.from_bytes(data[4:8], "little") == len(data) - 8)
    offset, canvas = 12, None
    if data[12:16] == b"VP8X":
        # Only the extended still layout with a separate alpha plane is emitted.
        _require(data[16:24] == b"\x0a\x00\x00\x00\x10\x00\x00\x00" and data[30:34] == b"ALPH")
        canvas = (int.from_bytes(data[24:27], "little") + 1, int.from_bytes(data[27:30], "little") + 1)
        alpha = int.from_bytes(data[34:38], "little")
        offset = 38 + alpha + alpha % 2
    chunk = data[offset:offset + 4]
    length = int.from_bytes(data[offset + 4:offset + 8], "little")
    start = offset + 8
    _require(start + length + length % 2 == len(data))
    if chunk == b"VP8L":
        _require(not canvas and length > 5 and data[start] == 0x2F)
        bits = int.from_bytes(data[start + 1:start + 5], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    _require(chunk == b"VP8 " and length > 10 and data[start + 3:start + 6] == b"\x9d\x01\x2a")
    size = (int.from_bytes(data[start + 6:start + 8], "little"), int.from_bytes(data[start + 8:start + 10], "little"))
    _require(canvas is None or size == canvas)
    return size


def _video_format(header):
    """Recognize the container signatures written by the SDK's encoders."""
    if header[4:8] == b"ftyp":
        if header[8:12] == b"qt  ":
            return "mov"
        if header[8:12] in (b"isom", b"iso2", b"mp41", b"mp42", b"avc1"):
            return "mp4"
    elif header.startswith(b"\x1a\x45\xdf\xa3"):
        if b"\x42\x82\x84webm" in header:
            return "webm"
        if b"\x42\x82\x88matroska" in header:
            return "mkv"
    raise ValueError("Unknown video container")


def _unpack(content_type, body, options):
    """Read the API's binary MIME parts without mail decoding or newline normalization."""
    if content_type.partition(";")[0].strip().lower() == "application/json":
        return json.loads(body.decode("utf-8")), {}
    _require(any(options.get(k) is True for k in (
        "return_flagged_frames", "return_downscaled_image", "return_downscaled_video"
    )))
    match = re.fullmatch(
        r'multipart/mixed;[ \t]*boundary=(?:"([^"]+)"|([^;\s]+))', content_type, re.IGNORECASE
    )
    _require(match)
    token = match[1] or match[2]
    _require(re.fullmatch(r"[a-zA-Z0-9'()+_,./:=?-]{1,70}", token))
    boundary = b"--" + token.encode("ascii")
    _require(body.startswith(boundary))
    delimiter = b"\r\n" + boundary
    offset = len(boundary)
    payload = None
    images = {}
    limits = DEFAULT_DOWNSCALE.override(options.get("downscale"))
    remaining = min(options.get("max_flagged_bytes", 16 * 1024**2), 16 * 1024**2)
    count = min(options.get("max_flagged_frames", 16), 32)
    while body.startswith(b"\r\n", offset):
        split = body.find(b"\r\n\r\n", offset + 2, offset + 8192)
        _require(split > offset)
        headers = {}
        for line in body[offset + 2 : split].decode("ascii").split("\r\n"):
            name, sep, value = line.partition(":")
            name = name.lower()
            _require(sep and re.fullmatch(r"[a-z0-9-]+", name) and name not in headers)
            headers[name] = value.strip()
        _require(headers.get("content-transfer-encoding", "binary").lower() == "binary")
        _require(headers.get("content-encoding", "identity").lower() == "identity")
        start = split + 4
        end = body.find(delimiter, start)
        _require(end >= 0)
        if payload is None:
            _require(headers["content-type"].partition(";")[0].lower() == "application/json")
            _require("content-id" not in headers)
            payload = json.loads(body[start:end].decode("utf-8"))
            _require(payload is not None)
        else:
            part = re.fullmatch(r"<([a-zA-Z0-9_.-]+)>", headers["content-id"])
            _require(part and part[1] not in images)
            mime = headers["content-type"].lower()
            if part[1] == "downscaled-video":
                _require(options.get("return_downscaled_video") is True and "downscaled-image" not in images)
                _require(16 <= end - start <= limits.max_video_bytes)
                fmt = _video_format(body[start:min(end, start + 64)])
                _require(mime == VIDEO_MIME_TYPES[fmt] and limits.video_format in ("passthrough", fmt))
            elif part[1] == "downscaled-image":
                _require(options.get("return_downscaled_image") is True and "downscaled-video" not in images)
                _require(end - start <= limits.max_image_bytes)
            else:
                _require(mime == "image/png" and body.startswith(_PNG, start, end))
                _require(options.get("return_flagged_frames") is True)
                remaining -= end - start
                count -= 1
                _require(remaining >= 0 and count >= 0)
            images[part[1]] = (mime, bytes(body[start:end]))
        offset = end + len(delimiter)
    _require(images and body[offset:] in (b"--", b"--\r\n"))
    return payload, images


def _assert_policy(settings, expected):
    if expected is not None:
        name = expected["name"] if isinstance(expected, dict) else expected
        _require(settings.get("policy") == name)


def _validate_scores(scores, sources):
    _require(isinstance(sources, dict))
    for values in (scores, *sources.values()):
        _require(isinstance(values, dict))
        _require(all(type(v) in (int, float) and 0 <= v <= 1 for v in values.values()))


def _validate_mask(raw):
    ran = raw["coverage"].get("censor", {}).get("status") == "ran"
    if not ran:
        _require(not {"censored_text", "censorship", "spans", "rescan"}.intersection(raw))
        return
    _require(isinstance(raw["censored_text"], str))
    _require(isinstance(raw["spans"], list) and isinstance(raw["censorship"], dict))
    audit = raw["censorship"]
    for field in ("selected", "censored", "bypassed"):
        _require(isinstance(audit[field], list) and all(isinstance(x, str) for x in audit[field]))
    _require(isinstance(audit["spans"], list))
    for span in (*raw["spans"], *audit["spans"]):
        _require(isinstance(span, dict) and isinstance(span["kind"], str))
        _require(type(span["start"]) is int and type(span["end"]) is int and 0 <= span["start"] < span["end"])


def _result(raw, images, used, options):
    _require(isinstance(raw, dict) and type(raw.get("schema_version")) is int and raw["schema_version"] == 1)
    _require(raw["decision"] in ("clear", "review", "block", "incomplete"))
    names = ("coverage", "settings", "media", "scores_worst", "timings", "by_source")
    for key in names:
        _require(isinstance(raw[key], dict))
    for key in ("flagged", "errors"):
        _require(isinstance(raw[key], list) and all(isinstance(v, dict) for v in raw[key]))
    settings = raw["settings"]
    _require(isinstance(settings.get("policy"), str) and settings["policy"])
    _require(isinstance(settings["policy_revision"], str) and settings["policy_revision"])
    _require(isinstance(settings["devices"], dict))
    _require(settings.get("policy_preset", "standard") in {"standard", "strict", "relaxed"})
    _require(settings["bundle"] in {"nano", "small", "large"} and isinstance(raw["media"]["kind"], str))
    _validate_scores(raw["scores_worst"], raw["by_source"])
    _require("total_ms" in raw["timings"])
    for elapsed in raw["timings"].values():
        _require(type(elapsed) in (float, int) and math.isfinite(elapsed) and elapsed >= 0)
    _require(all(isinstance(err[k], str) for err in raw["errors"] for k in ("stage", "reason")))
    for hit in raw["flagged"]:
        _require(hit["action"] in {"review", "block"})
        if "frame" in hit:
            _require(type(hit["frame"]) is int and hit["frame"] >= 0)
        for name in ("timestamp_s", "threshold"):
            if name in hit:
                value = hit[name]
                _require(type(value) in (float, int) and math.isfinite(value) and value >= 0)
                _require(name != "threshold" or value <= 1)
    _require(isinstance(raw["hazards"], list) and all(isinstance(v, str) for v in raw["hazards"]))
    _require(
        all(isinstance(item.get(k), str) for item in raw["flagged"] for k in ("action", "label", "source"))
    )
    _validate_mask(raw)
    _require(
        all(
            isinstance(v, dict)
            and v.get("status") in {"ran", "disabled", "not_applicable", "gated", "stopped", "error"}
            for v in raw["coverage"].values()
        )
    )
    if raw["decision"] == "clear":
        statuses = {entry["status"] for entry in raw["coverage"].values()}
        _require("ran" in statuses and "error" not in statuses and not raw["errors"] and not raw["flagged"])
    elif raw["decision"] == "incomplete":
        _require(raw["errors"] and not raw["flagged"])
    elif raw["decision"] == "review":
        _require(raw["flagged"] and all(hit["action"] == "review" for hit in raw["flagged"]))
    else:
        _require(any(hit["action"] == "block" for hit in raw["flagged"]))
    censored = ("censored_text", "censorship", "spans", "rescan")
    values = {
        key: _copy(raw[key], Record)
        for key in (*names, "flagged", "hazards", "errors", *censored)
        if key in raw
    }
    result = ScanResult(decision=raw["decision"], **values)
    limits = DEFAULT_DOWNSCALE.override(options.get("downscale"))
    if "downscaled_video" in raw:
        entry = raw["downscaled_video"]
        _require(options.get("return_downscaled_video") is True and can_return_downscaled_video(result))
        _require(set(entry) == {"part_id", "width", "height", "duration_s", "has_audio", "mime_type"})
        key = entry["part_id"]
        mime, data = images[key]
        _require(key == "downscaled-video" and entry["mime_type"] == mime)
        width, height = entry["width"], entry["height"]
        duration, audio = entry["duration_s"], entry["has_audio"]
        _require(all(type(x) is int and 2 <= x <= limits.max_video_long_side and x % 2 == 0 for x in (width, height)))
        _require(min(width, height) <= limits.max_video_short_side and type(audio) is bool)
        _require(type(duration) in (int, float) and 0 < duration <= limits.max_video_seconds)
        sample = (key, width, height, duration, audio)
        _require(used.setdefault(key, sample) == sample)
        result.downscaled_video = DownscaledVideo(width, height, duration, audio, data, mime)
    if "downscaled_image" in raw:
        entry = raw["downscaled_image"]
        _require(options.get("return_downscaled_image") is True and can_return_downscaled_image(result))
        _require(set(entry) == {"part_id", "width", "height", "mime_type"})
        key = entry["part_id"]
        mime, data = images[key]
        _require(key == "downscaled-image" and entry["mime_type"] == mime)
        width, height = entry["width"], entry["height"]
        _require(all(type(x) is int and 1 <= x <= limits.max_image_side for x in (width, height)))
        if result.media.kind == "animation":
            requested = options.get("downscale", {}).get("image_format")
            if requested is None:
                requested = result.settings.get("downscale", {}).get("image_format", "passthrough")
            _require(mime == animation_mime(result.media.mime_type, requested))
            _require(_animation_size(data, mime, result.media.frame_count) == (width, height))
        else:
            _require(len(images) == 1 and (limits.image_format == "passthrough" or mime == f"image/{limits.image_format}"))
            _require(_image_size(data, mime) == (width, height))
        sample = (key, width, height)
        _require(used.setdefault(key, sample) == sample)
        result.downscaled_image = DownscaledImage(width, height, data, mime)
    if not options.get("return_flagged_frames"):
        _require("flagged_frames" not in raw and "frame_summary" not in raw)
        return result
    frames, summary = raw["flagged_frames"], raw["frame_summary"]
    _require(
        isinstance(frames, list)
        and type(summary["returned"]) is int
        and type(summary["matched"]) is int
        and type(summary["truncated"]) is bool
        and summary["returned"] == len(frames) <= options.get("max_flagged_frames", 16)
    )
    _require(summary["matched"] >= len(frames) and summary["truncated"] == (summary["matched"] > len(frames)))
    result.frame_summary = Record(summary)
    by_frame = {}
    for i, hit in enumerate(result.flagged):
        if "frame" in hit:
            by_frame.setdefault(hit["frame"], []).append(i)
    _require(summary["matched"] == len(by_frame))
    previous = -1
    for entry in frames:
        _require(
            set(entry)
            == {"part_id", "frame", "timestamp_s", "scores", "by_source", "flagged_indices", "mime_type"}
        )
        key, frame, refs = entry["part_id"], entry["frame"], entry["flagged_indices"]
        _require(key not in {"downscaled-image", "downscaled-video"})
        _validate_scores(entry["scores"], entry["by_source"])
        _, data = images[key]
        _require(type(frame) is int and frame > previous and entry["mime_type"] == "image/png")
        previous = frame
        _require(isinstance(refs, list) and refs == by_frame.get(frame) and all(type(i) is int for i in refs))
        timestamp = entry["timestamp_s"]
        _require(type(timestamp) in (float, int) and math.isfinite(timestamp) and timestamp >= 0)
        _require(all(result.flagged[i].get("timestamp_s", timestamp) == timestamp for i in refs))
        sample = (frame, timestamp, entry["scores"], entry["by_source"])
        _require(used.setdefault(key, sample) == sample)
        result.flagged_frames.append(
            FlaggedFrame(
                frame,
                timestamp,
                entry["scores"],
                entry["by_source"],
                refs,
                [result.flagged[i] for i in refs],
                data,
            )
        )
    return result


def _http(client, base_url, api_key, timeout, max_connections, transport):
    url = urlsplit(base_url)
    if (
        url.scheme not in {"http", "https"}
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or "\\" in url.netloc
    ):
        raise ValueError("Provide an explicit HTTP(S) base URL without credentials, query or fragment")
    if (
        type(timeout) not in (int, float)
        or not math.isfinite(timeout)
        or timeout <= 0
        or type(max_connections) is not int
        or max_connections <= 0
    ):
        raise ValueError("Timeout and connection limit must be positive")
    headers = {
        "Accept": "application/json, multipart/mixed",
        "Accept-Encoding": "identity",
    }
    if api_key is not None:
        if (
            not isinstance(api_key, str)
            or not api_key.isascii()
            or not api_key.isprintable()
            or not api_key
            or " " in api_key
        ):
            raise ValueError("Invalid API key")
        headers["Authorization"] = "Bearer " + api_key
    return client(
        base_url=base_url.rstrip("/") + "/",
        headers=headers,
        timeout=timeout,
        limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_connections),
        follow_redirects=False,
        trust_env=False,
        transport=transport,
    )


def _check(response):
    if response.status_code != 200:
        raise RemoteError(
            f"NotSoSafety returned HTTP {response.status_code}",
            status_code=response.status_code,
        )
    length = response.headers.get("content-length")
    if length is not None and (not length.isdigit() or len(length) > 20 or int(length) > _MAX_RESPONSE):
        raise RemoteError("Invalid or oversized response length")
    if response.headers.get("content-encoding", "identity").lower() != "identity":
        raise RemoteError("Unexpected response encoding")


def _extend(content, chunk):
    if len(content) + len(chunk) > _MAX_RESPONSE:
        raise RemoteError("Response exceeds the byte limit")
    content.extend(chunk)


class _MultipartBody(httpx.AsyncByteStream):
    """Keep the encoded Content-Length while bounding each transport write."""

    def __init__(self, source):
        self._source = source

    async def __aiter__(self):
        async for part in self._source:
            for start in range(0, len(part), 65536):
                yield part[start : start + 65536]

    async def aclose(self):
        await self._source.aclose()


class _BlockingTransport(httpx.AsyncBaseTransport):
    """Allow custom httpx.BaseTransport implementations on the blocking client."""

    def __init__(self, transport):
        self._transport = transport

    async def __aenter__(self):
        await asyncio.to_thread(self._transport.__enter__)
        return self

    async def handle_async_request(self, request):
        await request.aread()

        def send():
            response = self._transport.handle_request(request)
            try:
                _check(response)
                content = bytearray()
                for chunk in response.iter_bytes():
                    _extend(content, chunk)
                return httpx.Response(200, headers=response.headers, content=bytes(content))
            finally:
                response.close()

        return await asyncio.to_thread(send)


class RemoteScanner:
    """Reusable blocking client. An optional threading.Event cancels an individual call."""

    def __init__(
        self,
        *,
        base_url,
        api_key=None,
        timeout=60.0,
        max_connections=16,
        transport=None,
        return_downscaled_media=False,
        downscale=None,
    ):
        self._stack = ExitStack()
        if isinstance(transport, httpx.BaseTransport):
            self._stack.callback(transport.close)
            transport = _BlockingTransport(transport)
        self._delegate = AsyncRemoteScanner(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            max_connections=max_connections,
            transport=transport,
            return_downscaled_media=return_downscaled_media,
            downscale=downscale,
        )
        self._lock = Lock()
        self._portal = None
        self._cleanup = weakref.finalize(self, self._stack.close)

    def _open(self):
        if not self._cleanup.alive:
            raise RemoteError("Scanner is closed")
        if self._portal is None:
            # One private event loop per active scanner, shared by concurrent callers.
            # All network I/O uses the same cancellable HTTP connection pool.
            self._portal = self._stack.enter_context(start_blocking_portal())
            self._stack.callback(self._portal.call, self._delegate.close)
        return self._portal

    def __enter__(self):
        with self._lock:
            self._open().call(self._delegate.__aenter__)
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        with self._lock:
            self._cleanup()

    def _send(self, request, cancel_event):
        if cancel_event is not None:
            if not isinstance(cancel_event, Event):
                raise TypeError("Expected a threading.Event")
            if cancel_event.is_set():
                raise CancelledError()
        with self._lock:
            future = self._open().start_task_soon(self._delegate._send, request, cancel_event)
        try:
            return future.result()
        finally:
            if not future.done():
                future.cancel()

    def plan(self, *, cancel_event=None, **options) -> dict:
        return self._send(_Request(_PLAN, **options), cancel_event)

    def scan(self, value=None, *, cancel_event=None, **options) -> ScanResult:
        return self._send(_Request(_SCAN, value, **options), cancel_event)

    def scan_file(self, path, *, cancel_event=None) -> ScanResult:
        return self._send(_FileRequest(path), cancel_event)

    def scan_batch(self, inputs, *, policy=None, cancel_event=None) -> list[ScanResult]:
        return self._send(_Request(_BATCH, inputs, policy=policy), cancel_event)

    def scan_policies(self, value=None, *, policies, cancel_event=None, **options) -> dict[str, ScanResult]:
        return self._send(_Request(_POLICIES, value, policies=policies, **options), cancel_event)


class AsyncRemoteScanner:
    """Nonblocking client with independent cancellation and a shared connection pool."""

    def __init__(
        self,
        *,
        base_url,
        api_key=None,
        timeout=60.0,
        max_connections=16,
        transport=None,
        return_downscaled_media=False,
        downscale=None,
    ):
        if type(return_downscaled_media) is not bool:
            raise TypeError("return_downscaled_media must be a boolean")
        self.return_downscaled_media = return_downscaled_media
        self.downscale = DEFAULT_DOWNSCALE.override(downscale)
        self._downscale_defaults = _wire(downscale) if downscale is not None else {}
        self._client = _http(httpx.AsyncClient, base_url, api_key, timeout, max_connections, transport)
        self._timeout = timeout
        self._slots = asyncio.Semaphore(max_connections)
        self._pending = set()
        self._closing = None

    async def __aenter__(self):
        await self._client.__aenter__()
        return self

    async def __aexit__(self, *args):
        await self.close()

    async def close(self):
        if self._closing is None:
            self._closing = asyncio.create_task(self._shutdown())
        await asyncio.shield(self._closing)

    async def _shutdown(self):
        pending = tuple(self._pending)
        for job in pending:
            job.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await self._client.aclose()

    async def _request(self, request):
        # Admission precedes reading paths. HTTPX's own pool limit is otherwise
        # reached only after the entire attachment has been read into memory.
        async with self._slots:
            return await self._exchange(request)

    async def _exchange(self, request):
        if request.route == _FILE:
            outbound = self._client.build_request("POST", request.route, **await request.body())
        else:
            body = await asyncio.to_thread(request.body) if request.uploads else request.body()
            outbound = self._client.build_request("POST", request.route, **body)
            if int(outbound.headers.get("content-length", 0)) > _MAX_UPLOAD:
                raise ValueError("Upload exceeds the byte limit")
            if request.uploads:
                outbound.stream = _MultipartBody(outbound.stream)
        response = await self._client.send(outbound, stream=True)
        try:
            _check(response)
            if request.route == _FILE:
                request.verify(response.headers)
            data = bytearray()
            async for chunk in response.aiter_bytes():
                _extend(data, chunk)
        finally:
            await response.aclose()
        return await asyncio.to_thread(request.parse, response.headers.get("content-type", ""), bytes(data))

    async def _send(self, request, cancel_event=None):
        if self._closing is not None:
            raise RemoteError("Scanner is closed")
        if request.route in {_SCAN, _POLICIES}:
            if self.return_downscaled_media:
                request.options.setdefault("return_downscaled_media", True)
            if "downscale" in request.options or self._downscale_defaults:
                overrides = request.options.get("downscale", {})
                self.downscale.override(overrides)  # Validate without overriding omitted server defaults.
                request.options["downscale"] = {**self._downscale_defaults, **overrides}
        job = asyncio.create_task(self._request(request))
        self._pending.add(job)

        async def watch():
            while not cancel_event.is_set():
                await asyncio.sleep(0.025)
            # Cancel the actual HTTP task once. Cancelling its entire portal scope
            # repeatedly can interrupt the transport's own socket cleanup.
            job.cancel()

        watcher = asyncio.create_task(watch()) if cancel_event is not None else None
        try:
            return await asyncio.wait_for(job, timeout=self._timeout)
        except (asyncio.TimeoutError, httpx.TimeoutException):
            raise RemoteError("NotSoSafety request timed out") from None
        except httpx.HTTPError:
            raise RemoteError("NotSoSafety request failed") from None
        finally:
            self._pending.discard(job)
            if watcher is not None:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)

    async def plan(self, **options) -> dict:
        return await self._send(_Request(_PLAN, **options))

    async def scan(self, value=None, **options) -> ScanResult:
        return await self._send(_Request(_SCAN, value, **options))

    async def scan_file(self, path) -> ScanResult:
        return await self._send(_FileRequest(path))

    async def scan_batch(self, inputs, *, policy=None) -> list[ScanResult]:
        return await self._send(_Request(_BATCH, inputs, policy=policy))

    async def scan_policies(self, value=None, *, policies, **options) -> dict[str, ScanResult]:
        return await self._send(_Request(_POLICIES, value, policies=policies, **options))
