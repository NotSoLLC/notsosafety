"""Self-hosted scan API. Each worker owns one reusable, explicitly configured scanner."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import secrets
import tempfile
from collections.abc import Mapping
from concurrent.futures import CancelledError, Future
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Event

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect

from ..censor_rules import RULE_ONLY_KINDS
from .batching import BatchFull, Batching
from .cli import (
    censor_arguments,
    censor_options,
    device_argument,
    security_arguments,
    security_options,
)
from .client import ScanInput, Scanner
from .devices import DeviceError
from .downscale import DEFAULT_DOWNSCALE, IMAGE_FORMATS, VIDEO_FORMATS
from .files import _Spool, detect_type
from .result import MAX_DOWNSCALED_BYTES, MAX_VIDEO_BYTES
from .rules import PRESETS, Policy

_MIB = 1024 * 1024
_BATCH_LIMIT = 32
_POLICY_LIMIT = 16
_FRAME_LIMIT = 16 * _MIB
_FRAME_COUNT = 32
_RESPONSE_LIMIT = 64 * _MIB
_COMMON = {"policy", "thresholds", "disable"}
_ITEM = _COMMON | {"text", "filename", "mime_type"}
_SCAN = _ITEM | {
    "sampling",
    "fps",
    "min_frames",
    "max_frames",
    "scene_threshold",
    "return_flagged_frames",
    "return_downscaled_media",
    "downscale",
    "return_downscaled_image",
    "return_downscaled_video",
    "max_flagged_frames",
    "max_flagged_bytes",
    "stop_on_flag",
    "censor",
    "censor_style",
    "censor_words",
    "censor_patterns",
    "contact_rules",
    "censor_character",
    "rescan_censored",
}
_OVERRIDES = {
    "thresholds",
    "disable",
    "sampling",
    "fps",
    "min_frames",
    "max_frames",
    "scene_threshold",
    "stop_on_flag",
    "censor_patterns",
    "censor_words",
    "censor",
    "contact_rules",
    "censor_style",
    "censor_character",
    "rescan_censored",
}


def _bad():
    return HTTPException(422, "Invalid scan request")


def _json_options(raw):
    def unique(items):
        data = dict(items)
        if len(data) != len(items):
            raise _bad()
        return data

    def invalid_constant(_):
        raise _bad()

    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid_constant)


def _policy(value, allow, permitted):
    if isinstance(value, str) and value in PRESETS:
        if value not in permitted:
            raise HTTPException(403, "Policy is disabled")
        return value
    if isinstance(value, dict):
        if not allow:
            raise HTTPException(403, "Custom policies are disabled")
        custom = Policy(**value)
        if custom.preset not in permitted:
            raise HTTPException(403, "Policy is disabled")
        return custom
    raise _bad()


def _validate(options, allowed, allow, permitted):
    if not isinstance(options, dict) or options.keys() - allowed:
        raise _bad()
    opts = options.copy()
    if not allow and opts.keys() & _OVERRIDES:
        raise HTTPException(403, "Scan overrides are disabled")
    if any(v is None and k != "scene_threshold" for k, v in opts.items()):
        raise _bad()
    for key in ("has_audio", "return_flagged_frames", "return_downscaled_media", "return_downscaled_image",
                "return_downscaled_video", "stop_on_flag", "rescan_censored"):
        if key in opts and type(opts[key]) is not bool:
            raise _bad()
    for key in ("fps", "scene_threshold"):
        value = opts.get(key)
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            raise _bad()
    for key, limit in (("max_flagged_bytes", _FRAME_LIMIT), ("max_flagged_frames", _FRAME_COUNT)):
        if key in opts and (type(opts[key]) is not int or not 1 <= opts[key] <= limit):
            raise _bad()
    if "policy" in opts:
        opts["policy"] = _policy(opts["policy"], allow, permitted)
    for field in ("text", "filename", "mime_type"):
        if field in opts and not isinstance(opts[field], str):
            raise _bad()
    if "text" in opts and (not opts["text"].strip() or len(opts["text"]) > 1_000_000):
        raise _bad()
    if "filename" in opts:
        opts["filename"] = opts["filename"].replace("\\", "/").rsplit("/", 1)[-1]
    if "disable" in opts and not isinstance(opts["disable"], list):
        raise _bad()
    return opts


class _UploadParser(MultiPartParser):
    """Bound every part while streaming and own spools even if the parser is interrupted."""

    def __init__(self, headers, stream, file_limit):
        super().__init__(headers, stream, max_files=_BATCH_LIMIT, max_fields=1, max_part_size=_MIB)
        self.file_limit = file_limit
        self.opened = []
        self.complete = False

    def on_part_begin(self):
        super().on_part_begin()
        self.header_size = 0

    def _header_bytes(self, count):
        self.header_size += count
        if self.header_size > 16 * 1024:
            raise HTTPException(413, "Multipart headers too large")

    def on_header_field(self, data, start, end):
        self._header_bytes(end - start)
        super().on_header_field(data, start, end)

    def on_header_value(self, data, start, end):
        self._header_bytes(end - start)
        super().on_header_value(data, start, end)

    def on_headers_finished(self):
        super().on_headers_finished()
        self.part_size = 0
        if self._current_part.file is not None:
            self.opened.append(self._current_part.file)

    def on_part_data(self, data, start, end):
        self.part_size += end - start
        limit = self.file_limit if self._current_part.file else _MIB
        if self.part_size > limit:
            raise HTTPException(413, "Request part too large")
        super().on_part_data(data, start, end)

    def on_end(self):
        self.complete = True

    def close(self):
        # Older Starlette releases only close temporary files on MultiPartException.
        for upload in self.opened:
            upload.file.close()


async def _parse(request, limit, file_limit):
    length = int(request.headers.get("content-length", "0"))
    if not 0 <= length <= limit:
        raise HTTPException(413, "Request too large")
    size = 0
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type == "multipart/form-data":

        async def bounded():
            nonlocal size
            async for chunk in request.stream():
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, "Request too large")
                yield chunk

        parser = _UploadParser(request.headers, bounded(), file_limit)
        try:
            form = await parser.parse()
            if not parser.complete or len(form.multi_items()) != len(form):
                raise _bad()
            files = {}
            opts = {}
            for key, obj in form.multi_items():
                if key == "options" and isinstance(obj, str):
                    opts = _json_options(obj)
                elif key != "options" and isinstance(obj, UploadFile):
                    files[key] = (await obj.read(), obj.filename)
                else:
                    raise _bad()
            return opts, files
        except MultiPartException:
            raise _bad() from None
        finally:
            parser.close()
    if content_type not in ("application/json", ""):
        raise HTTPException(415, "Use JSON or multipart/form-data")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > min(limit, _MIB):
            raise HTTPException(413, "Request too large")
        body.extend(chunk)
    return _json_options(body.decode("utf-8") or "{}"), {}


def _take(files, key, options, max_bytes):
    data, name = files.pop(key, (None, None))
    if data is not None:
        if not data or len(data) > max_bytes:
            raise _bad()
        if name and name != "upload":
            options.setdefault("filename", name.replace("\\", "/").rsplit("/", 1)[-1])
    elif "text" not in options or {"filename", "mime_type"} & options.keys():
        raise _bad()
    return data


def _response(result):
    parts = {}
    total = 0

    def encode(scan):
        nonlocal total
        data = scan.to_dict()
        for name, copy, limit in (
            ("downscaled_image", scan.downscaled_image, MAX_DOWNSCALED_BYTES),
            ("downscaled_video", scan.downscaled_video, MAX_VIDEO_BYTES),
        ):
            if copy is None:
                continue
            if len(copy.buffer) > limit:
                raise HTTPException(413, "Media response exceeds server limit")
            key = name.replace("_", "-")
            part = (None, copy.mime_type, copy.buffer)
            if parts.setdefault(key, part) != part:
                raise RuntimeError("Inconsistent media output")
            data[name]["part_id"] = key
        for item, frame in zip(data.get("flagged_frames", []), scan.flagged_frames, strict=True):
            # Two different samples may be pixel-identical. Only reuse a part for
            # repeat references to the same sample of this policy comparison.
            key = f"frame-{frame.frame}"
            if key not in parts:
                total += len(frame.buffer)
                if total > _FRAME_LIMIT or sum(k.startswith("frame-") for k in parts) >= _FRAME_COUNT:
                    raise HTTPException(413, "Frame response exceeds server limit")
                parts[key] = (frame.timestamp_s, "image/png", frame.buffer)
            elif parts[key] != (frame.timestamp_s, "image/png", frame.buffer):
                raise RuntimeError("Inconsistent frame output")
            item["part_id"] = key
        return data

    if isinstance(result, list):
        data = [encode(x) for x in result]
    elif isinstance(result, Mapping):
        data = {key: encode(value) for key, value in result.items()}
    else:
        data = encode(result)
    response = JSONResponse(data)
    if len(response.body) > _RESPONSE_LIMIT:
        raise HTTPException(413, "Response exceeds server limit")
    if not parts:
        return response
    boundary = "nss-" + secrets.token_hex(20)
    chunks = [
        f"--{boundary}\r\nContent-Type: application/json\r\n\r\n".encode(),
        response.body,
    ]
    for key, (_, mime, payload) in parts.items():
        chunks.extend(
            [
                f"\r\n--{boundary}\r\nContent-Type: {mime}\r\nContent-ID: <{key}>\r\n\r\n".encode(),
                payload,
            ]
        )
    chunks.append(f"\r\n--{boundary}--\r\n".encode())
    size = sum(map(len, chunks))
    if size > _RESPONSE_LIMIT:
        raise HTTPException(413, "Response exceeds server limit")

    async def stream():
        for chunk in chunks:
            for start in range(0, len(chunk), 65536):
                yield chunk[start : start + 65536]

    return StreamingResponse(
        stream(), media_type=f"multipart/mixed; boundary={boundary}", headers={"Content-Length": str(size)}
    )


class _Dispatch:
    """Own a parsed request until a worker takes it or the caller abandons it."""

    def __init__(self, route, options, files):
        self.args = (route, options, files)
        self.claimed = Future()
        self.cancelled = Event()

    def run(self, invoke):
        if not self.claimed.set_running_or_notify_cancel():
            raise CancelledError
        try:
            return invoke(*self.args, self.cancelled)
        finally:
            self.args = ()

    def stop(self, work):
        self.cancelled.set()
        # Only return a permit early if the executor has not begun the call.
        # The executor queue itself can still hold the callable indefinitely.
        if self.claimed.cancel():
            self.args = ()
            work.cancel()


async def _stream_file(request, directory, limit, owned):
    """Receive one file without allocating the multipart parser's in-memory snapshot."""
    if request.headers.get("content-type") != "application/octet-stream" or "content-encoding" in request.headers:
        raise HTTPException(415, "Expected raw file bytes")
    length = request.headers.get("content-length", "")
    if not length.isascii() or not length.isdigit() or len(length) > 19:
        raise HTTPException(411, "Provide Content-Length")
    size = int(length)
    if size > limit:
        raise HTTPException(413, "File too large")
    if not size:
        raise _bad()
    digest = hashlib.sha256()
    received = 0
    with tempfile.NamedTemporaryFile(dir=directory, prefix="scan-", delete=False) as target:
        path = Path(target.name)
        owned.append(path)
        async for chunk in request.stream():
            received += len(chunk)
            if received > size:
                raise HTTPException(413, "File too large")
            if chunk:
                digest.update(chunk)
                await run_in_threadpool(target.write, chunk)
    if received != size:
        raise _bad()
    return {"size": size, "sha256": digest.hexdigest()}, {"file": path}


def create_app(
    scanner: Scanner,
    *,
    api_key=None,
    allow_overrides=False,
    allow_frames=False,
    allow_video=False,
    warmup=False,
    max_pending=8,
    max_request_bytes=128 * _MIB,
    upload_timeout=60.0,
    scan_timeout=120.0,
    allowed_policies=None,
    spool_dir=None,
    max_stream_bytes=5_000_000_000,
    stream_timeout=1800.0,
):
    """Create the service. Only the operator may choose weights, devices and providers."""
    if api_key is not None and (
        not isinstance(api_key, str)
        or not api_key
        or not api_key.isascii()
        or not api_key.isprintable()
        or " " in api_key
    ):
        raise ValueError("Expected a nonempty printable ASCII API key without spaces")
    if any(type(v) is not int or v < 1 for v in (max_pending, max_request_bytes)):
        raise ValueError("Limits must be positive integers")
    if any(
        type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in (upload_timeout, scan_timeout)
    ):
        raise ValueError("Timeouts must be finite positive seconds")
    if allowed_policies is None:
        # An explicit preset would replace a configured policy and its client thresholds.
        locked = scanner._base.name != "standard" or bool(scanner._base.client)
        allowed_policies = () if locked and not allow_overrides else PRESETS
    permitted = tuple(allowed_policies)
    if isinstance(allowed_policies, str) or not set(permitted) <= set(PRESETS):
        raise ValueError("Expected a collection of valid preset names")
    workers = {}
    if spool_dir is not None:
        if not api_key or not Path(spool_dir).is_dir():
            raise ValueError("Streaming requires an API key and an existing private directory")
        if type(max_stream_bytes) is not int or not 1 <= max_stream_bytes <= 5_000_000_000:
            raise ValueError("Invalid streaming limit")
        if not math.isfinite(stream_timeout) or stream_timeout <= 0:
            raise ValueError("Invalid streaming timeout")
    stream_slot = asyncio.Semaphore(1)
    uploads = set()
    stopping = False

    @asynccontextmanager
    async def lifespan(_app):
        nonlocal stopping
        try:
            if warmup:
                await run_in_threadpool(scanner.warmup)
            yield
        finally:
            stopping = True
            for upload in uploads:
                upload.cancel()
            for work, dispatch in workers.items():
                dispatch.stop(work)
            if uploads or workers:
                await asyncio.gather(*uploads, *workers, return_exceptions=True)
            await run_in_threadpool(scanner.close)

    app = FastAPI(
        title="NotSoSafety SDK",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    admission = asyncio.Semaphore(max_pending)
    neural = sorted(scanner._censor.kinds) if scanner._censor else []
    capabilities = {
        "schema_version": 1,
        "policies": list(permitted),
        "censor_kinds": [*RULE_ONLY_KINDS, *neural, "custom"]
        if "text" in scanner.checks.enabled and allow_overrides
        else [],
        "allow_overrides": allow_overrides,
        "return_flagged_frames": allow_frames,
        "return_downscaled_media": allow_frames or allow_video,
        "downscale": vars(scanner.downscale).copy(),
        "return_downscaled_image": allow_frames,
        "max_downscaled_bytes": scanner.downscale.max_image_bytes,
        "return_downscaled_video": allow_video,
        "max_video_bytes": scanner.downscale.max_video_bytes,
        "max_video_seconds": scanner.downscale.max_video_seconds,
        "max_request_bytes": max_request_bytes,
        "max_file_bytes": scanner.file_limits.max_input_bytes,
        "max_options_bytes": _MIB,
        "max_pending": max_pending,
        "upload_timeout_s": upload_timeout,
        "scan_timeout_s": scan_timeout,
        "max_batch_items": _BATCH_LIMIT,
        "max_policies": _POLICY_LIMIT,
        "max_flagged_bytes": _FRAME_LIMIT,
        "max_flagged_frames": _FRAME_COUNT,
        "max_response_bytes": _RESPONSE_LIMIT,
    }

    @app.get("/ready")
    async def ready():
        result = await run_in_threadpool(scanner.readiness)
        return JSONResponse({"ready": result["ready"]}, status_code=200 if result["ready"] else 503)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    def invoke(route, opts, files, cancelled):
        if cancelled.is_set():
            raise CancelledError()
        if not isinstance(opts, dict):
            raise _bad()
        if route == "file":
            path = files["file"]
            if opts["size"] <= min(scanner.file_limits.max_input_bytes, 128 * _MIB):
                value = path
            else:
                with path.open("rb") as source:
                    value = _Spool(path, source.read(8192))
            result = scanner.scan(value, _cancelled=cancelled, return_downscaled_media=False)
            response = _response(result)
            response.headers["X-Content-SHA256"] = opts["sha256"]
            response.headers["X-Content-Bytes"] = str(opts["size"])
            return response
        if route == "plan":
            if files:
                raise _bad()
            config = _validate(opts, _COMMON | {"kind", "has_audio"}, allow_overrides, permitted)
            return JSONResponse({**scanner.plan(**config), "capabilities": capabilities})
        if route == "batch":
            if set(opts) - {"items", "policy"} or not isinstance(opts.get("items"), list):
                raise _bad()
            if not 1 <= len(opts["items"]) <= _BATCH_LIMIT:
                raise _bad()
            batch = []
            for i, item in enumerate(opts["items"]):
                options = _validate(item, _ITEM, allow_overrides, permitted)
                value = _take(files, f"file_{i}", options, scanner.file_limits.max_input_bytes)
                batch.append(ScanInput(value, **options))
            if files:
                raise _bad()
            policy = _policy(opts["policy"], allow_overrides, permitted) if "policy" in opts else None
            return _response(scanner.scan_batch(batch, policy=policy, _cancelled=cancelled))
        if route == "policies":
            names = opts.pop("policies", None)
            if not isinstance(names, list) or not 1 <= len(names) <= _POLICY_LIMIT:
                raise _bad()
            policies = [_policy(p, allow_overrides, permitted) for p in names]
            options = _validate(opts, _SCAN - {"policy", "thresholds"}, allow_overrides, permitted)
        else:
            options = _validate(opts, _SCAN, allow_overrides, permitted)
        value = _take(files, "file", options, scanner.file_limits.max_input_bytes)
        if files:
            raise _bad()
        # A grouped request needs permission only for the actual upload type.
        # Use the same byte signature as the scanner, never a filename or MIME hint.
        kind = None
        if options.get("return_downscaled_media") and value is not None:
            kind = detect_type(value).partition("/")[0]
        if not allow_frames and (
            options.get("return_flagged_frames") or options.get("return_downscaled_image", kind == "image")
        ):
            raise HTTPException(403, "Image output is disabled")
        if not allow_video and options.get("return_downscaled_video", kind == "video"):
            raise HTTPException(403, "Video output is disabled")
        # Local scanner defaults must never opt an HTTP caller into binary output.
        if scanner.return_downscaled_media:
            options.setdefault("return_downscaled_media", False)
        if "downscale" in options:
            options["downscale"] = scanner.downscale.restricted(options["downscale"])
        if route == "policies":
            return _response(scanner.scan_policies(value, policies=policies, _cancelled=cancelled, **options))
        return _response(scanner.scan(value, _cancelled=cancelled, **options))

    def release(owned, streaming):
        admission.release()
        if streaming:
            stream_slot.release()
        for path in owned:
            path.unlink(missing_ok=True)

    def finished(work):
        dispatch = workers.pop(work)
        release(dispatch.owned, dispatch.streaming)
        # A timed-out or disconnected caller no longer awaits this future.
        if not work.cancelled():
            work.exception()

    async def execute(request, route):
        # A permit belongs to the upload first, then to the worker until it really
        # stops. Cancelling the HTTP task cannot preempt a native inference call.
        streaming = route == "file"
        owned = []
        if streaming and stream_slot.locked():
            raise HTTPException(503, "File scanner busy", headers={"Retry-After": "3"})
        await admission.acquire()
        try:
            if streaming:
                await stream_slot.acquire()
                upload = asyncio.create_task(_stream_file(request, spool_dir, max_stream_bytes, owned))
            else:
                upload = asyncio.create_task(
                    _parse(request, max_request_bytes, scanner.file_limits.max_input_bytes)
                )
            uploads.add(upload)
            try:
                options, files = await asyncio.wait_for(upload, stream_timeout if streaming else upload_timeout)
            except asyncio.CancelledError:
                if stopping:
                    raise HTTPException(503, "Service shutting down") from None
                raise
            finally:
                uploads.discard(upload)
            if stopping:
                raise HTTPException(503, "Service shutting down")
            dispatch = _Dispatch(route, options, files)
            dispatch.owned = owned
            dispatch.streaming = streaming
            del upload, options, files
            work = asyncio.get_running_loop().run_in_executor(None, dispatch.run, invoke)
        except BaseException:
            release(owned, streaming)
            raise
        workers[work] = dispatch
        work.add_done_callback(finished)
        # The full request body has been consumed. The next ASGI receive reports
        # disconnection without polling or competing with the multipart parser.
        disconnected = asyncio.create_task(request.receive())
        try:
            done, _ = await asyncio.wait(
                (work, disconnected),
                timeout=scan_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if work in done:
                if stopping and dispatch.cancelled.is_set():
                    raise HTTPException(503, "Service shutting down")
                return work.result()
            if disconnected in done:
                raise ClientDisconnect()
            raise HTTPException(504, "Scan deadline exceeded")
        finally:
            if not work.done():
                dispatch.stop(work)
            disconnected.cancel()
            await asyncio.gather(disconnected, return_exceptions=True)

    def endpoint(route):
        async def serve(request: Request):
            if api_key is not None and not secrets.compare_digest(
                request.headers.get("authorization", "").encode(),
                f"Bearer {api_key}".encode(),
            ):
                raise HTTPException(401, "Unauthorized", headers={"WWW-Authenticate": "Bearer"})
            if stopping:
                raise HTTPException(503, "Service shutting down")
            if admission.locked():
                raise HTTPException(503, "Scan queue full", headers={"Retry-After": "1"})
            try:
                response = await execute(request, route)
                response.headers["Cache-Control"] = "no-store"
                return response
            except (ClientDisconnect, CancelledError):
                raise HTTPException(400, "Request interrupted") from None
            except asyncio.TimeoutError:
                raise HTTPException(408, "Upload timeout", headers={"Connection": "close"}) from None
            except BatchFull:
                raise HTTPException(503, "Scan queue full", headers={"Retry-After": "1"}) from None
            except DeviceError:
                raise HTTPException(503, "Requested device unavailable") from None
            except (
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                OverflowError,
                RecursionError,
            ):
                raise _bad() from None
            except (RuntimeError, ImportError, OSError):
                raise HTTPException(503, "Runtime unavailable") from None

        return serve

    for path, route in (
        ("plan", "plan"),
        ("scan", "scan"),
        ("scan/batch", "batch"),
        ("scan/policies", "policies"),
    ):
        app.add_api_route("/v1/" + path, endpoint(route), methods=["POST"], name=route)
    if spool_dir is not None:
        capabilities.update(max_stream_bytes=max_stream_bytes, stream_timeout_s=stream_timeout)
        app.add_api_route("/v1/scan/file", endpoint("file"), methods=["POST"], name="file")
    return app


def _quality(value):
    if value == "passthrough":
        return value
    if value.isdecimal() and 1 <= int(value) <= 100:
        return int(value)
    raise argparse.ArgumentTypeError("Expected passthrough or a quality from 1 to 100")


def main(argv=None):
    import uvicorn

    parser = argparse.ArgumentParser(prog="notsosafety-server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", default="small", choices=("nano", "small", "large"))
    parser.add_argument("--vision", choices=("nano", "small", "large"))
    parser.add_argument("--text-model", choices=("small", "base", "large"))
    parser.add_argument("--audio-events", choices=("small", "base", "large"))
    device_argument(parser)
    parser.add_argument("--device-profile", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-wait-ms", type=float)
    parser.add_argument("--policy", choices=PRESETS, default="standard")
    policies = parser.add_mutually_exclusive_group()
    policies.add_argument("--allow-policy", choices=PRESETS, action="append")
    policies.add_argument("--no-allow-policies", action="store_true", help="Reject explicit client policy presets")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--allow-overrides", action="store_true")
    parser.add_argument("--allow-frames", action="store_true")
    parser.add_argument("--allow-video", action="store_true")
    parser.add_argument("--image-format", choices=IMAGE_FORMATS, default=DEFAULT_DOWNSCALE.image_format)
    parser.add_argument("--image-quality", type=_quality, default=DEFAULT_DOWNSCALE.image_quality)
    parser.add_argument("--video-format", choices=VIDEO_FORMATS, default=DEFAULT_DOWNSCALE.video_format)
    parser.add_argument("--video-quality", type=_quality, default=DEFAULT_DOWNSCALE.video_quality)
    for key, limit in vars(DEFAULT_DOWNSCALE).items():
        if key.startswith("max_"):
            parser.add_argument("--" + key.replace("_", "-"), type=int, default=limit)
    parser.add_argument("--max-pending", type=int, default=8)
    parser.add_argument("--max-request-bytes", type=int, default=128 * _MIB)
    parser.add_argument("--upload-timeout", type=float, default=60.0, help="Upload deadline in seconds")
    parser.add_argument("--scan-timeout", type=float, default=120.0, help="Scan deadline in seconds")
    parser.add_argument("--spool-dir", type=Path, help="Private disk directory enabling streamed /v1/scan/file uploads")
    parser.add_argument(
        "--max-stream-bytes", type=int, default=5_000_000_000, help="Maximum bytes accepted by /v1/scan/file"
    )
    parser.add_argument("--stream-timeout", type=float, default=1800.0, help="Streamed upload deadline in seconds")
    parser.add_argument(
        "--native-vision-dir", type=Path, help="Load the in-process PyTorch Large vision backend from this directory"
    )
    parser.add_argument("--temporal-model-dir", type=Path, help="Optional temporal video model directory for --native-vision-dir")
    parser.add_argument(
        "--require-acceleration",
        action="store_true",
        help="Require CUDA BF16, CUDA graphs, NVDEC and fused hybrid video decoding",
    )
    parser.add_argument("--vision-device", choices=("cuda", "cpu"), default="cuda", help="Device for --native-vision-dir")
    parser.add_argument("--vision-batch-size", type=int, default=8, help="Batch size for --native-vision-dir")
    parser.add_argument(
        "--vision-video-decode",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Video decode mode for --native-vision-dir",
    )
    parser.add_argument("--no-cuda-graphs", action="store_true", help="Disable CUDA graph capture for --native-vision-dir")
    censor_arguments(parser)
    security_arguments(parser)
    args = parser.parse_args(argv)
    vision_api_key = os.environ.get("NOTSOSAFETY_VISION_API_KEY")
    if args.native_vision_dir is None and (
        args.temporal_model_dir is not None
        or args.require_acceleration
        or args.no_cuda_graphs
        or vision_api_key is not None
    ):
        parser.error("Native vision options and NOTSOSAFETY_VISION_API_KEY require --native-vision-dir")
    vision_backend = None
    vision_size = args.vision
    try:
        if args.native_vision_dir is not None:
            from ..gpu import NativeVision

            if vision_size is None:
                vision_size = NativeVision.size
            vision_backend = NativeVision(
                args.native_vision_dir,
                temporal_dir=args.temporal_model_dir,
                device=args.vision_device,
                batch_size=args.vision_batch_size,
                graphs=not args.no_cuda_graphs,
                video_decode=args.vision_video_decode,
                require_acceleration=args.require_acceleration,
            )
        scanner = Scanner.from_pretrained(
            args.model,
            device=args.device,
            vision=vision_size,
            text=args.text_model,
            audio_events=args.audio_events,
            vision_backend=vision_backend,
            cache_dir=args.cache_dir,
            policy=args.policy,
            threads=args.threads,
            device_profile=args.device_profile,
            coreml_specialize=args.coreml_specialize,
            coreml_cache_dir=args.coreml_cache_dir,
            batching=Batching(max_wait_ms=args.batch_wait_ms) if args.batch_wait_ms is not None else None,
            **security_options(args),
            downscale={key: getattr(args, key) for key in vars(DEFAULT_DOWNSCALE)},
            **censor_options(args),
        )
    except DeviceError as exc:
        if vision_backend is not None:
            vision_backend.close()
        parser.error(str(exc))
    except (ValueError, TypeError, OSError, ImportError, RuntimeError):
        if vision_backend is not None:
            vision_backend.close()
        parser.error("Invalid server settings or unreadable security configuration")
    try:
        app_options = dict(
            api_key=os.environ.get("NOTSOSAFETY_API_KEY"),
            allow_overrides=args.allow_overrides,
            allow_frames=args.allow_frames,
            allow_video=args.allow_video,
            warmup=args.warmup,
            allowed_policies=() if args.no_allow_policies else args.allow_policy,
            max_pending=args.max_pending,
            max_request_bytes=args.max_request_bytes,
            upload_timeout=args.upload_timeout,
            scan_timeout=args.scan_timeout,
            spool_dir=args.spool_dir,
            max_stream_bytes=args.max_stream_bytes,
            stream_timeout=args.stream_timeout,
        )
        try:
            if vision_api_key is not None:
                from ..gpu.server import create_app as create_native_app

                app = create_native_app(scanner, vision_api_key=vision_api_key, **app_options)
            else:
                app = create_app(scanner, **app_options)
        except (ValueError, TypeError, OSError):
            parser.error("Invalid server settings or unreadable security configuration")
        uvicorn.run(app, host=args.host, port=args.port, access_log=False, proxy_headers=False)
    finally:
        scanner.close()


if __name__ == "__main__":
    main()
