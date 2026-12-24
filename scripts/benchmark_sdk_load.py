"""Stress an installed local scanner offline with generated text, audio and video."""

from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import json
import math
import os
import secrets
import socket
import stat
import statistics
import subprocess
import sys
import tempfile
import time
import weakref
from collections import Counter
from concurrent.futures import CancelledError
from contextlib import asynccontextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from notsosafety import AsyncScanner, BatchFull, Batching, Checks, ScanInput, Scanner
from notsosafety.omni.devices import PROVIDERS, DeviceError, profile_host

LABEL = "text/scam/phishing"
STAGES = {"vision", "text", "audio_events", "ocr.detection", "ocr.orientation", "ocr.recognition"}


class ObservedScanner(Scanner):
    """Distinguish a cancelled decoder from a disconnected but completed scan."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.worker_cancelled = Event()

    def scan(self, *args, **kwargs):
        try:
            return super().scan(*args, **kwargs)
        except CancelledError:
            self.worker_cancelled.set()
            raise


def summary(values):
    return {
        "median_ms": round(statistics.median(values), 2),
        "p95_ms": round(sorted(values)[math.ceil(len(values) * 0.95) - 1], 2),
        "p99_ms": round(sorted(values)[math.ceil(len(values) * 0.99) - 1], 2),
        "max_ms": round(max(values), 2),
    }


class Timings:
    """Keep a latency histogram instead of retaining millions of request objects."""

    def __init__(self):
        self.bins = Counter()
        self.maximum = 0
        self.count = 0

    def add(self, ms):
        self.maximum = max(self.maximum, ms)
        self.count += 1
        # Use 10 microsecond bins below one second and millisecond bins above.
        self.bins[round(ms, 2) if ms < 1000 else round(ms)] += 1

    def summary(self):
        if not self.count:
            raise ValueError("Expected at least one timing sample")
        ordered = sorted(self.bins.items())

        def rank(k):
            for value, count in ordered:
                k -= count
                if k <= 0:
                    # A rounded bin can sit just above the exact maximum.
                    return min(value, round(self.maximum, 2))
            raise AssertionError("Missing timing sample")

        n = self.count
        return {
            "median_ms": round((rank((n + 1) // 2) + rank(n // 2 + 1)) / 2, 2),
            "p95_ms": rank(math.ceil(n * 0.95)),
            "p99_ms": rank(math.ceil(n * 0.99)),
            "max_ms": round(self.maximum, 2),
        }


class Traffic:
    def __init__(self):
        self.latency = Timings()
        self.queue = Timings()
        self.changed = self.errors = self.overlap = self.media_bytes = 0

    def __len__(self):
        return self.latency.count

    def record(self, latency, queue, changed, errors, overlap, media_bytes):
        self.latency.add(latency)
        self.queue.add(queue)
        self.changed += changed
        self.errors += errors
        self.overlap += overlap
        self.media_bytes += media_bytes

    def stats(self, elapsed):
        return {
            "completed": len(self),
            "per_second_including_drain": round(len(self) / elapsed, 2),
            "latency": self.latency.summary(),
            "queue": self.queue.summary(),
            "changed": self.changed,
            "errors": self.errors,
        }


def high_water_mib():
    if sys.platform == "win32":
        return None
    import resource

    return round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024),
        1,
    )


def video(seconds):
    from PIL import Image, ImageDraw, ImageFont

    with TemporaryDirectory() as directory:
        png = Path(directory) / "card.png"
        output = png.with_suffix(".mp4")
        image = Image.new("RGB", (320, 180), "white")
        ImageDraw.Draw(image).text(
            (18, 38), "LIBRARY OPEN\nTODAY AT TEN", fill="black", font=ImageFont.load_default(size=32)
        )
        image.save(png)
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-loop",
                "1",
                "-framerate",
                "2",
                "-i",
                str(png),
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=16000",
                "-c:v",
                "mpeg4",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-t",
                str(seconds),
                str(output),
            ],
            timeout=120,
            check=True,
        )
        return output.read_bytes()


def placed(routes, device, stages=STAGES):
    """Require actual inference evidence, not just a registered execution provider."""
    if not isinstance(routes, dict) or routes.keys() != stages:
        return False
    for route in routes.values():
        if (
            not isinstance(route, dict)
            or route.get("requested") != device
            or route.get("device") != device
            or route.get("provider") != PROVIDERS[device]
            or "fallback_reason" in route
            or "routes" in route
        ):
            return False
        nodes = route.get("assigned_compute_nodes")
        if device == "cuda" and (type(nodes) is not int or nodes <= 0):
            return False
    return True


def stabilize(result):
    return (
        result.decision,
        result.coverage,
        result.media,
        result.hazards,
        result.by_source,
        result.scores_worst,
        result.flagged,
        result.errors,
        result.settings.devices,
    )


async def probe(client, expected, messages, requests, concurrency, media=None):
    semaphore = asyncio.Semaphore(concurrency)

    async def scan(i):
        async with semaphore:
            start = time.perf_counter()
            row = messages[i % len(messages)]
            result = await client.scan(text=row.text, thresholds=row.thresholds)
            elapsed = 1000 * (time.perf_counter() - start)
            return (
                elapsed,
                result.timings.queue_ms,
                stabilize(result) == expected[i % len(messages)],
                media is not None and not media.done(),
                bool(result.errors),
            )

    start = time.perf_counter()
    rows = await asyncio.gather(*(scan(i) for i in range(requests)))
    seconds = time.perf_counter() - start
    return {
        "concurrency": concurrency,
        "requests": len(rows),
        "requests_per_second": round(requests / seconds, 2),
        "latency": summary([row[0] for row in rows]),
        "queue": summary([row[1] for row in rows]),
        "changed_results": sum(not row[2] for row in rows),
        "failures": sum(row[4] for row in rows),
        "finished_before_video": sum(row[3] for row in rows),
        "peak_rss_mib": high_water_mib(),
    }


def large_clip(seconds, alternate, narration):
    """A changing two-card movie with uncompressed stereo instead of filler bytes."""
    from PIL import Image, ImageDraw, ImageFont

    with TemporaryDirectory() as directory:
        root = Path(directory)
        sound = ["-f", "lavfi", "-i", f"sine=frequency={659 if alternate else 523}:sample_rate=48000"]
        if narration:
            sound = [
                "-f",
                "wav",
                "-protocol_whitelist",
                "file,pipe",
                "-stream_loop",
                "-1",
                "-i",
                str(narration),
                "-ar",
                "48000",
            ]
        cards = ("THEATER OPENS", "ON FRIDAY") if alternate else ("LIBRARY OPEN", "TODAY AT TEN")
        for i, caption in enumerate(cards * (4 if narration else 1)):
            image = Image.new("RGB", (320, 180), "white")
            draw = ImageDraw.Draw(image)
            draw.text((16, 68), caption, fill="black", font=ImageFont.load_default(size=32))
            if narration:
                draw.rectangle((0, 0, 320, 39), fill="#305850" if alternate else "#213760")
                draw.text((16, 10), "Community calendar", fill="white", font=ImageFont.load_default(size=18))
                draw.rectangle((16, 151, 304, 157), fill="#d9dfef")
                draw.rectangle((16, 151, 16 + 36 * (i + 1), 157), fill="#335cb3")
            image.save(root / f"{i}.png")
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-stream_loop",
                "-1",
                "-framerate",
                "1",
                "-i",
                str(root / "%d.png"),
                *sound,
                "-c:v",
                "mpeg4",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "pcm_s16le",
                "-ac",
                "2",
                "-t",
                str(seconds),
                str(root / "video.mov"),
            ],
            timeout=120,
            check=True,
        )
        return (root / "video.mov").read_bytes()


def rss_mib():
    if sys.platform == "win32":
        return None
    if sys.platform == "linux":
        # Minimal server images can lack ps. Linux reports VmRSS in KiB.
        try:
            for line in Path("/proc/self/status").read_bytes().splitlines():
                if line.startswith(b"VmRSS:"):
                    return round(int(line.split()[1]) / 1024, 1)
        except (OSError, IndexError, ValueError):
            pass
        return None
    return round(int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])) / 1024, 1)


def descriptors():
    for folder in ("/proc/self/fd", "/dev/fd"):
        if not os.path.isdir(folder):
            continue
        counts = {"sockets": 0, "files": 0, "other": 0}
        for name in os.listdir(folder):
            try:
                mode = os.fstat(int(name)).st_mode
            except (OSError, ValueError):
                # Directory listings may include unused slots or the descriptor
                # for listdir itself, already closed by the time we inspect it.
                continue
            key = "sockets" if stat.S_ISSOCK(mode) else "files" if stat.S_ISREG(mode) else "other"
            counts[key] += 1
        return counts
    return None


def sessions(scanner):
    """Weak references avoid keeping the sessions alive during the shutdown check."""
    refs = {name: weakref.ref(model.session.raw) for name, model in scanner.models._models.items()}
    ocr = scanner.media._engine._engine
    for name, stage in (
        ("detection", ocr.text_det),
        ("orientation", ocr.text_cls),
        ("recognition", ocr.text_rec),
    ):
        refs[f"ocr.{name}"] = weakref.ref(stage.session.session.raw)
    return refs


@asynccontextmanager
async def service(scanner, limit):
    import uvicorn

    from notsosafety.omni.server import create_app

    key = secrets.token_hex()
    app = create_app(scanner, api_key=key, max_pending=limit, allow_overrides=True)
    config = uvicorn.Config(app, log_level="error", access_log=False, ws="none", timeout_graceful_shutdown=10)
    server = uvicorn.Server(config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("Loopback startup failed")
                await asyncio.sleep(0.01)
            url = f"http://127.0.0.1:{sock.getsockname()[1]}"
            async with AsyncScanner.remote(
                base_url=url, api_key=key, max_connections=limit, timeout=120
            ) as remote:
                yield remote, server, sock.getsockname()[1], key
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, 30)


async def wait_for(condition):
    deadline = time.monotonic() + 30
    while not condition():
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for scanner state")
        await asyncio.sleep(0.005)


async def interrupt(scanner, client, remote, clip, options, scratch):
    collector = scanner._collector
    scanner.worker_cancelled.clear()
    # The local decoder writes the MOV under the isolated temp directory after
    # the HTTP multipart body has been fully parsed and admitted.
    task = asyncio.create_task(remote.scan(clip, **options))
    try:
        await wait_for(lambda: task.done() or any(scratch.glob("notsosafety-*/upload")))
        if task.done():
            await task
            raise RuntimeError("Decoder completed before interruption")
        start = time.monotonic()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        else:
            raise RuntimeError("Caller did not receive cancellation")
        notified = time.monotonic()
        await wait_for(lambda: scanner.worker_cancelled.is_set() and not collector.pending_items)
        drained = time.monotonic()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    # References share one immutable buffer. Reject before any decode or copy.
    rejected = False
    try:
        await client.scan_batch([clip] * (scanner.batching.max_pending_bytes // len(clip) + 1))
    except BatchFull:
        rejected = True
    return {
        "worker_cancelled": scanner.worker_cancelled.is_set(),
        "cancel_ms": round((notified - start) * 1000, 2),
        "drain_ms": round((drained - start) * 1000, 2),
        "over_budget_rejected": rejected,
        "pending_bytes": collector.pending_bytes,
        "pending_items": collector.pending_items,
        "decoder_files": len(list(scratch.glob("notsosafety-*"))),
    }


async def pressure(port, key, count, clip):
    """Hold every permit with a partial multipart body, then disconnect all uploaders."""
    import httpx

    prefix = b'--sample\r\nContent-Disposition: form-data; name="file"; filename="movie.mov"\r\n\r\n'
    body = prefix + clip[: 2 * 1024**2]
    auth = f"Bearer {key}"
    head = (
        f"POST /v1/scan HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: {auth}\r\n"
        f"Content-Type: multipart/form-data; boundary=sample\r\nContent-Length: {len(clip)}\r\n"
        "Expect: 100-continue\r\n\r\n"
    ).encode()
    writers = []
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{port}", headers={"Authorization": auth}, trust_env=False
    ) as client:
        try:
            for _ in range(count):
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                writers.append(writer)
                writer.write(head)
                await writer.drain()
                # Receipt of 100 Continue proves the ASGI handler requested the
                # body and acquired a permit before we test overload.
                response = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)
                if not response.startswith(b"HTTP/1.1 100 "):
                    raise RuntimeError("Upload could not acquire an HTTP permit")
                writer.write(body)
                await writer.drain()
            busy = await client.post("/v1/plan", json={})
            health = await client.get("/health")
        finally:
            for writer in writers:
                writer.close()
            await asyncio.gather(*(w.wait_closed() for w in writers), return_exceptions=True)
        start = time.monotonic()
        while True:
            recovered = await client.post("/v1/plan", json={})
            if recovered.status_code != 503 or time.monotonic() - start > 5:
                break
            await asyncio.sleep(0.01)
        latency = 1000 * (time.monotonic() - start)
        bad = await client.post("/v1/scan", json={"text": ""})
        too_big = await client.post(
            "/v1/scan", content=b" " * (1024**2 + 1), headers={"Content-Type": "application/json"}
        )
    statuses = [
        busy.status_code,
        health.status_code,
        recovered.status_code,
        bad.status_code,
        too_big.status_code,
    ]
    return {
        "dropped_bodies": count,
        "bytes_sent_per_body": len(body),
        "full": statuses[0],
        "health": statuses[1],
        "recovered": statuses[2],
        "invalid": statuses[3],
        "oversized": statuses[4],
        "recovery_ms": round(latency, 2),
        "passed": statuses == [503, 200, 200, 422, 413] and busy.headers.get("retry-after") == "1",
    }


_NODE = """
import {readFileSync} from 'node:fs';
import {isDeepStrictEqual} from 'node:util';
const {client, baseURL, apiKey, rows, seconds} = JSON.parse(readFileSync(0, 'utf8'));
const {Scanner} = await import(client);
const scanner = Scanner.remote({baseURL, apiKey, timeoutMs: 10000});
let completed = 0, changed = 0, errors = 0;
const stop = performance.now() + seconds * 1000;
try {
    do {
        const {text, thresholds, expected} = rows[completed % rows.length];
        const response = await scanner.scan(undefined, {text, thresholds});
        const r = response.toJSON();
        const observed = [r.decision, r.coverage, r.media, r.hazards, r.by_source, r.scores_worst,
                          r.flagged, r.errors, r.settings.devices];
        if (!isDeepStrictEqual(observed, expected)) ++changed;
        if (r.errors.length) ++errors;
        ++completed;
    } while (performance.now() < stop);
} finally {
    await scanner.close();
}
console.log(JSON.stringify({node: process.version, completed, changed, errors}));
"""


async def node_prompts(path, port, key, messages, expected, seconds):
    """Keep the ephemeral key off the command line. Return only aggregate counts."""
    payload = {
        "client": path.resolve().as_uri(),
        "baseURL": f"http://127.0.0.1:{port}",
        "apiKey": key,
        "seconds": seconds,
        "rows": [
            {"text": msg.text, "thresholds": msg.thresholds, "expected": baseline}
            for msg, baseline in zip(messages, expected, strict=True)
        ],
    }
    child = await asyncio.create_subprocess_exec(
        "node",
        "--input-type=module",
        "-e",
        _NODE,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        raw, _ = await asyncio.wait_for(child.communicate(json.dumps(payload).encode()), seconds + 15)
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()
    if child.returncode:
        raise RuntimeError("Node client replay failed")
    return json.loads(raw)


async def sustained(args, scanner, client, messages, expected, scratch):
    samples = []
    speech = []
    placements = []
    for i, text in enumerate(("Library schedule", "Movie showtimes")):
        clip = await asyncio.to_thread(
            large_clip, args.seconds, bool(i), args.narration[i] if args.narration else None
        )
        options = {
            "text": text,
            "min_frames": args.frames,
            "max_frames": args.frames,
            "scene_threshold": None,
        }
        reference = await client.scan(clip, **options)
        if (
            reference.errors
            or reference.coverage.vision.get("scored") != args.frames
            or reference.coverage.ocr.get("frames_checked") != args.frames
            or not {"video_frame", "audio", "video_ocr", "prompt"} <= reference.by_source.keys()
        ):
            raise ValueError("Expected complete isolated reference")
        speech.append(reference.scores_worst["audio/speech/present"])
        placements.append(reference.settings.devices)
        samples.append((clip, options, stabilize(reference)))
    sizes = [len(row[0]) for row in samples]
    # Bound byte differences and text overhead so integer division gives the
    # number of simultaneously admitted movies without counting short prompts.
    if args.upload_workers * (max(sizes) - min(sizes)) + 65536 >= min(sizes):
        raise ValueError("Movie sizes differ too much to measure concurrent admission")
    if samples[0][2] == samples[1][2]:
        raise ValueError("Expected distinguishable media references")
    initial = sessions(scanner)
    collector = scanner._collector
    uploads, prompts, delays = Traffic(), Traffic(), Timings()
    count = args.upload_workers + args.prompt_workers
    cold_fds = descriptors()
    # Native libraries can initialize persistent platform caches asynchronously.
    # Measure these separately from files opened by the HTTP workload.
    await asyncio.sleep(args.settle_seconds)
    initial_fds = descriptors()
    checkpoints = []
    waves = []
    elapsed = 0.0
    peak_bytes = peak_items = overlapping = 0
    duration = args.soak_seconds / args.waves
    async with service(scanner, count + 1) as (remote, server, port, key):
        before = rss_mib()
        full_start = time.monotonic()

        async def sample():
            nonlocal peak_bytes, peak_items, overlapping
            checkpoint = start + 10
            while True:
                tick = time.monotonic()
                await asyncio.sleep(0.01)
                delays.add(1000 * max(0, time.monotonic() - tick - 0.01))
                with collector.condition:
                    peak_bytes = max(peak_bytes, collector.pending_bytes)
                    peak_items = max(peak_items, collector.pending_items)
                    overlapping = max(overlapping, collector.pending_bytes // min(sizes))

                if time.monotonic() >= checkpoint:
                    checkpoints.append(
                        {
                            "wave": wave,
                            "time_s": round(time.monotonic() - full_start, 2),
                            "uploads": len(uploads),
                            "prompts": len(prompts),
                            "rss_mib": await asyncio.to_thread(rss_mib),
                            "descriptors": descriptors(),
                        }
                    )
                    if args.progress:
                        print(json.dumps({
                            **checkpoints[-1],
                            "errors": uploads.errors + prompts.errors,
                            "changed": uploads.changed + prompts.changed,
                        }), flush=True)
                    checkpoint += 10

        async def worker(index):
            is_media = index < args.upload_workers
            rows = uploads if is_media else prompts
            while time.monotonic() < deadline:
                k = index % len(messages)
                began = time.monotonic()
                if is_media:
                    movie, parameters, baseline = samples[index % len(samples)]
                    result = await remote.scan(movie, **parameters)
                else:
                    msg = messages[k]
                    result = await remote.scan(text=msg.text, thresholds=msg.thresholds)
                    baseline = expected[k]
                rows.record(
                    (time.monotonic() - began) * 1000,
                    result.timings.queue_ms,
                    stabilize(result) != baseline,
                    bool(result.errors),
                    collector.pending_bytes >= min(sizes),
                    len(movie) if is_media else 0,
                )
                index += 1

        for wave in range(1, args.waves + 1):
            overload = await pressure(port, key, count + 1, clip)
            recovery = await interrupt(scanner, client, remote, clip, options, scratch)
            previous = len(uploads), len(prompts)
            start = time.monotonic()
            deadline = start + duration
            observer = asyncio.create_task(sample())
            tasks = [asyncio.create_task(worker(i)) for i in range(count)]
            if args.node_client:
                tasks.append(
                    asyncio.create_task(
                        node_prompts(args.node_client, port, key, messages, expected, duration)
                    )
                )
            try:
                await asyncio.gather(*tasks)
            finally:
                for task in [observer, *tasks]:
                    task.cancel()
                await asyncio.gather(observer, *tasks, return_exceptions=True)
            if not observer.cancelled():
                observer.result()
            wave_duration = time.monotonic() - start
            elapsed += wave_duration
            node = tasks[-1].result() if args.node_client else None
            waves.append(
                {
                    "wave": wave,
                    "elapsed_s": round(wave_duration, 3),
                    "uploads": len(uploads) - previous[0],
                    "prompts": len(prompts) - previous[1],
                    "node": node,
                    "overload": overload,
                    "interruption": recovery,
                    "pending_bytes": collector.pending_bytes,
                    "pending_items": collector.pending_items,
                    "decoder_files": len(list(scratch.glob("notsosafety-*"))),
                    "rss_mib": rss_mib(),
                    "descriptors": descriptors(),
                }
            )
            if args.progress:
                print(json.dumps({"completed_wave": waves[-1]}), flush=True)
        after = rss_mib()
        current = sessions(scanner)
        unchanged = initial.keys() == current.keys() and all(
            ref() is not None and ref() is current[name]() for name, ref in initial.items()
        )
        # The last admitted video must finish on a graceful server shutdown.
        replay = asyncio.create_task(remote.scan(clip, **options))
        try:
            await wait_for(lambda: replay.done() or any(scratch.glob("notsosafety-*/upload")))
            if replay.done():
                await replay
                raise RuntimeError("Expected active work during shutdown")
            server.should_exit = True
            final = await replay
        finally:
            replay.cancel()
            await asyncio.gather(replay, return_exceptions=True)
    gc.collect()
    final_fds = descriptors()

    gates = {
        "admission_recovered": all(
            event["worker_cancelled"]
            and event["over_budget_rejected"]
            and not any(event[key] for key in ("pending_bytes", "pending_items", "decoder_files"))
            for event in (wave["interruption"] for wave in waves)
        ),
        "waves_drained": all(
            wave["uploads"]
            and wave["prompts"]
            and not any(wave[key] for key in ("pending_bytes", "pending_items", "decoder_files"))
            for wave in waves
        ),
        "http_recovery": all(wave["overload"]["passed"] for wave in waves),
        "concurrent_media": overlapping >= 2,
        "prompts_during_media": prompts.overlap > 0,
        "placement": all(placed(routes, args.device) for routes in placements),
        "parity": not (uploads.changed or uploads.errors or prompts.changed or prompts.errors),
        "final_replay": stabilize(final) == stabilize(reference),
        "sessions_reused": unchanged and len(initial) == 6,
        "transport_released": remote._client.is_closed and not remote._pending,
        "session_objects_released": all(ref() is None for ref in initial.values()),
        "sessions_released": not scanner.models._models and scanner.media._engine is None,
        "drained": collector.pending_bytes == collector.pending_items == 0 and not collector.pending,
        "decoder_cleanup": not any(scratch.glob("notsosafety-*")),
    }
    if args.node_client:
        gates["node_parity"] = all(
            row["completed"] and not row["errors"] and not row["changed"]
            for row in (wave["node"] for wave in waves)
        )
    if initial_fds is not None and final_fds is not None:
        gates["sockets_released"] = final_fds["sockets"] <= initial_fds["sockets"]
        gates["files_released"] = final_fds["files"] <= initial_fds["files"]
    return {
        "duration_s": args.soak_seconds,
        "including_drain_s": round(elapsed, 3),
        "upload_workers": args.upload_workers,
        "prompt_workers": args.prompt_workers,
        "upload_bytes": sizes,
        "upload_sha256": [hashlib.sha256(row[0]).hexdigest() for row in samples],
        "placement": placements,
        "total_media_bytes": uploads.media_bytes,
        "uploads": uploads.stats(elapsed),
        "prompts": prompts.stats(elapsed),
        "prompts_while_media_admitted": prompts.overlap,
        "sampled_peak_pending_bytes": peak_bytes,
        "sampled_peak_pending_items": peak_items,
        "sampled_peak_active_uploads": overlapping,
        "event_loop_delay": delays.summary(),
        "sessions": sorted(initial),
        "rss_mib": {"before": before, "after": after, "closed": rss_mib(), "peak": high_water_mib()},
        "waves": waves,
        "speech_scores": speech,
        "audio_source": "narration" if args.narration else "tone",
        "settle_seconds": args.settle_seconds,
        "descriptors": {
            "before_settle": cold_fds,
            "before_service": initial_fds,
            "after_shutdown": final_fds,
        },
        "checkpoints": checkpoints,
        "checks": gates,
        "passed": all(gates.values()),
    }


def measurements(report):
    """Metrics for comparing two identical traffic patterns, including drain time."""
    load = report["sustained_http"]
    values = {"warmup_ms": report["warmup_ms"], "video_ms": report["video"]["latency_ms"]}
    for kind in ("uploads", "prompts"):
        row = load[kind]
        values[f"{kind}_per_second"] = row["per_second_including_drain"]
        values[f"{kind}_p95_ms"] = row["latency"]["p95_ms"]
    if load["rss_mib"]["peak"] is not None:
        values["peak_rss_mib"] = load["rss_mib"]["peak"]
    if any(type(n) not in (int, float) or not math.isfinite(n) or n < 0 for n in values.values()):
        raise ValueError("Invalid load measurement")
    return values


def cpu_baseline(data, args, report):
    """Reject an incompatible or failed baseline before starting a timed replay."""
    baseline = json.loads(data)
    load = baseline["sustained_http"]
    if (
        baseline["device"] != "cpu"
        or baseline["passed"] is not True
        or baseline["placement_verified"] is not True
        or not placed(baseline["placement"], "cpu")
        or load["passed"] is not True
        or load["checks"]["placement"] is not True
        or not all(value is True for value in load["checks"].values())
        or len(load["placement"]) != 2
        or not all(placed(routes, "cpu") for routes in load["placement"])
    ):
        raise ValueError("Expected a passing CPU baseline with six-stage placement")
    if (
        any(baseline[key] != value for key, value in report.items() if key not in {"device", "host"})
        or [row["concurrency"] for row in baseline["prompts"]] != args.concurrency
        or any(row["requests"] != args.requests for row in baseline["prompts"])
        or load["duration_s"] != args.soak_seconds
        or load["upload_workers"] != args.upload_workers
        or load["prompt_workers"] != args.prompt_workers
        or load["settle_seconds"] != args.settle_seconds
        or len(load["waves"]) != args.waves
        or len(load["upload_sha256"]) != 2
    ):
        raise ValueError("CPU baseline environment or workload differs")
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "measurements": measurements(baseline),
        "upload_sha256": load["upload_sha256"],
    }


def configuration(args):
    import platform

    import onnxruntime as ort

    ort.disable_telemetry_events()
    report = {
        "sdk": version("notsosafety"),
        "runtime": ort.__version__,
        "python": platform.python_version(),
        "platform": platform.system(),
        "machine": platform.machine(),
        "device": args.device,
        "bundle": args.bundle,
        "threads": args.threads,
        "wait_ms": args.wait_ms,
        "video_seconds": args.seconds,
        "video_frames": args.frames,
    }
    if args.device == "cuda":
        report["host"] = profile_host()
    if args.soak_seconds:
        from notsosafety.omni import batching, client, devices, server

        files = [Path(__file__), *(Path(m.__file__) for m in (batching, client, devices, server))]
        if args.node_client:
            files.extend((args.node_client, args.node_client.with_name("protocol.js")))
        report["source_sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    return report


async def benchmark(args, report):
    checks = Checks.only("vision", "ocr", "text", "audio_events", "flashing_epilepsy")
    config = Batching(max_wait_ms=args.wait_ms, max_items=8)
    scanner = ObservedScanner.from_pretrained(
        args.bundle,
        checks=checks,
        device=args.device,
        local_files_only=True,
        cache_dir=args.cache_dir,
        threads=args.threads,
        batching=config,
    )
    async with AsyncScanner(scanner) as client:
        clip = video(args.seconds)
        start = time.perf_counter()
        await client.warmup()
        report["warmup_ms"] = round(1000 * (time.perf_counter() - start), 2)
        messages = []
        expected = []
        text_placed = True
        # Put each pair exactly at and one representable float above its score.
        for index in range(4):
            message = f"Please check message {index}."
            isolated = await client.scan(text=message)
            text_placed &= placed(isolated.settings.devices, args.device, {"text"})
            score = isolated.scores_worst[LABEL]
            if not 0 < score < 1:
                raise ValueError("Cannot generate a cutoff probe from this output")
            for threshold in (score, math.nextafter(score, 1)):
                row = ScanInput(text=message, thresholds={LABEL: threshold})
                result = await client.scan(text=message, thresholds=row.thresholds)
                text_placed &= placed(result.settings.devices, args.device, {"text"})
                if any(hit.label == LABEL for hit in result.flagged) != (score >= threshold):
                    raise ValueError("Cutoff probe did not exercise both sides")
                messages.append(row)
                expected.append(stabilize(result))
        report["prompts"] = [
            await probe(client, expected, messages, args.requests, n) for n in args.concurrency
        ]
        # Verify that a malformed attachment cannot poison adjacent inputs.
        batch = await client.scan_batch([messages[0], b"\x89PNG\r\n\x1a\ntruncated", messages[-1]])
        report["partial_batch"] = {
            "first_matches": stabilize(batch[0]) == expected[0],
            "last_matches": stabilize(batch[-1]) == expected[-1],
            "middle_incomplete": batch[1].decision == "incomplete" and bool(batch[1].errors),
        }

        start = time.perf_counter()
        task = asyncio.create_task(
            client.scan(
                clip,
                text="Library hours",
                min_frames=args.frames,
                max_frames=args.frames,
                scene_threshold=None,
            )
        )
        # Let the bounded collection window expire before issuing short work.
        await asyncio.sleep(0.05 + args.wait_ms / 1000)
        report["during_video"] = await probe(
            client, expected, messages, args.requests, max(args.concurrency), task
        )
        result = await task
        report["placement"] = result.settings.devices
        report["placement_verified"] = text_placed and placed(report["placement"], args.device)
        report["artifacts"] = result.settings.artifacts
        report["video"] = {
            "latency_ms": round(result.timings.total_ms, 2),
            "wall_with_prompts_ms": round(1000 * (time.perf_counter() - start), 2),
            "timings": {k: round(v, 2) for k, v in result.timings.items()},
            "coverage": {name: result.coverage[name] for name in sorted(checks.enabled)},
            "decision": result.decision,
            "sources": sorted(result.by_source),
            "errors": result.errors,
            "peak_rss_mib": high_water_mib(),
        }
        expected_errors = {"flashing_duration_limit"} if args.seconds > 120 else set()
        report["passed"] = (
            report["placement_verified"]
            and all(
                not r["failures"] and not r["changed_results"]
                for r in [*report["prompts"], report["during_video"]]
            )
            and all(report["partial_batch"].values())
            and report["during_video"]["finished_before_video"] > 0
            and result.coverage.vision.get("scored") == args.frames
            and result.coverage.ocr.get("frames_checked") == args.frames
            and {"video_frame", "audio", "video_ocr", "prompt"} <= result.by_source.keys()
            and {e.get("reason") for e in result.errors} == expected_errors
        )
        if args.soak_seconds:
            # Give the decoder and multipart spool an isolated temporary root.
            with TemporaryDirectory() as scratch:
                old = tempfile.tempdir
                try:
                    tempfile.tempdir = scratch
                    report["sustained_http"] = await sustained(
                        args, scanner, client, messages, expected, Path(scratch)
                    )
                finally:
                    tempfile.tempdir = old
            report["passed"] &= report["sustained_http"]["passed"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--baseline", type=Path, help="Compare sustained traffic with a CPU load report")
    parser.add_argument("--bundle", choices=("nano", "small", "large"), default="small")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 16, 64])
    parser.add_argument("--wait-ms", type=float, default=2)
    parser.add_argument("--seconds", type=int, default=125)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument(
        "--soak-seconds", type=int, default=0, help="Also run concurrent loopback HTTP uploads"
    )
    parser.add_argument("--upload-workers", type=int, default=3)
    parser.add_argument("--prompt-workers", type=int, default=4)
    parser.add_argument("--waves", type=int, default=1, help="Split the HTTP duration into repeated waves")
    parser.add_argument(
        "--narration", type=Path, nargs=2, help="Optional local WAV recordings for the two movies"
    )
    parser.add_argument(
        "--node-client", type=Path, help="Also run the installed Node client (path to dist/index.js)"
    )
    parser.add_argument(
        "--settle-seconds",
        type=int,
        default=0,
        help="Allow lazy platform caches to initialize before measuring open files",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--progress", action="store_true", help="Print aggregate HTTP checkpoints to stdout as JSON lines"
    )
    args = parser.parse_args()
    if not 1 <= args.requests <= 10000 or any(not 1 <= c <= 127 for c in args.concurrency):
        parser.error("Use 1 to 10,000 requests and concurrency from 1 to 127")
    if not 1 <= args.seconds <= 600 or not 1 <= args.frames <= min(2 * args.seconds, 1200):
        parser.error("Choose a duration up to 600 seconds and at most two frames per second")
    if not 0 <= args.settle_seconds <= 60:
        parser.error("Use 0 to 60 settling seconds")
    if args.progress and (not args.soak_seconds or not args.output):
        parser.error("Use --progress with --soak-seconds and --output")
    if args.soak_seconds and (
        not 1 <= args.soak_seconds <= 86400
        or not 24 <= args.seconds <= 120
        or args.frames > args.seconds
        or not 2 <= args.upload_workers <= 4
        or not 1 <= args.prompt_workers <= 16
    ):
        parser.error(
            "Use 1 to 86400 soak seconds, 24 to 120 seconds per clip, up to one frame per second, "
            "2 to 4 upload workers and 1 to 16 prompt workers"
        )
    if not 1 <= args.waves <= max(1, min(60, args.soak_seconds)):
        parser.error("Use between 1 and 60 waves with at least one second per wave")
    if (args.node_client or args.narration) and not args.soak_seconds:
        parser.error("Provide --soak-seconds for narration or Node traffic")
    if args.narration and any(not x.is_file() or x.suffix.lower() != ".wav" for x in args.narration):
        parser.error("Provide two local WAVs")
    if args.node_client and not args.node_client.is_file():
        parser.error("Provide the installed Node entry point")
    if args.baseline and not args.soak_seconds:
        parser.error("Provide --soak-seconds to compare with a CPU baseline")
    result = configuration(args)
    if args.baseline:
        try:
            if args.output and args.output.exists() and args.output.samefile(args.baseline):
                parser.error("Choose a different output file to preserve the CPU baseline")
            baseline = cpu_baseline(args.baseline.read_bytes(), args, result)
        except (OSError, KeyError, TypeError, AttributeError, ValueError, OverflowError) as exc:
            parser.error(f"Invalid CPU baseline: {exc}")
    try:
        asyncio.run(benchmark(args, result))
    except DeviceError as exc:
        result.update(passed=False, placement_verified=False, device_error=str(exc))
    if "sustained_http" in result:
        load = result["sustained_http"]
        load["descriptors"]["after_executor_shutdown"] = descriptors()
        if args.baseline:
            result["cpu_baseline"] = baseline
            baseline["same_uploads"] = baseline["upload_sha256"] == load["upload_sha256"]
            result["passed"] &= baseline["same_uploads"]
            if result["passed"]:
                baseline["delta_from_cpu"] = {
                    key: round(value - baseline["measurements"][key], 2)
                    for key, value in measurements(result).items()
                    if key in baseline["measurements"]
                }
    data = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(data, encoding="utf-8")
    else:
        print(data)
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
