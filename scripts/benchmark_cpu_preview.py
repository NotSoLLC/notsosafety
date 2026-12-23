"""Replay a generated captioned card and a 1s MP4 using an installed offline wheel."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def fixtures(folder):
    from PIL import Image, ImageDraw, ImageFont

    card, clip = folder / "card.png", folder / "clip.mp4"
    image = Image.new("RGB", (448, 180), "white")
    ImageDraw.Draw(image).text((24, 50), "HELLO WORLD", font=ImageFont.load_default(size=46), fill="black")
    image.save(card)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-loop",
            "1",
            "-i",
            str(card),
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=1",
            "-pix_fmt",
            "yuv420p",
            "-r",
            "4",
            "-t",
            "1",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(clip),
        ],
        check=True,
        timeout=30,
    )
    return card, clip


def run(args):
    def deny(*a, **kw):
        raise AssertionError("Unexpected network connection in offline replay")

    socket.socket.connect = socket.create_connection = socket.getaddrinfo = deny
    from notsosafety import AsyncScanner, Scanner

    config = {"device": "cpu", "local_files_only": True, "cache_dir": args.cache_dir}
    path = {"text": None, "image": args.image, "video": args.video}[args.kind]
    expected = {
        "text": {"prompt"},
        "image": {"prompt", "image", "image_ocr"},
        "video": {"prompt", "video_frame", "video_ocr", "audio"},
    }[args.kind]
    elapsed = []
    answers = []

    def record(start, result):
        elapsed.append((time.perf_counter() - start) * 1000)
        data = result.to_dict()
        if result.errors or not expected.issubset(result.by_source):
            raise RuntimeError(f"Missing coverage for {args.kind}: {result.errors}")
        data.pop("timings")
        answers.append(hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest())

    async def asynchronous():
        scanner = await AsyncScanner.from_pretrained("small", **config)
        async with scanner:
            for _ in range(args.runs + 1):
                start = time.perf_counter()
                record(start, await scanner.scan(path, text="Hello world!"))

    if args.mode == "async":
        asyncio.run(asynchronous())
    else:
        with Scanner.from_pretrained("small", **config) as scanner:
            for _ in range(args.runs + 1):
                start = time.perf_counter()
                record(start, scanner.scan(path, text="Hello world!"))
    if len(set(answers)) != 1:
        raise RuntimeError("Cold and warm results differ")
    try:
        import resource

        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mb = round(raw / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)
    except ImportError:
        peak_mb = None
    return {
        "first_ms": round(elapsed[0], 1),
        "warm_median_ms": round(statistics.median(elapsed[1:]), 1),
        "peak_rss_mib": peak_mb,
        "fingerprint": answers[0],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "notsosafety")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--kind", choices=["text", "image", "video"])
    parser.add_argument("--mode", choices=["sync", "async"])
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("Provide at least one warm run")
    if args.mode:
        print(json.dumps(run(args)))
        return
    from notsosafety import Scanner

    with Scanner.from_pretrained(
        "small", device="cpu", local_files_only=True, cache_dir=args.cache_dir
    ) as client:
        report = {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "revisions": client.prefetch(),
            "warm_runs": args.runs,
            "scans": {},
        }
    with tempfile.TemporaryDirectory() as tmp:
        image, video = fixtures(Path(tmp))
        for kind in ("text", "image", "video"):
            rows = {}
            for mode in ("sync", "async"):
                argv = [
                    sys.executable,
                    "-I",
                    "-B",
                    str(Path(__file__).resolve()),
                    "--mode",
                    mode,
                    "--cache-dir",
                    str(args.cache_dir.resolve()),
                    "--kind",
                    kind,
                    "--runs",
                    str(args.runs),
                    "--image",
                    str(image),
                    "--video",
                    str(video),
                ]
                rows[mode] = json.loads(
                    subprocess.check_output(
                        argv, cwd=tmp, timeout=600, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
                    )
                )
            if rows["sync"]["fingerprint"] != rows["async"]["fingerprint"]:
                raise RuntimeError(f"Sync and async {kind} results differ")
            report["scans"][kind] = rows
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
