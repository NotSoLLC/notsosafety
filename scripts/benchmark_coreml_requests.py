"""Replay a measured Core ML partition through local SDK calls, including preprocessing.

Use a single-model profile from benchmark_coreml_partitions.py. Only rows which
passed inference checks are tested. No measurements activate a route.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from contextlib import ExitStack
from itertools import islice, zip_longest
from pathlib import Path

from notsosafety import Checks, Scanner
from notsosafety.omni.artifacts import Artifacts, resolve_sizes
from notsosafety.omni.devices import (
    _calibration_digest,
    _profiles,
    _request_passed,
    profile_host,
)
from notsosafety.omni.rules import PRESETS

if __package__:
    from .qualify_devices import latency, mixed_difference, peak_rss_mib
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from qualify_devices import latency, mixed_difference, peak_rss_mib


def candidate(report, shape):
    if report.get("version") != 2 or report["host"] != profile_host():
        raise ValueError("The measurements must be from this host and runtime")
    matches = [r for r in report["routes"] if r["shape"] == shape]
    if len(matches) != 1:
        raise ValueError("Expected a single matching measurement")
    row = matches[0]
    checks = row.get("checks", report.get("checks"))
    if not checks or not all(value is True for value in checks.values()):
        raise ValueError("The inference checks must pass before replay")
    stage = row["stage"]
    if "coreml_partition" not in row or stage not in ("text", "vision"):
        raise ValueError("Expected a measured Vision or Text partition")
    size = row["file"].split(".")[0].rsplit("-", 1)[-1]
    sizes = resolve_sizes(**{stage: size})
    limit = min(0.01, report["max_score_drift"])
    profile = {
        "version": 2,
        "max_score_drift": limit,
        "host": report["host"],
        "routes": [{**row, "qualified": True}],
    }
    # Check graph pins, supported dimensions, timing and placement before loading models.
    valid, _ = _profiles(profile, {stage}, row["threads"], sizes)
    if len(valid) != 1:
        raise ValueError("Profile conflicts with the installed SDK or has an unqualified route")
    return profile, sizes


def images(folders, skip):
    from PIL import Image

    groups = [
        sorted(
            (p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}),
            key=lambda p: hashlib.sha256(p.name.encode()).digest(),
        )
        for folder in folders
    ]
    for group in zip_longest(*groups):
        for path in filter(None, group):
            with Image.open(path) as image:
                if max(image.size) > 2.5 * min(image.size):
                    continue
            if skip:
                skip -= 1
                continue
            yield path.read_bytes()


def messages(files, args, sizes, width):
    from tokenizers import Tokenizer

    path = Artifacts(args.cache_dir, True, sizes=sizes).resolve("text") / "onnx/tokenizer.json"
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    seen = set()
    for file in files:
        with file.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("input_source", "prompt") not in (
                    "prompt",
                    "text",
                    "search",
                ):
                    continue
                ids = tuple(tokenizer.encode(row["text"]).ids)
                if len(ids) == width and ids not in seen:
                    seen.add(ids)
                    if len(seen) > args.skip:
                        yield row["text"]


def scan(scanner, group, policy, stage):
    if stage == "text":
        return [scanner.scan(text=group[0], policy=policy)]
    if len(group) == 1:
        return [scanner.scan(group[0], policy=policy)]
    return scanner.scan_batch(group, policy=policy)


def measure(args):
    if args.images:
        shape = [args.count, 3, args.side, args.side]
    else:
        shape = [1, args.count]
    profile, sizes = candidate(json.loads(args.profile.read_text()), shape)
    row = profile["routes"][0]
    stage = row["stage"]
    inputs = (
        images(args.images, args.skip)
        if stage == "vision"
        else messages(args.messages, args, sizes, shape[1])
    )
    options = {
        "checks": Checks.only(stage),
        "cache_dir": args.cache_dir,
        "threads": row["threads"],
        "local_files_only": True,
        stage: sizes[stage],
    }
    warmup = {}
    times = {"cpu": [], "gpu": []}
    counts = Counter()
    peak = 0.0
    with ExitStack() as stack:
        scanners = {}
        for key, config in (
            ("cpu", {"device": "cpu"}),
            (
                "gpu",
                {
                    "device": "auto",
                    "device_profile": profile,
                    "coreml_cache_dir": args.coreml_cache_dir,
                },
            ),
        ):
            start = time.perf_counter()
            scanner = stack.enter_context(Scanner.from_pretrained("small", **options, **config))
            scanner.warmup()
            warmup[key] = round(1000 * (time.perf_counter() - start), 3)
            scanners[key] = scanner
        first = None
        for i in range(-args.warmups, args.pairs):
            if first is None or i > 0:
                group = list(islice(inputs, shape[0]))
                if len(group) != shape[0]:
                    break
                if first is None:
                    first = group
            else:
                group = first
            policy = tuple(PRESETS)[i % len(PRESETS)]
            runs = {}
            for key in ("cpu", "gpu") if i % 2 == 0 else ("gpu", "cpu"):
                start = time.perf_counter()
                results = scan(scanners[key], group, policy, stage)
                elapsed = 1000 * (time.perf_counter() - start)
                if len(results) != len(group):
                    raise RuntimeError("Incomplete batch")
                if i >= 0:
                    times[key].append(elapsed)
                runs[key] = [(j, {policy: r}, elapsed) for j, r in enumerate(results)]
                for result in results:
                    actual = result.settings.devices.get(stage, {})
                    if key == "cpu":
                        counts["reference_flagged"] += int(bool(result.flagged))
                        mismatch = actual.get("device") != "cpu"
                    else:
                        mismatch = (
                            actual.get("device") != "coreml"
                            or actual.get("coreml_partition") != row["coreml_partition"]
                            or actual.get("assigned_compute_nodes") != row["assigned_compute_nodes"]
                        )
                    counts["placement_changes"] += int(mismatch)
            stats, error = mixed_difference(runs["cpu"], runs["gpu"])
            counts.update(stats)
            peak = max(peak, error)
    if not times["cpu"]:
        raise ValueError("No complete request for the selected shape")
    result = {
        **counts,
        "pairs": len(times["cpu"]),
        "max_abs_diff": peak,
        "calibration_sha256": _calibration_digest(row),
        "warmup_ms": warmup,
        "process_peak_mib": peak_rss_mib(),
        "untimed_pairs": args.warmups,
        "scope": "One local stage per request, alternating order, presets rotated, no disk reads in timing",
    }
    for key, values in times.items():
        stats = latency(values)
        result[key + "_ms"] = stats["median_ms"]
        result[key + "_p95_ms"] = stats["p95_ms"]
    passed = _request_passed({**row, "request_measurement": result}, profile["max_score_drift"])
    return {
        **profile,
        "checks": {"full_request": passed},
        "routes": [{**row, "request_measurement": result, "qualified": False}],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True, help="Tile count or unpadded token count")
    parser.add_argument(
        "--side",
        type=int,
        default=256,
        choices=(256, 384),
        help="Vision tile side length",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", nargs="+", type=Path)
    source.add_argument("--messages", nargs="+", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--coreml-cache-dir", type=Path)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--pairs", type=int, default=64)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.pairs < 1 or args.warmups < 1 or args.skip < 0 or args.count < 1:
        parser.error("Require positive pairs, count and warmups and nonnegative skip")
    if args.output.exists():
        parser.error("Choose a new report file")
    report = measure(args)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return int(not report["checks"]["full_request"])


if __name__ == "__main__":
    raise SystemExit(main())
