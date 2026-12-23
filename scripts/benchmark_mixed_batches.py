"""Compare serial, explicit batch and concurrent CPU scans on generated offline media."""

from __future__ import annotations

import argparse
import json
import platform
import runpy
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

from notsosafety import Batching, ScanInput, Scanner

helpers = runpy.run_path(str(Path(__file__).with_name("qualify_devices.py")))


def run(args):
    _, inputs = helpers["mixed_inputs"]()
    # Different policies in a single group must keep their own thresholds and positions.
    preset = ("strict", "standard", "relaxed", "standard")
    items = [ScanInput(data, text=text, policy=preset[i]) for i, (data, text) in enumerate(inputs.values())]

    def submit(item):
        return scanner.scan(item.value, text=item.text, policy=item.policy)

    def observations(rows):
        return [
            (name, {r.settings.policy: r}, r.timings.total_ms) for name, r in zip(inputs, rows, strict=True)
        ]

    groups = {name: [] for name in ("serial", "explicit", "concurrent")}
    report = {
        "version": version("notsosafety"),
        "os": platform.system(),
        "arch": platform.machine(),
        "bundle": args.bundle,
        "threads": args.threads,
        "runs": args.runs,
        "max_wait_ms": args.wait_ms,
        "inputs": list(inputs),
        "modes": {},
    }
    for mode, samples in groups.items():
        config = Batching(max_items=len(items), max_wait_ms=args.wait_ms) if mode == "concurrent" else None
        with (
            Scanner.from_pretrained(
                args.bundle,
                batching=config,
                device="cpu",
                threads=args.threads,
                local_files_only=True,
                cache_dir=args.cache_dir,
            ) as scanner,
            ThreadPoolExecutor(max_workers=len(items)) as pool,
        ):
            for i in range(args.runs + 1):
                start = time.perf_counter()
                if mode == "serial":
                    rows = [submit(item) for item in items]
                elif mode == "explicit":
                    rows = scanner.scan_batch(items)
                else:
                    rows = list(pool.map(submit, items))
                wall = (time.perf_counter() - start) * 1000
                if i == 0 and mode == "serial":
                    expected = observations(rows)
                    required = [
                        {"video_frame", "audio", "prompt", "video_ocr"},
                        {"prompt"},
                        {"image", "image_ocr"},
                        {"audio"},
                    ]
                    for row, sources in zip(rows, required, strict=True):
                        if row.errors or not sources.issubset(row.by_source):
                            raise RuntimeError(f"Missing reference coverage for {sources}: {row.errors}")
                stats, drift = helpers["mixed_difference"](expected, observations(rows))
                if any(count for field, count in stats.items() if field != "comparisons"):
                    raise RuntimeError(f"{mode} changed a decision, source or finding: {stats}")
                if i:
                    samples.append((wall, rows, drift))
                else:
                    report["modes"][mode] = {"cold_ms": round(wall, 2)}
        latency = helpers["latency"]
        totals = [wall for wall, _, _ in samples]
        timings = [r.timings for _, rows, _ in samples for r in rows]
        report["modes"][mode].update(
            wall=latency(totals),
            inputs_per_s=round(len(timings) * 1000 / sum(totals), 3),
            max_abs_score_difference=max(error for _, _, error in samples),
            validated_rows=len(timings),
            timings={key: latency([t[key] for t in timings]) for key in timings[0]},
        )
    report["process_peak_rss_mib"] = helpers["peak_rss_mib"]()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", choices=("nano", "small", "large"), default="small")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--wait-ms", type=float, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("Provide at least one warm run")
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
