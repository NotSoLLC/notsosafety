"""Offline Text benchmark with single-message replay and mixed-policy checks."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import platform
import statistics
from importlib.metadata import version
from time import perf_counter

from notsosafety import AsyncScanner, Batching, Checks, ScanInput, Scanner


def percentile(values, quantile):
    return round(sorted(values)[math.ceil(len(values) * quantile) - 1], 2)


def compare(outputs, baseline, elapsed, latencies):
    if len(outputs) != len(baseline):
        raise ValueError("Missing results")
    gap = 0
    for actual, expected in zip(outputs, baseline, strict=True):
        if (
            actual.errors
            or actual.decision != expected.decision
            or actual.coverage != expected.coverage
            or actual.settings.policy_revision != expected.settings.policy_revision
            or [hit.label for hit in actual.flagged] != [hit.label for hit in expected.flagged]
        ):
            raise ValueError("Unexpected change in coverage, policy or finding")
        gap = max(
            gap, max(abs(expected.scores_worst[k] - actual.scores_worst[k]) for k in expected.scores_worst)
        )
    return {
        "messages_per_s": round(len(baseline) / elapsed, 1),
        "samples": len(latencies),
        "median_ms": round(statistics.median(latencies), 2),
        "p95_ms": percentile(latencies, 0.95),
        "p99_ms": percentile(latencies, 0.99),
        "max_score_delta": gap,
    }


def measure_batches(scanner, items, baseline, size):
    elapsed, rows = [], []
    started = perf_counter()
    for offset in range(0, len(items), size):
        t = perf_counter()
        rows.extend(scanner.scan_batch(items[offset : offset + size]))
        elapsed.append((perf_counter() - t) * 1000)
    return compare(rows, baseline, perf_counter() - started, elapsed)


async def measure_concurrent(scanner, items, baseline, concurrency):
    slots = asyncio.Semaphore(concurrency)
    elapsed = []

    async def send(item):
        async with slots:
            t = perf_counter()
            answer = await scanner.scan(text=item.text, policy=item.policy)
            elapsed.append((perf_counter() - t) * 1000)
            return answer

    started = perf_counter()
    results = await asyncio.gather(*(send(item) for item in items))
    return compare(results, baseline, perf_counter() - started, elapsed)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--text", choices=["small", "base"], default="small")
    args = parser.parse_args()
    if args.count < 32:
        parser.error("Provide at least 32 messages")
    items = [
        ScanInput(
            text=f"Day {i % 9 + 1}. The library is open today" + " after lunch" * (i % 4) + ".",
            policy=("relaxed", "standard", "strict")[i % 3],
        )
        for i in range(args.count)
    ]
    options = {
        "checks": Checks.only("text"),
        "text": args.text,
        "device": "cpu",
        "local_files_only": True,
        "threads": 2,
    }
    with Scanner(**options, batching=Batching(max_items=32)) as scanner:
        start = perf_counter()
        scanner.scan(text=items[0].text)
        cold = (perf_counter() - start) * 1000
        baseline = [scanner.scan(text=i.text, policy=i.policy) for i in items]
        results = {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "runtime": version("onnxruntime"),
            "sdk": version("notsosafety"),
            "model": scanner.plan()["artifacts"]["text"],
            "messages_per_case": len(items),
            "first_scan_ms": round(cold, 2),
            "explicit": [],
            "concurrent": [],
        }
        for size in (1, 4, 8, 16, 32):
            results["explicit"].append({"size": size, **measure_batches(scanner, items, baseline, size)})
    for delay in (0, 1, 2):
        async with AsyncScanner(Scanner(**options, batching=Batching(max_wait_ms=delay))) as scanner:
            await scanner.scan(text=items[0].text)
            for concurrency in (1, 4, 16, 64):
                result = await measure_concurrent(scanner, items, baseline, concurrency)
                results["concurrent"].append({"max_wait_ms": delay, "concurrency": concurrency, **result})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
