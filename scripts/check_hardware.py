"""Verify a local installed accelerator, then run the offline hardware checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import runpy
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from notsosafety import Scanner

HERE = Path(__file__).resolve().parent


def strict_failures(suite, row, gates):
    """Recompute the required checks even if the report claims a clean run."""
    from notsosafety.omni.rules import PRESETS

    def positive(n):
        return type(n) is int and n > 0

    try:
        if suite == "text":
            counts = row["expected_counts"]
            measurements = row["latency"]
            calls = row["rows"]
            if (
                set(row["policies"]) != set(PRESETS)
                or set(counts) != {"allow", "block"}
                or not all(positive(n) for n in counts.values())
                or sum(counts.values()) != calls
            ):
                return ["text coverage"]
            for preset in row["policies"].values():
                if not 0 < preset["near_cutoff"] <= calls or any(
                    preset[f"{ref}_{metric}"] != 0
                    for ref in ("cpu", "matched_cpu")
                    for metric in (
                        "decision_changes",
                        "finding_changes",
                        "near_changes",
                        "lost_blocks",
                        "hold_changes",
                    )
                ):
                    return ["text parity"]
        else:
            measurements = {k: row[k]["warm_batches"] for k in ("cpu", "gpu")}
            calls = measurements["cpu"]["calls"]
            changes = row["differences"]
            if (
                not positive(changes["comparisons"])
                or not {
                    "decision_changes",
                    "incomplete",
                    "coverage_changes",
                    "source_changes",
                    "label_changes",
                    "frame_changes",
                    "finding_changes",
                    "frame_pixel_changes",
                    "ocr_text_changes",
                    "ocr_box_changes",
                    "ocr_empty",
                }
                <= changes.keys()
            ):
                return ["mixed coverage"]
        for device in ("cpu", "gpu"):
            times = measurements[device]
            median, p95 = times["median_ms"], times["p95_ms"]
            if (
                not positive(calls)
                or times["calls"] != calls
                or not all(
                    type(v) in (float, int) and math.isfinite(v) for v in (median, p95)
                )
                or not 0 < median <= p95
            ):
                return [f"{suite} performance"]
        required = gates(row)
        if suite == "text":
            required["parity"]["both_classes_exercised"] = True
        return [
            f"{suite} {gate}"
            for gate, values in required.items()
            if not all(values.values())
            or not values.keys() <= row["gates"][gate].keys()
            or any(value is not True for value in row["gates"][gate].values())
        ]
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return [f"{suite} incomplete evidence"]


def commands(args):
    shared = [
        "--device",
        args.device,
        "--threads",
        str(args.threads),
        "--cache-dir",
        str(args.cache_dir),
        "--bundles",
        *args.bundles,
    ]
    profile = [*shared, "--runs", str(args.profile_runs)]
    if args.max_score_drift is not None:
        profile.extend(["--max-score-drift", str(args.max_score_drift)])
    yield "profile", "benchmark_devices.py", profile
    for suite in ("text", "mixed"):
        params = [*shared, "--suite", suite, "--runs", str(args.runs)]
        if args.strict:
            params.extend(["--require-parity", "--require-faster"])
        if args.max_score_drift is not None:
            params.extend(["--max-score-drift", str(args.max_score_drift)])
        if suite == "text" and args.text_eval:
            params.extend(["--text-eval", *map(str, args.text_eval)])
        yield suite, "qualify_devices.py", params


def matching_host(host, device):
    """Use the same platform constraints as the scanner when reviewing copied evidence."""
    os_name, machines = {
        "cuda": ("Linux", ("x86_64", "amd64")),
        "directml": ("Windows", ("x86_64", "amd64")),
        "coreml": ("Darwin", ("arm64",)),
    }[device]
    return (
        host.get("system") == os_name and str(host.get("machine")).lower() in machines
    )


def verify_reports(directory, device, bundles, *, strict=False, max_score_drift=None):
    """Check saved evidence from another host without loading models or enabling any routes."""
    from notsosafety.omni.artifacts import resolve_sizes
    from notsosafety.omni.devices import PROVIDERS, _valid_export

    def read(name):
        return (directory / (name + ".json")).read_bytes()

    def assigned(placement):
        return (
            placement.get("provider") == PROVIDERS[device]
            and placement.get("device") == device
            and type(placement.get("assigned_compute_nodes")) is int
            and placement["assigned_compute_nodes"] > 0
        )

    summary = json.loads(read("summary"))
    if summary.get("device") != device or set(summary["bundles"]) != set(bundles):
        raise ValueError("Device or bundle list differs from the requested run")
    if summary.get("sdk") != version("notsosafety"):
        raise ValueError("Install the SDK version used for the run")
    reports = {}
    failed = []
    if strict:
        gates = runpy.run_path(str(HERE / "qualify_devices.py"))["gates"]
        if max_score_drift is None:
            max_score_drift = 0.01
    for key in ("profile", "text", "mixed"):
        data = read(key)
        check = summary["checks"][key]
        if hashlib.sha256(data).hexdigest() != check.get("sha256"):
            raise ValueError(f"Report digest mismatch for {key}")
        if check["exit_code"] != 0:
            failed.append(f"{key} command")
        reports[key] = json.loads(data)
    profile = reports["profile"]
    host = profile["host"]
    if not matching_host(host, device) or not all(
        isinstance(host.get(key), str) and host[key].strip()
        for key in ("release", "adapter", "runtime")
    ):
        failed.append("host identification")
    sizes = [resolve_sizes(bundle) for bundle in bundles]
    text_sizes = {s["text"] for s in sizes}
    stages = {
        "ocr.detection",
        "ocr.orientation",
        "ocr.recognition",
        "vision",
        "text",
        "audio_events",
    }
    routes = profile["routes"]
    if {row["stage"] for row in routes} != stages:
        failed.append("profile stages")
    for row in routes:
        if (
            row.get("error")
            or row.get("qualified") is not False
            or row["device"] != device
            or not assigned(row["placement"])
            or not any(_valid_export(row, size) for size in sizes)
        ):
            failed.append(f"{row['stage']} placement or export")
        if (
            max_score_drift is not None
            and not 0 <= row.get("default_cpu_max_abs_diff", -1) <= max_score_drift
        ):
            failed.append(f"{row['stage']} score drift")
    for size in sizes:
        for stage in ("vision", "text", "audio_events"):
            shapes = {
                tuple(row["shape"])
                for row in routes
                if row["stage"] == stage and _valid_export(row, size)
            }
            if not shapes or (stage == "text" and not {(1, 11), (1, 256)} <= shapes):
                failed.append(f"{stage} model or input shapes")
    for key, field, expected in (
        ("text", "text_size", text_sizes),
        ("mixed", "bundle", set(bundles)),
    ):
        report = reports[key]
        if (
            report["host"] != host
            or report["device"] != device
            or report["suite"] != key
        ):
            raise ValueError(f"Mixed hardware or wrong suite in {key}")
        if (
            len(report["results"]) != len(expected)
            or {row[field] for row in report["results"]} != expected
        ):
            failed.append(f"{key} coverage")
        if (
            strict
            and key == "text"
            and (report.get("input_kind") != "labelled" or not report.get("inputs"))
        ):
            failed.append("labelled text replay")
        for row in report["results"]:
            if key == "text":
                placed = assigned(row["placement"]["gpu"])
                drift = row["cpu_max_abs_diff"]
            else:
                placements = row["gpu"]["placement"]
                placed = set(placements) == stages and all(
                    assigned(p) for p in placements.values()
                )
                drift = row["max_abs_diff"]
            if not placed:
                failed.append(f"{key} replay placement")
            if max_score_drift is not None and not 0 <= drift <= max_score_drift:
                failed.append(f"{key} score drift")
            if strict:
                failed.extend(strict_failures(key, row, gates))
    return sorted(set(failed))


def run(args):
    if not all(shutil.which(binary) for binary in ("ffmpeg", "ffprobe")):
        raise RuntimeError("Install ffmpeg and ffprobe on PATH for the mixed replay")
    # Reject an unsupported host before accessing the cache or fetching files.
    for bundle in args.bundles:
        for device in (args.device, "cpu"):
            with Scanner.from_pretrained(
                bundle,
                cache_dir=args.cache_dir,
                local_files_only=not args.prefetch,
                threads=args.threads,
                device=device,
            ) as scanner:
                scanner.prefetch()
    args.output.mkdir(parents=True, exist_ok=True)
    paths = [
        args.output / (name + ".json")
        for name in ("summary", "profile", "text", "mixed")
    ]
    if any(path.exists() for path in paths):
        raise FileExistsError("Use a fresh output directory for each hardware run")
    results = {}
    report = {
        "sdk": version("notsosafety"),
        "device": args.device,
        "bundles": args.bundles,
        "strict": args.strict,
        "qualified": False,
        "checks": results,
    }
    for name, script, params in commands(args):
        path = args.output / f"{name}.json"
        print(f"Running {name} on {args.device}", flush=True)
        command = [
            sys.executable,
            "-I",
            "-B",
            str(HERE / script),
            *params,
            "--output",
            str(path),
        ]
        status = subprocess.run(
            command,
            check=False,
            env={
                **os.environ,
                "PYTHONDONTWRITEBYTECODE": "1",
                "TOKENIZERS_PARALLELISM": "false",
            },
        ).returncode
        results[name] = {"exit_code": status}
        if path.is_file():
            results[name]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        paths[0].write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if any(row["exit_code"] or "sha256" not in row for row in results.values()):
        return 1
    failures = verify_reports(
        args.output,
        args.device,
        args.bundles,
        strict=args.strict,
        max_score_drift=args.max_score_drift,
    )
    if failures:
        print(json.dumps({"failed": failures, "qualified": False}))
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", required=True, choices=("cuda", "directml", "coreml")
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Audit saved reports in the output directory without opening a device, cache or network",
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path.home() / ".cache" / "notsosafety"
    )
    parser.add_argument(
        "--bundles",
        choices=("nano", "small", "large"),
        nargs="+",
        default=["nano", "small", "large"],
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--profile-runs", type=int, default=21)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--text-eval", type=Path, nargs="+")
    parser.add_argument(
        "--prefetch",
        action="store_true",
        help="Download missing pinned models before testing",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require replay parity and faster median and p95",
    )
    parser.add_argument("--max-score-drift", type=float)
    args = parser.parse_args()
    if args.strict and not args.verify_only:
        if not args.text_eval:
            parser.error(
                "Strict checks need labelled --text-eval inputs with both allow and block examples"
            )
        try:
            reader = runpy.run_path(str(HERE / "qualify_devices.py"))["read_text"]
            classes = {
                expected for file in args.text_eval for _, _, expected in reader(file)
            }
        except (ValueError, OSError, AttributeError, TypeError):
            parser.error("Cannot read the labelled --text-eval inputs")
        if classes != {"allow", "block"}:
            parser.error(
                "Supply both allow and block examples before running strict checks"
            )
    if args.strict and args.max_score_drift is None:
        args.max_score_drift = 0.01
    if min(args.threads, args.profile_runs, args.runs) < 1:
        parser.error("Use positive thread and run counts")
    if args.max_score_drift is not None and not 0 <= args.max_score_drift <= 1:
        parser.error("Use a score limit between 0 and 1")
    try:
        if args.verify_only:
            failures = verify_reports(
                args.output,
                args.device,
                args.bundles,
                strict=args.strict,
                max_score_drift=args.max_score_drift,
            )
            print(json.dumps({"failed": failures, "qualified": False}))
            return int(bool(failures))
        return run(args)
    except (
        OSError,
        RuntimeError,
        ValueError,
        ImportError,
        AttributeError,
        TypeError,
        KeyError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
