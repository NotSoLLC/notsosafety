"""Exercise an installed Linux server image offline without opening a network port.

Compare unprofiled automatic selection with explicit CPU. Optionally require
forced CUDA to fail without a GPU, or verify actual CUDA inference with a GPU.
This smoke test does not qualify automatic routing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import runpy
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

from notsosafety import Checks, Scanner
from notsosafety.omni.devices import DeviceError


def validate(stats, maximum, expected, *, tolerance=0):
    required = {
        "decision_changes",
        "coverage_changes",
        "source_changes",
        "label_changes",
        "frame_changes",
        "frame_pixel_changes",
        "finding_changes",
        "incomplete",
    }
    if (
        stats.get("comparisons") != expected
        or expected < 1
        or not 0 <= maximum <= tolerance
        or not required.issubset(stats)
        or any(n != 0 for key, n in stats.items() if key != "comparisons")
    ):
        raise ValueError(
            f"Comparison with CPU failed: expected={expected} comparisons={dict(stats)} "
            f"max_score_difference={maximum} tolerance={tolerance}"
        )


def check_complete(scan, bundle, selection, case, policy):
    if not scan.errors and scan.decision != "incomplete":
        return
    # Report only SDK error codes and numeric frame indices, never raw errors,
    # OCR text, media, exception messages or paths.
    errors = []
    for error in scan.errors:
        entry = {}
        for key in ("stage", "reason"):
            value = error.get(key)
            if isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_.]{0,63}", value):
                entry[key] = value
            else:
                entry[key] = "unknown"
        if type(error.get("frame")) is int:
            entry["frame"] = error["frame"]
        errors.append(entry)
    raise RuntimeError(
        f"Incomplete scan: bundle={bundle} device={selection} case={case} policy={policy} "
        f"errors={json.dumps(errors or [{'stage': 'scan', 'reason': 'unknown'}])}"
    )


def no_gpu(cache):
    try:
        with Scanner.from_pretrained(
            "small",
            device="cuda",
            cache_dir=cache,
            local_files_only=True,
            checks=Checks.only("text"),
        ) as scanner:
            scan = scanner.scan(text="A walk in the park.")
    except DeviceError:
        return True
    # A missing accelerator export can prevent a session from opening at all.
    # Distinguish that failure from a successful scan on an unexpected device.
    check_complete(scan, "small", "cuda", "prompt", "standard")
    raise RuntimeError("Expected a device error with forced CUDA and no GPU attached")


def profile(args, helpers, bundle, cases, cards, selection):
    policies = helpers["mixed_policies"]()
    expected = dict.fromkeys(helpers["_STAGES"], "cuda" if selection == "cuda" else "cpu")
    placement = {}
    with Scanner.from_pretrained(
        bundle,
        device=selection,
        cache_dir=args.cache_dir,
        checks=Checks.only("vision", "text", "audio_events", "ocr"),
        local_files_only=True,
        threads=args.threads,
    ) as scanner:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results, _ = helpers["mixed_batch"](scanner, pool, cases, policies)
        if [key for key, _, _ in results] != list(cases):
            raise RuntimeError(f"Missing scan: bundle={bundle} device={selection}")
        for case, outcomes, _ in results:
            if set(outcomes) != {"relaxed", "standard", "strict", "frame-check"}:
                raise RuntimeError("Missing policy")
            for policy, scan in outcomes.items():
                check_complete(scan, bundle, selection, case, policy)
                for stage, route in scan.settings.devices.items():
                    helpers["check_placement"](stage, route, expected)
                    placement[stage] = route
        if set(placement) != set(expected):
            missing = sorted(expected.keys() - placement.keys())
            raise RuntimeError(f"Missing placement: bundle={bundle} device={selection} stages={missing}")
        video = {key: outcomes for key, outcomes, _ in results}["video"]
        if len(video["frame-check"].flagged_frames) != 2:
            raise RuntimeError("Expected two frame previews")
        ocr = [scanner.media._engine.extract(card, decode_qr=False) for card in cards]
        if any(not item.ocr_text or not item.ocr_boxes for item in ocr):
            raise RuntimeError("Missing OCR text or boxes")
        return results, placement, [
            (item.ocr_text, [(box.text, box.bbox) for box in item.ocr_boxes]) for item in ocr
        ]


def check_runtime():
    """Exercise subprocess file checks and native imports without model files."""
    import io
    import shutil
    import zipfile

    for binary in ("ffmpeg", "ffprobe"):
        if not shutil.which(binary):
            raise RuntimeError(f"Missing {binary}")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("note.txt", "Sunny weather")
    with Scanner.from_pretrained(
        "small", device="cpu", local_files_only=True, checks=Checks.only("file_safety")
    ) as scanner:
        clean = scanner.scan(archive.getvalue())
        if clean.errors or clean.coverage.file_safety.verdict != "clean":
            raise RuntimeError("Archive check did not complete")
        invalid = scanner.scan(b"MZ", filename="photo.png")
        if (
            invalid.errors
            or invalid.decision != "block"
            or invalid.coverage.file_safety.verdict != "suspicious"
        ):
            raise RuntimeError("File type mismatch was missed")
    return {"clean_archive": True, "blocked_mismatch": True}


def run(args):
    import onnxruntime as ort

    if platform.system() != "Linux" or os.geteuid() == 0:
        raise RuntimeError("Run in Linux as a non-root user")
    tools = runpy.run_path(str(Path(__file__).with_name("qualify_devices.py")))
    out = {
        "sdk": version("notsosafety"),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "onnxruntime": ort.__version__,
        "available_providers": ort.get_available_providers(),
        "uid": os.geteuid(),
        "threads": args.threads,
        "cuda_inference": False,
        "bundles": {},
    }
    if args.runtime_only:
        out["runtime_checks"] = check_runtime()
        return out
    if args.expect_no_gpu:
        out["forced_cuda_rejected"] = no_gpu(args.cache_dir)
    if args.expect_cuda:
        out["adapter"] = tools["profile_host"]()["adapter"]
    cards, cases = tools["mixed_inputs"]()
    expected = len(cases) * len(tools["mixed_policies"]())
    for bundle in args.bundles:
        a, cpu, text = profile(args, tools, bundle, cases, cards, "cpu")
        b, auto, other = profile(args, tools, bundle, cases, cards, "auto")
        stats, delta = tools["mixed_difference"](a, b)
        validate(stats, delta, expected)
        if cpu.keys() != auto.keys() or text != other:
            raise ValueError("Unexpected placement or OCR changes")
        boxes = [page for _, page in text]
        out["bundles"][bundle] = {
            "comparisons": dict(stats),
            "max_score_difference": delta,
            "cpu_and_auto": {stage: route["provider"] for stage, route in auto.items()},
            "ocr_cards": len(text),
            "ocr_boxes": sum(len(page) for page in boxes),
            "ocr_sha256": hashlib.sha256(json.dumps(boxes).encode()).hexdigest(),
        }
        if args.expect_cuda:
            c, placement, recognized = profile(args, tools, bundle, cases, cards, "cuda")
            stats, delta = tools["mixed_difference"](a, c)
            stats["ocr_changes"] = int(text != recognized)
            validate(stats, delta, expected, tolerance=args.max_score_drift)
            out["bundles"][bundle]["cuda"] = {
                "placement": placement,
                "comparisons": dict(stats),
                "max_score_difference": delta,
                "max_score_drift": args.max_score_drift,
            }
    out["cuda_inference"] = args.expect_cuda
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cache-dir", type=Path)
    mode.add_argument(
        "--runtime-only",
        action="store_true",
        help="Check the installed image without model downloads",
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--bundles", nargs="+", choices=("small", "nano", "large"), default=["small"]
    )
    gpu = parser.add_mutually_exclusive_group()
    gpu.add_argument(
        "--expect-no-gpu",
        action="store_true",
        help="Also require explicit CUDA to fail on a worker without a GPU",
    )
    gpu.add_argument(
        "--expect-cuda",
        action="store_true",
        help="Also require verified CUDA compute on all six stages and parity with CPU",
    )
    parser.add_argument(
        "--max-score-drift", type=float, default=0.01,
        help="Maximum CUDA score difference from CPU (default 0.01). CPU vs auto must be exact.",
    )
    args = parser.parse_args()
    if args.runtime_only and (args.expect_no_gpu or args.expect_cuda):
        parser.error("Testing forced CUDA requires a model cache")
    if not 0 <= args.max_score_drift <= 1:
        parser.error("--max-score-drift must be between 0 and 1")
    print(json.dumps(run(args), indent=2, allow_nan=False))
