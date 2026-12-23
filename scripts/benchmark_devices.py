"""Profile local CPU and accelerator inference against the same pinned exports.

All weights must already be cached. No external services or user media are used.
Output is a candidate device profile. A timing run alone cannot qualify a route.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import runpy
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from notsosafety.omni.artifacts import Artifacts, resolve_sizes
from notsosafety.omni.devices import OCR_STAGES, DeviceError, Devices, profile_host
from notsosafety.omni.media import _OCR_MODELS, Media
from notsosafety.omni.model_audio import AudioFrontend
from notsosafety.omni.models import _vision_tiles


def card():
    image = Image.new("RGB", (640, 200), "white")
    ImageDraw.Draw(image).text(
        (32, 30),
        "HELLO WORLD\nSAFETY CHECK",
        fill="black",
        font=ImageFont.load_default(size=42),
    )
    return image


def ocr_inputs(threads, *, mixed_shapes=False):
    # Capture inputs after RapidOCR preprocessing. Untimed, generated data only.
    captured = {}

    class Capture(Devices):
        def session(self, family, path, threads, *, precision):
            session = super().session(family, path, threads, precision=precision)
            run = session.run

            def record(outputs, feed):
                captured[family, tuple(next(iter(feed.values())).shape)] = (
                    path,
                    {key: value.copy() for key, value in feed.items()},
                )
                return run(outputs, feed)

            session.run = record
            return session

    media = Media(threads=threads, devices=Capture("cpu"))
    png = io.BytesIO()
    card().save(png, "PNG")
    try:
        samples = [(png.getvalue(), "image", {})]
        if mixed_shapes:
            # Also capture the actual recognition widths of decoded video frames.
            mixed = runpy.run_path(str(Path(__file__).with_name("qualify_devices.py")))["mixed_inputs"]
            _, cases = mixed()
            samples.extend(
                [
                    (cases["image"][0], "image", {}),
                    (cases["video"][0], "video", {"min_frames": 2, "max_frames": 2}),
                ]
            )
        for payload, kind, options in samples:
            result = media.read(payload, kind, {"ocr"}, **options)
            if result.errors or not result.frames or any(not frame.ocr_text for frame in result.frames):
                raise RuntimeError("The OCR fixture did not produce text")
    finally:
        media.close()
    for name, stage in OCR_STAGES.items():
        for (family, _), (path, feed) in captured.items():
            if family == stage:
                yield stage, path, path, _OCR_MODELS[name][1], feed


def inputs(family, directory, metadata, *, mixed_shapes=False):
    if family == "text":
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        words = tokenizer.encode("Hello there! Buen día. Como vai? " * 40).ids
        for n in (11, 256):
            ids = np.array([words[: n - 1] + [words[-1]]], dtype=np.int64)
            yield {"input_ids": ids, "attention_mask": np.ones_like(ids)}
    elif family == "vision":
        tile = next(_vision_tiles(card().crop((0, 0, 400, 200)), metadata["image_size"]))
        yield {"pixels": tile[None]}
    else:
        seconds = np.arange(16000, dtype=np.float32) / 16000
        pcm = 0.2 * np.sin(2 * np.pi * 440 * seconds)
        frontend = AudioFrontend(metadata)
        yield {"mel": next(frontend.batches(pcm, 1))[0]}
        if mixed_shapes:
            yield {"mel": next(frontend.batches(np.tile(pcm, 13), 2))[0]}


def cases(args):
    if "ocr" in args.families:
        yield from ocr_inputs(args.threads, mixed_shapes=args.mixed_shapes)
    for family in args.families:
        if family == "ocr":
            continue
        seen = set()
        for bundle in args.bundles:
            sizes = resolve_sizes(bundle)
            if sizes[family] in seen:
                continue
            seen.add(sizes[family])
            devices = Devices(args.device, [family])
            gpu = Artifacts(args.cache_dir, True, sizes=sizes, devices=devices)
            cpu = Artifacts(args.cache_dir, True, sizes=sizes)
            directory = gpu.resolve(family) / "onnx"
            cpu.resolve(family)
            model = gpu.models[family]
            stem = model["repo"].split("/")[-1]
            metadata = json.loads((directory / f"{stem}.json").read_text())
            path = directory / metadata["files"][model["precision"]]
            default = directory / metadata["files"][cpu.models[family]["precision"]]
            stage = "audio_events" if family == "audio" else family
            for feed in inputs(family, directory, metadata, mixed_shapes=args.mixed_shapes):
                yield (
                    stage,
                    path,
                    default,
                    model["files"][f"onnx/{path.name}"]["sha256"],
                    feed,
                )


def measure(args, stage, path, device, feed, *, references=()):
    specialized = device == "coreml" and getattr(args, "coreml_specialize", False)
    devices = Devices(device, [stage], **({"coreml_specialize": True} if specialized else {}))
    precision = "fp32" if stage.startswith("ocr.") else path.stem.split(".")[-1]
    start = time.perf_counter()
    session = devices.session(stage, path, args.threads, precision=precision)
    first = session.run(None, feed)[0]
    cold = (time.perf_counter() - start) * 1000
    elapsed = []
    if not np.isfinite(first).all():
        raise RuntimeError(f"{stage} returned non-finite scores")
    if any(value.shape != first.shape for value in references):
        raise RuntimeError(f"{stage} returned a different output shape")
    deviations = [float(np.max(np.abs(first - value))) for value in references]
    for i in range(args.warmups + args.runs):
        start = time.perf_counter()
        outputs = session.run(None, feed)
        ms = (time.perf_counter() - start) * 1000
        if i >= args.warmups:
            elapsed.append(ms)
        # Compare each timed call and warmup without charging this check to the inference time.
        actual = outputs[0]
        if actual.shape != first.shape or not np.isfinite(actual).all():
            raise RuntimeError(f"{stage} returned an invalid output")
        for index, value in enumerate(references):
            deviations[index] = max(deviations[index], float(np.max(np.abs(actual - value))))
    return (
        first,
        round(statistics.median(elapsed), 3),
        round(sorted(elapsed)[math.ceil(0.95 * len(elapsed)) - 1], 3),
        round(cold, 3),
        devices.report()[stage],
        deviations,
    )


def benchmark(args):
    profile = {
        "version": 1,
        "host": profile_host(),
        "runs": args.runs,
        "warmups": args.warmups,
        "max_score_drift": args.max_score_drift,
        "routes": [],
    }
    for stage, path, default, digest, feed in cases(args):
        row = {
            "stage": stage,
            "file": path.name,
            "sha256": digest,
            "device": args.device,
            "shape": list(next(iter(feed.values())).shape),
            "threads": args.threads,
            "qualified": False,
        }
        print(f"Testing {stage} {path.name} {row['shape']}", file=sys.stderr, flush=True)
        try:
            baseline = measure(args, stage, default, "cpu", feed)
            reference = baseline if default == path else measure(args, stage, path, "cpu", feed)
            actual = measure(args, stage, path, args.device, feed, references=(reference[0], baseline[0]))
            row.update(
                cpu_file=default.name,
                cpu_ms=baseline[1],
                cpu_p95_ms=baseline[2],
                cpu_first_ms=baseline[3],
                matched_cpu_ms=reference[1],
                matched_cpu_p95_ms=reference[2],
                gpu_ms=actual[1],
                gpu_p95_ms=actual[2],
                gpu_first_ms=actual[3],
                placement=actual[4],
                coreml_specialized=actual[4].get("coreml_specialized", False),
                max_abs_diff=actual[5][0],
                default_cpu_max_abs_diff=actual[5][1],
                graph_max_abs_diff=float(np.max(np.abs(reference[0] - baseline[0]))),
            )
        except DeviceError as exc:
            row["error"] = str(exc)
        profile["routes"].append(row)
        if args.output:
            args.output.write_text(json.dumps(profile, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        gc.collect()
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "directml", "coreml"), required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--max-score-drift",
        type=float,
        default=0.01,
        help="Record the automatic placement tolerance against the default CPU export",
    )
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--runs", type=int, default=21)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--coreml-specialize",
        action="store_true",
        help="Profile bounded fixed-shape Core ML Audio and OCR sessions",
    )
    parser.add_argument(
        "--mixed-shapes",
        action="store_true",
        help="Include recognition and Audio batch shapes from the mixed workload",
    )
    bundles = ("nano", "small", "large")
    families = ("ocr", "vision", "audio", "text")
    parser.add_argument("--bundles", choices=bundles, nargs="+", default=bundles)
    parser.add_argument("--families", choices=families, nargs="+", default=families)
    args = parser.parse_args()
    if args.coreml_specialize and args.device != "coreml":
        parser.error("--coreml-specialize requires --device coreml")
    if args.runs < 1 or args.warmups < 0 or args.threads < 1:
        parser.error("Expected positive runs and threads and non-negative warmups")
    if not 0 <= args.max_score_drift <= 1:
        parser.error("Use a score limit between 0 and 1")
    profile = benchmark(args)
    if not args.output:
        print(json.dumps(profile, indent=2))
    return int(any("error" in row for row in profile["routes"]))


if __name__ == "__main__":
    raise SystemExit(main())
