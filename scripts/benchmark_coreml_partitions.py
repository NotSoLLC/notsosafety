"""Evaluate one Core ML partition on cached models and a local sample.

Each trial runs the original CPU export and the full CPU + Core ML computation
on identical unpadded inputs. Outputs contain aggregate measurements only.
A passing run does not enable a route.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from contextlib import closing
from copy import copy, deepcopy
from itertools import chain, islice, permutations, zip_longest
from pathlib import Path

import numpy as np

from notsosafety.omni.artifacts import Artifacts, resolve_sizes
from notsosafety.omni.coreml_partitions import FIXED_CPU_REQUIRED, PARTITIONS, Partition
from notsosafety.omni.devices import _open, profile_host
from notsosafety.omni.models import _vision_tiles
from notsosafety.omni.rules import PRESETS, Observation, Rules


def images(folders, size):
    """Interleave the supplied collections. Use one tile per image."""
    from PIL import Image

    groups = [
        sorted(
            (p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")),
            key=lambda p: hashlib.sha256(p.name.encode()).digest(),
        )
        for folder in folders
    ]
    for group in zip_longest(*groups):
        for path in filter(None, group):
            with Image.open(path) as image:
                if max(image.size) > 2.5 * min(image.size):
                    continue
                for tile in _vision_tiles(image, size):
                    yield tile, ("image", None)


def messages(files, directory, width):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                source = row.get("input_source", "prompt")
                if source in ("text", "search"):
                    source = "prompt"
                if source not in ("prompt", "image_ocr", "image_qr", "video_ocr", "audio_asr"):
                    raise ValueError("Invalid Text input source")
                text = row["text"]
                ids = tokenizer.encode(text).ids
                if len(ids) == width:
                    yield np.asarray(ids, dtype=np.int64), (source, text)


def batches(rows, shape):
    items = iter(rows)
    while True:
        group = list(islice(items, shape[0]))
        if len(group) != shape[0]:
            break
        inputs, context = zip(*group, strict=True)
        values = np.stack(inputs)
        if values.shape != shape:
            raise ValueError("Unexpected input shape")
        if values.ndim == 4:
            yield {"pixels": values}, context
        else:
            yield {"input_ids": values, "attention_mask": np.ones_like(values)}, context


def outcome(rule, labels, scores, source, text):
    mapping = dict(zip(labels, scores.tolist(), strict=True))
    point = Observation(source, mapping) if text is None else Observation.message(source, text, mapping, {})
    hits = {(h["label"], h["action"]) for h in rule.evaluate([point], mapping)}
    actions = {a for _, a in hits}
    decision = "block" if "block" in actions else "review" if "review" in actions else "clear"
    return decision, hits


def compare(reference, observed, labels, samples, policies, rows):
    for values in (reference, observed):
        if values.shape != (len(samples), len(labels)) or not np.all((values >= 0) & (values <= 1)):
            raise ValueError("Invalid model output")
    for index, (source, text) in enumerate(samples):
        for policy, counts in zip(policies, rows.values(), strict=True):
            a, before = outcome(policy, labels, reference[index], source, text)
            b, after = outcome(policy, labels, observed[index], source, text)
            counts["decision_changes"] += int(a != b)
            counts["finding_changes"] += int(before != after)
            counts["reference_flagged"] += int(bool(before))
    return float(np.max(np.abs(reference - observed)))


def timing(values):
    return {
        "median": round(statistics.median(values), 4),
        "p95": round(sorted(values)[math.ceil(len(values) * 0.95) - 1], 4),
    }


def fixed_cpu(path, threads, shape):
    """Apply only exact input dimensions to the unmodified CPU graph."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    axes = ("batch", "seq") if len(shape) == 2 else ("batch",)
    for axis, value in zip(axes, shape[: len(axes)], strict=True):
        options.add_free_dimension_override_by_name(axis, value)
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    if any(tuple(p.shape) != shape for p in session.get_inputs()):
        raise ValueError("CPU control did not use the exact input dimensions")
    return session


def _shape(partition, batch=None, tokens=None):
    stage, _, shapes = PARTITIONS[partition]
    if stage == "vision":
        if tokens is not None:
            raise ValueError("Only Text accepts --tokens")
        count = (8 if "nano" in partition else 1) if batch is None else batch
        shape = next((s for s in shapes if s[0] == count), None)
    else:
        default = 64 if partition.startswith("text-base-") else 32
        shape = (1 if batch is None else batch, default if tokens is None else tokens)
    if shape not in shapes:
        raise ValueError(f"Choose one of the available shapes: {sorted(shapes)}")
    return shape


def measure(args, *, inputs=None):
    stage, filename, _ = PARTITIONS[args.partition]
    shape = _shape(args.partition, getattr(args, "batch_size", None), getattr(args, "tokens", None))
    bundle = filename.split(".")[0].rsplit("-", 1)[-1]
    sizes = resolve_sizes(**{stage: bundle})
    assets = Artifacts(args.cache_dir, True, sizes=sizes)
    directory = assets.resolve(stage) / "onnx"
    path = directory / filename
    metadata = json.loads((directory / (filename.split(".")[0] + ".json")).read_text())
    labels = metadata["labels"]
    if inputs is None:
        inputs = (
            images(args.images, shape[-1])
            if stage == "vision"
            else messages(args.text_eval, directory, shape[1])
        )
    groups = iter(islice(batches(islice(inputs, args.skip, None), shape), args.max_batches))
    first = next(groups, None)
    if first is None:
        raise ValueError(f"No complete batch for {shape}")
    rules = [Rules(key, sizes=sizes) for key in PRESETS]
    rows = {key: {"decision_changes": 0, "finding_changes": 0, "reference_flagged": 0} for key in PRESETS}
    fixed_rows = deepcopy(rows)
    cold = {}
    times = {"cpu": [], "gpu": []}
    start = time.perf_counter()
    cpu, _ = _open(stage, path, args.threads, "cpu")
    reference = cpu.run(["probs"], first[0])[0]
    cold["cpu"] = round((time.perf_counter() - start) * 1000, 3)
    control = None
    if getattr(args, "fixed_cpu", False) or args.partition in FIXED_CPU_REQUIRED:
        start = time.perf_counter()
        control = fixed_cpu(path, args.threads, shape)
        scores = control.run(["probs"], first[0])[0]
        cold["fixed_cpu"] = round((time.perf_counter() - start) * 1000, 3)
        control_error = compare(reference, scores, labels, first[1], rules, fixed_rows)
        times["fixed_cpu"] = []
    orders = tuple(permutations(times))
    start = time.perf_counter()
    options = {}
    if cache_dir := getattr(args, "coreml_cache_dir", None):
        options["cache_dir"] = cache_dir
    with closing(Partition(args.partition, path, shape, args.threads, **options)) as candidate:
        observed = candidate.run(["probs"], first[0])[0][0]
        cold["gpu"] = round((time.perf_counter() - start) * 1000, 3)
        error = compare(reference, observed, labels, first[1], rules, rows)
        for _ in range(args.warmups):
            reference = cpu.run(["probs"], first[0])[0]
            if control is not None:
                scores = control.run(["probs"], first[0])[0]
                delta = compare(reference, scores, labels, first[1], rules, fixed_rows)
                control_error = max(control_error, delta)
            measured = candidate.run(["probs"], first[0])[0][0]
            error = max(error, compare(reference, measured, labels, first[1], rules, rows))

        for index, (feed, group) in enumerate(chain((first,), groups)):
            results = {}
            for device in orders[index % len(orders)]:
                start = time.perf_counter()
                if device == "cpu":
                    scores = cpu.run(["probs"], feed)[0]
                elif device == "fixed_cpu":
                    scores = control.run(["probs"], feed)[0]
                else:
                    scores = candidate.run(["probs"], feed)[0][0]
                times[device].append((time.perf_counter() - start) * 1000)
                results[device] = scores
            error = max(error, compare(results["cpu"], results["gpu"], labels, group, rules, rows))
            if control is not None:
                delta = compare(results["cpu"], results["fixed_cpu"], labels, group, rules, fixed_rows)
                control_error = max(control_error, delta)
        nodes = candidate.count
        cache_status = getattr(candidate, "cache_status", None)
    n = len(times["cpu"])
    a, b = timing(times["cpu"]), timing(times["gpu"])
    route = {
        "qualified": False,
        "stage": stage,
        "shape": list(shape),
        "threads": args.threads,
        "device": "coreml",
        "coreml_partition": args.partition,
        "file": filename,
        "sha256": assets.models[stage]["files"][f"onnx/{filename}"]["sha256"],
        "cpu_ms": a["median"],
        "gpu_ms": b["median"],
        "cpu_p95_ms": a["p95"],
        "gpu_p95_ms": b["p95"],
        "default_cpu_max_abs_diff": error,
        "decision_changes": sum(r["decision_changes"] for r in rows.values()),
        "finding_changes": sum(r["finding_changes"] for r in rows.values()),
        "assigned_compute_nodes": nodes,
        "first_ms": cold,
        **({"coreml_cache": cache_status} if cache_status else {}),
        "timed_batches": n,
        "checks_per_policy": (n + 1 + args.warmups) * shape[0],
        "policies": rows,
        "faster_pairs": sum(x > y for x, y in zip(times["cpu"], times["gpu"], strict=True)),
    }
    checks = {
        "enough_pairs": n >= 21,
        "placement": nodes > 0,
        "within_tolerance": error <= 0.01,
        "unchanged_decisions": not route["decision_changes"],
        "unchanged_findings": not route["finding_changes"],
        "faster_median": b["median"] < a["median"],
        "faster_p95": b["p95"] < a["p95"],
    }
    if control is not None:
        fixed = timing(times["fixed_cpu"])
        route["fixed_cpu"] = {
            "median_ms": fixed["median"],
            "p95_ms": fixed["p95"],
            "default_cpu_max_abs_diff": control_error,
            "policies": fixed_rows,
        }
        checks.update(
            fixed_cpu_parity=control_error <= 0.01
            and not any(r["decision_changes"] or r["finding_changes"] for r in fixed_rows.values()),
            faster_than_fixed_median=b["median"] < fixed["median"],
            faster_than_fixed_p95=b["p95"] < fixed["p95"],
        )
        # Keep the additional gates on individual rows for the profile reader.
        route["checks"] = checks
    return {
        "version": 2,
        "host": profile_host(),
        "max_score_drift": 0.01,
        "routes": [route],
        "checks": checks,
    }


def measure_shapes(args):
    """Leave every recorded row unapproved, including rows that pass the screen."""
    routes = []
    checks = {}
    host = profile_host()
    for shape in sorted(PARTITIONS[args.partition][2]):
        trial = copy(args)
        trial.batch_size = shape[0]
        trial.tokens = shape[1] if len(shape) == 2 else None
        report = measure(trial)
        if report["host"] != host:
            raise ValueError("Host changed during measurement")
        (row,) = report["routes"]
        row["checks"] = report["checks"]
        routes.append(row)
        checks["x".join(map(str, shape))] = all(report["checks"].values())
    return {"version": 2, "max_score_drift": 0.01, "host": host, "routes": routes, "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", required=True, choices=tuple(PARTITIONS))
    parser.add_argument("--all-shapes", action="store_true", help="Measure each supported shape separately")
    parser.add_argument("--tokens", type=int, help="Exact unpadded Text token count including special tokens")
    parser.add_argument("--batch-size", type=int, help="Exact tile count for Vision")
    parser.add_argument("--coreml-cache-dir", type=Path, help="Local program cache for Vision")
    parser.add_argument(
        "--fixed-cpu",
        action="store_true",
        help="Also require parity and faster median and p95 versus exact-shape CPU. Automatic for Small Vision streams and joint Text partitions.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", type=Path, nargs="+", help="Local folders of still images")
    source.add_argument(
        "--text-eval", type=Path, nargs="+", help="JSON Lines with text and optional input_source"
    )
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--max-batches", type=int, default=256)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.images) != (PARTITIONS[args.partition][0] == "vision"):
        parser.error("Choose input data for the requested model")
    if args.skip < 0 or args.warmups < 0 or min(args.max_batches, args.threads) < 1:
        parser.error("Invalid batch or thread count")
    if args.all_shapes:
        if args.batch_size is not None or args.tokens is not None:
            parser.error("--all-shapes cannot be combined with --tokens or --batch-size")
        report = measure_shapes(args)
    else:
        try:
            _shape(args.partition, args.batch_size, args.tokens)
        except ValueError as exc:
            parser.error(str(exc))
        report = measure(args)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return int(not all(report["checks"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
