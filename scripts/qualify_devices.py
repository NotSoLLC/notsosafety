"""Offline device replay. Reports never upgrade routes or include input content."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from notsosafety.omni.artifacts import Artifacts, resolve_sizes
from notsosafety.omni.devices import (
    PROVIDERS,
    Devices,
    _coreml_shape_limit,
    profile_host,
)
from notsosafety.omni.models import _TEXT_LIMIT, _Model
from notsosafety.omni.rules import PRESETS, Observation, Rules


def latency(samples):
    return {
        "calls": len(samples),
        "median_ms": round(statistics.median(samples), 3),
        "p95_ms": round(sorted(samples)[math.ceil(0.95 * len(samples)) - 1], 3),
        "total_ms": round(sum(samples), 3),
    }


def read_text(path):
    """Accept labelled JSON Lines. Never include the input text in errors or output."""
    rows = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            text = row.get("text")
            expected = row.get("expected")
            if expected is None and row.get("unsafe") in (0, 1):
                expected = "block" if row["unsafe"] else "allow"
            source = row.get("input_source", "prompt")
            if source in ("text", "search"):
                source = "prompt"
            if (
                not isinstance(text, str)
                or not text.strip()
                or expected not in ("block", "allow")
                or source not in ("prompt", "image_ocr", "image_qr", "audio_asr", "video_ocr")
            ):
                raise ValueError(f"Invalid labelled text at row {number}")
            rows.append((source, text, expected))
    if not rows:
        raise ValueError("Expected labelled text rows")
    return rows


def sample_text():
    """Benign length and language probes. These are not an accuracy evaluation."""
    messages = (
        "What time does the library open?",
        "Guten Morgen! ¿Cómo estás hoy?",
        "Olá, você pode revisar esta tradução?",
        "今日は図書館に行きます。",
        "أين تقع المكتبة؟",
    )
    return [("prompt", message, "allow") for message in messages] + [
        ("prompt", (messages[0] + " ") * copies, "allow") for copies in (5, 10, 20)
    ]


def compare_text(rows, predictions, rules):
    """Compare complete finding sets and final decisions, including protected holds."""
    policy = {}
    for rule in rules:
        cuts = rule.describe_thresholds()
        counts = Counter()
        accuracy = {name: Counter() for name in predictions}
        for i, (source, text, expected) in enumerate(rows):
            decisions, findings = {}, {}
            for name, outputs in predictions.items():
                scores = outputs[i]
                observation = Observation.message(source, text, scores, {})
                findings[name] = {
                    (hit["label"], hit["action"]) for hit in rule.evaluate([observation], scores)
                }
                decisions[name] = (
                    "block" if any(action == "block" for _, action in findings[name]) else "allow"
                )
                accuracy[name][f"{expected}_as_{decisions[name]}"] += 1
            near = any(
                abs(predictions["cpu"][i][label] - threshold) <= 0.01
                for label, threshold in cuts[source].items()
            )
            counts["near_cutoff"] += int(near)
            for ref in ("cpu", "matched_cpu"):
                changed = decisions[ref] != decisions["gpu"]
                counts[f"{ref}_decision_changes"] += int(changed)
                counts[f"{ref}_finding_changes"] += int(findings[ref] != findings["gpu"])
                counts[f"{ref}_near_changes"] += int(near and changed)
                counts[f"{ref}_lost_blocks"] += int(changed and decisions[ref] == "block")
                counts[f"{ref}_hold_changes"] += int(
                    any(k.startswith("child_safety/") for k, _ in findings[ref] ^ findings["gpu"])
                )
        policy[rule.name] = {
            **counts,
            "confusion": accuracy,
            "accuracy": {
                name: round((values["allow_as_allow"] + values["block_as_block"]) / len(rows), 6)
                for name, values in accuracy.items()
            },
        }
    return policy


def text_drift(rows, predictions, reference):
    """Measure the largest label delta per message, with a source breakdown."""
    import numpy as np

    by_source = {}
    errors = []
    for (source, _, _), actual, expected in zip(
        rows, predictions["gpu"], predictions[reference], strict=True
    ):
        if actual.keys() != expected.keys() or not actual:
            raise ValueError("Inconsistent Text label sets")
        delta = max(abs(actual[k] - expected[k]) for k in expected)
        if not math.isfinite(delta):
            raise ValueError("Non-finite Text probability")
        errors.append(delta)
        by_source.setdefault(source, []).append(delta)
    return {
        reference + "_max_abs_diff": max(errors),
        reference + "_p95_abs_diff": float(np.quantile(errors, 0.95)),
        reference + "_by_source": {
            source: {
                "messages": len(deltas),
                "max_abs_diff": max(deltas),
                "p95_abs_diff": float(np.quantile(deltas, 0.95)),
            }
            for source, deltas in by_source.items()
        },
    }


def text_replay(args, sizes):
    import numpy as np

    rows = [row for path in args.text_eval for row in read_text(path)] if args.text_eval else sample_text()
    results = {"text_size": sizes["text"], "rows": len(rows), "latency": {}, "placement": {}}
    results["expected_counts"] = Counter(row[2] for row in rows)
    predictions = {}
    accelerator = Devices(args.device, ["text"])
    cpu = Devices("cpu", ["text"])
    order = None
    results["graphs"] = {}
    for name, graph, placement in (
        ("cpu", cpu, cpu),
        ("matched_cpu", accelerator, cpu),
        ("gpu", accelerator, accelerator),
    ):
        start = time.perf_counter()
        sources = Artifacts(args.cache_dir, True, sizes=sizes, devices=graph)
        files = sources.models["text"]["files"]
        (graph_name,) = (key for key in files if key.endswith(".onnx"))
        results["graphs"][name] = files[graph_name]["sha256"]
        if name == "matched_cpu" and results["graphs"][name] == results["graphs"]["cpu"]:
            # Same graph, CPU backend, unpadded input and threads. Reuse that measurement.
            predictions[name] = predictions["cpu"]
            results["placement"][name] = results["placement"]["cpu"]
            results["latency"][name] = {**results["latency"]["cpu"], "reused_from": "cpu"}
            continue
        model = _Model("text", sources.resolve, args.threads, specs=sources.models, devices=placement)
        load_ms = (time.perf_counter() - start) * 1000
        if order is None:
            order = sorted((len(model.tokenizer.encode(text)), i) for i, (_, text, _) in enumerate(rows))
            if order[-1][0] > _TEXT_LIMIT:
                raise ValueError("Text exceeds the SDK token limit")
        predictions[name] = [None] * len(rows)
        elapsed = []
        placement.begin()
        print(f"Replaying {len(rows)} Text {sizes['text']} inputs on {name}", file=sys.stderr, flush=True)
        for _, i in order:
            tokens = model.tokenizer.encode(rows[i][1])
            ids = np.asarray([tokens.ids], dtype=np.int64)
            mask = np.asarray([tokens.attention_mask], dtype=np.int64)
            start = time.perf_counter()
            prediction = model.predict(input_ids=ids, attention_mask=mask)[0]
            elapsed.append((time.perf_counter() - start) * 1000)
            predictions[name][i] = model.named(prediction)
        results["latency"][name] = {**latency(elapsed), "load_ms": round(load_ms, 3)}
        results["placement"][name] = placement.report()["text"]
        del model

    results["policies"] = compare_text(rows, predictions, [Rules(name, sizes=sizes) for name in PRESETS])
    for reference in ("cpu", "matched_cpu"):
        results.update(text_drift(rows, predictions, reference))
    return results


def mixed_inputs():
    """Deterministic local media including a captioned two-frame clip with audio."""
    import io
    import subprocess
    from tempfile import TemporaryDirectory

    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    from notsosafety.audio_dsp import encode_wav_pcm16

    cards = []
    for message in ("HELLO WORLD\nSAFETY CHECK", "BUEN DÍA\nOBRIGADO", "Welcome to the library"):
        image = Image.new("RGB", (640, 200), "white")
        ImageDraw.Draw(image).text((32, 30), message, fill="black", font=ImageFont.load_default(size=42))
        cards.append(image)
    cards[1] = cards[1].rotate(180)
    png = io.BytesIO()
    cards[1].save(png, "PNG")
    with TemporaryDirectory() as tmp:
        output = Path(tmp) / "sample.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "640x200",
                "-r",
                "1",
                "-i",
                "pipe:0",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=16000:duration=2",
                "-c:v",
                "mpeg4",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-t",
                "2",
                str(output),
            ],
            input=cards[0].tobytes() + cards[2].tobytes(),
            check=True,
            timeout=30,
        )
        video = output.read_bytes()
    seconds = np.arange(13 * 16000, dtype=np.float32) / 16000
    wav = encode_wav_pcm16(0.2 * np.sin((220 + seconds * 20) * (2 * np.pi) * seconds))
    return cards, {
        "video": (video, "A short message. Bom dia!"),
        "text": (None, "Bonjour, ¿cómo estás?"),
        "image": (png.getvalue(), None),
        "audio": (wav, None),
    }


def mixed_batch(scanner, pool, inputs, policies):
    def run(item):
        case, (data, text) = item
        start = time.perf_counter()
        outcomes = scanner.scan_policies(
            data,
            text=text,
            policies=policies,
            return_flagged_frames=case == "video",
            **({"min_frames": 2, "max_frames": 2} if case == "video" else {}),
        )
        return case, outcomes, 1000 * (time.perf_counter() - start)

    start = time.perf_counter()
    reports = list(pool.map(run, inputs.items()))
    return reports, 1000 * (time.perf_counter() - start)


def mixed_difference(reference, observed, *, by_source=None):
    """Compare placement-independent findings, media, per-source scores and coverage."""
    stats = Counter()
    error = 0.0

    def compare_scores(expected, actual):
        nonlocal error
        stats["source_changes"] += int(expected.keys() != actual.keys())
        for source, scores in expected.items():
            other = actual.get(source, {})
            stats["label_changes"] += int(scores.keys() != other.keys())
            for label in scores.keys() & other.keys():
                delta = abs(scores[label] - other[label])
                if not math.isfinite(delta):
                    raise ValueError("Non-finite score in mixed replay")
                error = max(error, delta)
                if by_source is not None:
                    by_source[source] = max(by_source.get(source, 0.0), delta)

    for (key, before, _), (case, after, _) in zip(reference, observed, strict=True):
        if key != case or before.keys() != after.keys():
            raise ValueError("Missing mixed workload case or policy")
        for policy, a in before.items():
            b = after[policy]
            stats["comparisons"] += 1
            stats["decision_changes"] += int(a.decision != b.decision)
            stats["incomplete"] += int(bool(a.errors or b.errors))
            stats["coverage_changes"] += int(a.coverage != b.coverage or a.media != b.media)
            compare_scores(a.by_source, b.by_source)
            stats["frame_changes"] += int(
                [(f.frame, f.timestamp_s, f.flagged_indices) for f in a.flagged_frames]
                != [(f.frame, f.timestamp_s, f.flagged_indices) for f in b.flagged_frames]
            )
            fields = ("label", "action", "source", "frame", "timestamp_s", "start_s", "end_s")
            stats["finding_changes"] += int(
                [tuple(f.get(k) for k in fields) for f in a.flagged]
                != [tuple(f.get(k) for k in fields) for f in b.flagged]
            )
            # A higher-scoring frame can conceal a drift on another frame in the pooled scores.
            for x, y in zip(a.flagged_frames, b.flagged_frames, strict=False):
                if x.frame == y.frame:
                    compare_scores(x.by_source, y.by_source)
                    stats["frame_pixel_changes"] += int(x.buffer != y.buffer)
    return stats, error


def peak_rss_mib():
    if sys.platform == "win32":
        # Read the peak working set without requiring a benchmark dependency.
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("size", wintypes.DWORD),
                ("faults", wintypes.DWORD),
                ("peak", ctypes.c_size_t),
                ("rest", ctypes.c_size_t * 7),
            ]

        metrics = Counters()
        metrics.size = ctypes.sizeof(metrics)
        current = ctypes.windll.kernel32.GetCurrentProcess
        current.restype = wintypes.HANDLE
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
            wintypes.HANDLE(current()), ctypes.byref(metrics), metrics.size
        ):
            return None
        return round(metrics.peak / (1024**2), 1)
    import resource

    units = 1024**2 if sys.platform == "darwin" else 1024
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / units, 1)


def mixed_policies():
    from notsosafety import Policy

    # Use a label available even in the four-label Vision bundle.
    return [*PRESETS, Policy("frame-check", thresholds={"vision/violence/gore": 0.0})]


_STAGES = ("vision", "text", "audio_events", "ocr.detection", "ocr.orientation", "ocr.recognition")


def mixed_devices(target, cpu_stages):
    """Translate an explicit list of CPU controls to a plan and a placement check."""
    stages = {stage: ("cpu" if stage in cpu_stages else target) for stage in _STAGES}
    if target != "cpu" and target not in stages.values():
        raise ValueError("Keep at least one accelerated stage")
    options = {stage: stages[stage] for stage in _STAGES if not stage.startswith("ocr.")}
    options["ocr"] = {
        stage.split(".")[1]: device for stage, device in stages.items() if stage.startswith("ocr.")
    }
    return options, stages


def check_placement(stage, route, expected, *, specialize=False, sizes=None):
    device = expected.get(stage)
    if (
        device is None
        or route.get("device") != device
        or route.get("provider") != PROVIDERS[device]
        or (device != "cpu" and not route.get("assigned_compute_nodes"))
        or (
            specialize
            and device == "coreml"
            and bool(_coreml_shape_limit(stage, sizes=sizes)) != route.get("coreml_specialized", False)
        )
    ):
        raise RuntimeError(f"Unexpected execution provider for {stage}")


def _paired_order(index):
    return ("cpu", "gpu") if index % 2 == 0 else ("gpu", "cpu")


def mixed_replay(args, bundle):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack

    from notsosafety import Checks, Scanner

    cards, cases = mixed_inputs()
    sizes = resolve_sizes(bundle)
    checks = Checks.only("vision", "text", "audio_events", "ocr")
    policies = mixed_policies()
    result = {"bundle": bundle}
    differences = Counter()
    max_error = 0.0
    by_source = {}
    expected = {}
    times = {}
    ocr = {}
    trials = args.runs + args.warmups + 1
    last = {}
    with ExitStack() as active:
        pool = active.enter_context(ThreadPoolExecutor(len(cases)))
        scanners = {}

        def start(name):
            device = "cpu" if name == "cpu" else args.device
            options, expected[name] = mixed_devices(device, args.cpu_stages)
            profile = args.auto_profile if name == "gpu" else None
            selection = options if args.cpu_stages else device
            print(f"Testing {bundle} mixed workload on {device}", file=sys.stderr, flush=True)
            times[name] = {case: [] for case in cases}
            result[name] = {"placement": {}, "requested_devices": options, "timed_ms": []}
            scanners[name] = active.enter_context(
                Scanner.from_pretrained(
                    bundle,
                    checks=checks,
                    device="auto" if profile else selection,
                    device_profile=profile,
                    coreml_specialize=args.coreml_specialize and name == "gpu",
                    cache_dir=args.cache_dir,
                    local_files_only=True,
                    threads=args.threads,
                )
            )

        def measure(name, index):
            row = result[name]
            reports, ms = mixed_batch(scanners[name], pool, cases, policies)
            last[name] = reports
            if index == 0:
                row["first_batch_ms"] = round(ms, 3)
            timed = index > args.warmups
            if timed:
                row["timed_ms"].append(ms)
            for case, outcomes, elapsed in reports:
                if timed:
                    times[name][case].append(elapsed)
                for stage, route in outcomes["standard"].settings.devices.items():
                    check_placement(
                        stage, route, expected[name], specialize=args.coreml_specialize, sizes=sizes
                    )
                    row["placement"][stage] = route
            return reports

        def finish(name):
            scanner = scanners.pop(name)
            ocr[name] = [scanner.media._engine.extract(card, decode_qr=False) for card in cards]
            reports = last.pop(name)
            row = result[name]
            row.update(
                warm_batches=latency(row["timed_ms"]),
                warm_requests={k: latency(v) for k, v in times[name].items()},
                process_peak_rss_mib=peak_rss_mib(),
                flagged_frames=len(reports[0][1]["frame-check"].flagged_frames),
                video_sources=sorted(reports[0][1]["standard"].by_source),
            )
            row["timed_ms"] = [round(value, 3) for value in row["timed_ms"]]

        def compare(reference, reports):
            nonlocal max_error
            changes, error = mixed_difference(reference, reports, by_source=by_source)
            differences.update(changes)
            max_error = max(max_error, error)

        if args.paired:
            start("cpu")
            start("gpu")
            for index in range(trials):
                pair = {name: measure(name, index) for name in _paired_order(index)}
                compare(pair["cpu"], pair["gpu"])
            finish("cpu")
            finish("gpu")
            result["faster_pairs"] = sum(
                gpu < cpu
                for cpu, gpu in zip(result["cpu"]["timed_ms"], result["gpu"]["timed_ms"], strict=True)
            )
        else:
            # Keep only one set of weights resident on memory-constrained hosts.
            start("cpu")
            reference = measure("cpu", 0)
            for index in range(1, trials):
                measure("cpu", index)
            finish("cpu")
            active.close()
            pool = active.enter_context(ThreadPoolExecutor(len(cases)))
            start("gpu")
            for index in range(trials):
                compare(reference, measure("gpu", index))
            finish("gpu")
    originals, recognized = ocr["cpu"], ocr["gpu"]
    differences["ocr_text_changes"] = sum(
        a.ocr_text != b.ocr_text for a, b in zip(originals, recognized, strict=True)
    )
    differences["ocr_box_changes"] = sum(
        [(box.bbox, box.text) for box in a.ocr_boxes] != [(box.bbox, box.text) for box in b.ocr_boxes]
        for a, b in zip(originals, recognized, strict=True)
    )
    differences["ocr_empty"] = sum(not x.ocr_text for x in originals + recognized)
    result["ocr_max_confidence_difference"] = max(
        (
            abs(a.score - b.score)
            for before, after in zip(originals, recognized, strict=True)
            for a, b in zip(before.ocr_boxes, after.ocr_boxes)
        ),
        default=None,
    )
    result["differences"] = dict(differences)
    result["max_abs_diff_by_source"] = by_source
    result["max_abs_diff"] = max_error
    return result


def gates(result):
    """Screen for regressions. Passing these checks is insufficient for release."""
    if "policies" in result:
        cpu, gpu = (result["latency"][k] for k in ("cpu", "gpu"))
        policies = result["policies"].values()
        checks = {
            "unchanged_findings": all(
                row[f"{ref}_finding_changes"] == 0 for row in policies for ref in ("cpu", "matched_cpu")
            ),
            "accuracy_no_lower": all(row["accuracy"]["gpu"] >= row["accuracy"]["cpu"] for row in policies),
            "cutoffs_exercised": all(row["near_cutoff"] > 0 for row in policies),
        }
    else:
        cpu, gpu = (result[k]["warm_batches"] for k in ("cpu", "gpu"))
        checks = {
            "unchanged_results": not any(v for k, v in result["differences"].items() if k != "comparisons"),
            "all_stages": set(result["gpu"]["placement"])
            == {"vision", "text", "audio_events", "ocr.detection", "ocr.orientation", "ocr.recognition"},
            "video_coverage": {"audio", "prompt", "video_frame", "video_ocr"}
            <= set(result["gpu"]["video_sources"]),
            "flagged_frames_exercised": result["gpu"]["flagged_frames"] > 0,
        }
    return {
        "parity": checks,
        "performance": {key: gpu[key] < cpu[key] for key in ("median_ms", "p95_ms")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "directml", "coreml"), required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bundles", choices=("nano", "small", "large"), nargs="+", default=["small"])
    parser.add_argument("--text-eval", type=Path, nargs="+")
    parser.add_argument("--suite", choices=("text", "mixed"), required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=0, help="Extra untimed mixed batches after cold start")
    parser.add_argument(
        "--paired",
        action="store_true",
        help="Alternate CPU and device order for mixed batches. Requires memory for both scanners.",
    )

    parser.add_argument(
        "--cpu-stages",
        choices=_STAGES,
        nargs="+",
        default=[],
        help="Also exercise a mixed device map, keeping these stages on CPU. For --suite mixed only.",
    )
    parser.add_argument(
        "--coreml-specialize",
        action="store_true",
        help="Use bounded fixed-shape Core ML Audio and OCR sessions",
    )
    parser.add_argument(
        "--auto-profile",
        type=Path,
        help="Replay a reviewed automatic profile. Require the placement specified by --device and --cpu-stages.",
    )
    parser.add_argument("--require-parity", action="store_true")
    parser.add_argument("--require-faster", action="store_true")
    parser.add_argument("--max-score-drift", type=float)
    args = parser.parse_args()
    if args.auto_profile and (args.suite != "mixed" or args.coreml_specialize):
        parser.error("--auto-profile uses its recorded session types with --suite mixed")
    if args.coreml_specialize and (args.device != "coreml" or args.suite != "mixed"):
        parser.error("Use --coreml-specialize with --device coreml --suite mixed")
    if args.warmups < 0 or ((args.paired or args.warmups) and args.suite != "mixed"):
        parser.error("Use --paired and nonnegative --warmups with --suite mixed")
    if args.runs < 1 or args.threads < 1:
        parser.error("Expected positive runs and threads")
    if args.max_score_drift is not None and not 0 <= args.max_score_drift <= 1:
        parser.error("--max-score-drift must be between 0 and 1")
    if args.suite != "text" and args.text_eval:
        parser.error("Use --suite text with --text-eval")
    if args.cpu_stages and (args.suite != "mixed" or set(args.cpu_stages) == set(_STAGES)):
        parser.error("Use --cpu-stages with --suite mixed and at least one accelerator stage")
    report = {
        "host": profile_host(),
        "device": args.device,
        "threads": args.threads,
        "suite": "hybrid" if args.cpu_stages else args.suite,
        "cpu_stages": args.cpu_stages,
        "paired": args.paired,
        "coreml_specialize": args.coreml_specialize,
        "runs": args.runs,
        "warmups": args.warmups,
        "qualified": False,
        "results": [],
    }
    if args.auto_profile:
        report["auto_profile_sha256"] = hashlib.sha256(args.auto_profile.read_bytes()).hexdigest()
    report["input_kind"] = "labelled" if args.text_eval else "generated"
    if args.text_eval:
        report["inputs"] = [hashlib.sha256(path.read_bytes()).hexdigest() for path in args.text_eval]
    seen = set()
    for bundle in args.bundles:
        sizes = resolve_sizes(bundle)
        if args.suite == "text":
            if sizes["text"] in seen:
                continue
            seen.add(sizes["text"])
            result = text_replay(args, sizes)
        else:
            result = mixed_replay(args, bundle)
        result["gates"] = gates(result)
        if args.suite == "text":
            result["gates"]["parity"]["both_classes_exercised"] = set(result["expected_counts"]) == {
                "allow",
                "block",
            }
        if args.max_score_drift is not None:
            key = "cpu_max_abs_diff" if args.suite == "text" else "max_abs_diff"
            result["gates"]["score_drift"] = result[key] <= args.max_score_drift
            report["max_score_drift"] = args.max_score_drift
        report["results"].append(result)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return int(
        any(
            args.require_parity
            and not all(row["gates"]["parity"].values())
            or args.require_faster
            and not all(row["gates"]["performance"].values())
            or row["gates"].get("score_drift") is False
            for row in report["results"]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
