"""Offline qualification checks that do not require weights or a GPU."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from notsosafety.omni.rules import Rules

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1] if PROJECT.parts[-2:] == ("sdk", "python") else PROJECT
SCRIPTS = ROOT / "scripts"
SPEC = importlib.util.spec_from_file_location(
    "qualify_devices", SCRIPTS / "qualify_devices.py"
)
qualify = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(qualify)


@pytest.mark.parametrize(
    "cpu_minor,gpu_minor,explicit_drop,lost_blocks,hold_changes",
    [
        pytest.param(0.0, 0.0, 0.001, 1, 0, id="ordinary-cutoff-crossed"),
        pytest.param(0.5, 0.5, 0.001, 0, 0, id="protected-hold-remains"),
        pytest.param(0.5, 0.0, 0.0, 0, 1, id="hold-lost-but-ordinary-block-remains"),
    ],
)
def test_cutoff_replay_counts_lost_blocks_and_protected_holds(
    cpu_minor, gpu_minor, explicit_drop, lost_blocks, hold_changes
):
    rules = Rules("standard")
    cuts = rules.describe_thresholds()["prompt"]
    baseline = {label: 0.0 for label in cuts}
    baseline["text/subject/minor"] = cpu_minor
    baseline["text/sexual/explicit"] = cuts["text/sexual/explicit"]
    gpu = {
        **baseline,
        "text/subject/minor": gpu_minor,
        "text/sexual/explicit": baseline["text/sexual/explicit"] - explicit_drop,
    }
    predictions = {"cpu": [baseline], "matched_cpu": [gpu], "gpu": [gpu]}
    reports = qualify.compare_text(
        [("prompt", "local sample", "block")], predictions, [rules]
    )
    report = reports["standard"]
    # A finding can disappear while another rule still blocks the same sample.
    assert report["near_cutoff"] == 1
    assert report["cpu_finding_changes"] == 1
    assert report["cpu_lost_blocks"] == report["cpu_near_changes"] == lost_blocks
    assert report["cpu_hold_changes"] == hold_changes
    assert report["matched_cpu_hold_changes"] == report["matched_cpu_finding_changes"] == 0
    assert report["accuracy"] == {"cpu": 1, "matched_cpu": 1 - lost_blocks, "gpu": 1 - lost_blocks}
    assert "local sample" not in json.dumps(reports)
    checks = qualify.gates(
        {
            "policies": reports,
            "latency": {
                "cpu": qualify.latency([3, 3, 5]),
                "gpu": qualify.latency([1, 1, 9]),
            },
        }
    )
    assert checks["parity"] == {
        "accuracy_no_lower": lost_blocks == 0,
        "unchanged_findings": False,
        "cutoffs_exercised": True,
    }
    assert checks["performance"] == {"median_ms": True, "p95_ms": False}


def test_read_labelled_sources_and_reject_incomplete_rows(tmp_path):
    source = tmp_path / "text.jsonl"
    source.write_text(
        '{"text":"first","input_source":"search","unsafe":1}\n'
        '{"text":"second","input_source":"image_ocr","expected":"allow"}\n',
        encoding="utf-8",
    )
    assert qualify.read_text(source) == [
        ("prompt", "first", "block"),
        ("image_ocr", "second", "allow"),
    ]
    source.write_text('{"text":"no label"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="row 1"):
        qualify.read_text(source)


def test_mixed_comparison_includes_source_coverage_time_and_frame_identity():
    def report(frame, status, score):
        result = SimpleNamespace(
            decision="block",
            errors=[],
            coverage={"vision": {"status": status}},
            media={},
            flagged_frames=[
                SimpleNamespace(frame=frame, timestamp_s=frame / 2, flagged_indices=[0])
            ],
            flagged=[
                {
                    "frame": frame,
                    "label": "example",
                    "action": "block",
                    "source": "video_frame",
                }
            ],
            by_source={"video_frame": {"example": score}},
        )
        return [("video", {"standard": result}, 0)]

    changes, delta = qualify.mixed_difference(
        report(0, "ran", 0.7), report(1, "stopped", 0.8)
    )
    assert changes["decision_changes"] == 0
    assert (
        changes["coverage_changes"]
        == changes["finding_changes"]
        == changes["frame_changes"]
        == 1
    )
    assert delta == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("flags", "exit_code"),
    [([], 0), (["--require-parity"], 1), (["--require-faster"], 1)],
)
def test_diagnostic_mode_and_ci_gates_never_promote(
    tmp_path, monkeypatch, flags, exit_code
):
    entry = {
        "warm_batches": qualify.latency([10]),
        "placement": {},
        "video_sources": [],
        "flagged_frames": 0,
    }
    monkeypatch.setattr(qualify, "profile_host", lambda: {"adapter": "test"})
    monkeypatch.setattr(
        qualify,
        "mixed_replay",
        lambda *_: {"cpu": entry, "gpu": entry, "differences": {}},
    )
    target = tmp_path / "evidence.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qualify_devices.py",
            "--device",
            "directml",
            "--suite",
            "mixed",
            "--output",
            str(target),
            *flags,
        ],
    )
    assert qualify.main() == exit_code
    assert json.loads(target.read_text())["qualified"] is False


def test_operator_workflow_runs_each_suite_and_preserves_diagnostics(
    tmp_path, monkeypatch
):
    spec = importlib.util.spec_from_file_location(
        "hardware", SCRIPTS / "check_hardware.py"
    )
    hardware = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hardware)
    commands = []
    prefetched = []
    labelled = tmp_path / "examples.jsonl"
    labelled.write_text(
        '{"text":"one","expected":"allow"}\n{"text":"two","expected":"block"}\n'
    )

    class TestScanner:
        @classmethod
        def from_pretrained(cls, bundle, *, device, local_files_only, **kwargs):
            assert local_files_only
            prefetched.append((bundle, device))
            return cls()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def prefetch(self):
            pass

    def run(command, **kwargs):
        commands.append(command)
        Path(command[-1]).write_text("{}")
        return SimpleNamespace(returncode=int("text" in command))

    monkeypatch.setattr(hardware, "Scanner", TestScanner)
    monkeypatch.setattr(hardware, "version", lambda name: "test")
    monkeypatch.setattr(hardware.shutil, "which", lambda name: name)
    monkeypatch.setattr(hardware.subprocess, "run", run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_hardware.py",
            "--device",
            "directml",
            "--strict",
            "--text-eval",
            str(labelled),
            "--output",
            str(tmp_path),
        ],
    )
    with monkeypatch.context() as m:
        m.setattr(
            sys,
            "argv",
            [arg for arg in sys.argv if arg not in ("--text-eval", str(labelled))],
        )
        with pytest.raises(SystemExit):
            hardware.main()
        assert not prefetched and not commands
    assert hardware.main() == 1
    assert len(commands) == 3
    for args in commands[1:]:
        assert "--require-parity" in args and "--require-faster" in args
    assert prefetched == [
        (size, device)
        for size in ("nano", "small", "large")
        for device in ("directml", "cpu")
    ]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert not summary["qualified"]
    assert [row["exit_code"] for row in summary["checks"].values()] == [0, 1, 0]
    assert all(len(row["sha256"]) == 64 for row in summary["checks"].values())


def test_offline_report_verification(tmp_path, monkeypatch):
    import hashlib

    from notsosafety.omni.artifacts import MANIFEST
    from notsosafety.omni.devices import OCR_STAGES
    from notsosafety.omni.media import _OCR_MODELS

    spec = importlib.util.spec_from_file_location(
        "hardware", SCRIPTS / "check_hardware.py"
    )
    hardware = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hardware)
    monkeypatch.setattr(hardware, "version", lambda name: "test")
    host = {
        "system": "Windows",
        "machine": "AMD64",
        "release": "11",
        "adapter": "test",
        "runtime": "test",
    }
    placement = {
        "provider": "DmlExecutionProvider",
        "device": "directml",
        "assigned_compute_nodes": 4,
    }
    reports = {"profile": {"host": host, "routes": []}}

    def route(stage, name, digest, shape):
        reports["profile"]["routes"].append(
            {
                "stage": stage,
                "file": name,
                "sha256": digest,
                "shape": shape,
                "qualified": False,
                "device": "directml",
                "placement": placement.copy(),
                "default_cpu_max_abs_diff": 0.004,
            }
        )

    for name, graph in _OCR_MODELS.items():
        route(OCR_STAGES[name], *graph, [1, 3, 48, 192])
    for family in ("audio", "vision", "text"):
        files = MANIFEST["models"][family + "-small"]["files"]
        filename = next(f for f in files if f.endswith(".fp16.onnx"))
        for shape in [[1, 11], [1, 256]] if family == "text" else [[1, 3, 256, 256]]:
            route(
                "audio_events" if family == "audio" else family,
                Path(filename).name,
                files[filename]["sha256"],
                shape,
            )

    cpu = qualify.latency([3.5, 4.0])
    gpu = qualify.latency([1.5, 2.0])
    policy = {
        "near_cutoff": 1,
        "accuracy": {"cpu": 1, "gpu": 1},
        **{
            f"{ref}_{metric}": 0
            for ref in ("cpu", "matched_cpu")
            for metric in (
                "decision_changes",
                "finding_changes",
                "near_changes",
                "lost_blocks",
                "hold_changes",
            )
        },
    }
    for key in ("text", "mixed"):
        row = (
            {
                "text_size": "small",
                "placement": {"gpu": placement},
                "cpu_max_abs_diff": 0.005,
                "rows": 2,
                "expected_counts": {"block": 1, "allow": 1},
                "policies": {
                    p: policy.copy() for p in ("relaxed", "standard", "strict")
                },
                "latency": {"cpu": cpu.copy(), "gpu": gpu.copy()},
            }
            if key == "text"
            else {
                "bundle": "small",
                "cpu": {"warm_batches": cpu.copy()},
                "gpu": {
                    "warm_batches": gpu.copy(),
                    "placement": {
                        r["stage"]: placement for r in reports["profile"]["routes"]
                    },
                    "video_sources": ["audio", "prompt", "video_frame", "video_ocr"],
                    "flagged_frames": 1,
                },
                "differences": {
                    "comparisons": 12,
                    "decision_changes": 0,
                    "incomplete": 0,
                    "coverage_changes": 0,
                    "source_changes": 0,
                    "label_changes": 0,
                    "frame_changes": 0,
                    "finding_changes": 0,
                    "frame_pixel_changes": 0,
                    "ocr_text_changes": 0,
                    "ocr_box_changes": 0,
                    "ocr_empty": 0,
                },
                "max_abs_diff": 0.005,
            }
        )
        gates = qualify.gates(row)
        if key == "text":
            gates["parity"]["both_classes_exercised"] = True
        reports[key] = {
            "host": host,
            "device": "directml",
            "suite": key,
            "input_kind": "labelled",
            "inputs": ["fixture"],
            "results": [dict(row, gates=gates)],
        }

    def write():
        checks = {}
        for key, value in reports.items():
            data = json.dumps(value).encode()
            (tmp_path / (key + ".json")).write_bytes(data)
            checks[key] = {"exit_code": 0, "sha256": hashlib.sha256(data).hexdigest()}
        summary = {
            "sdk": "test",
            "device": "directml",
            "bundles": ["small"],
            "checks": checks,
        }
        (tmp_path / "summary.json").write_text(json.dumps(summary))

    def verify():
        return hardware.verify_reports(
            tmp_path, "directml", ["small"], strict=True, max_score_drift=0.01
        )

    write()
    assert verify() == []
    assert hardware.matching_host({"system": "Linux", "machine": "x86_64"}, "cuda")
    assert not hardware.matching_host({"system": "Linux", "machine": "aarch64"}, "cuda")
    host["system"] = "Linux"
    write()
    assert verify() == ["host identification"]
    host["system"] = "Windows"
    text_row = reports["text"]["results"][0]
    mixed_row = reports["mixed"]["results"][0]
    for target, key, value, expected in (
        (text_row["policies"]["strict"], "cpu_lost_blocks", 1, "text parity"),
        (text_row["expected_counts"], "block", 0, "text coverage"),
        (text_row["latency"]["gpu"], "p95_ms", 8, "text performance"),
        (text_row["gates"], "parity", {"unchanged": True}, "text parity"),
        (mixed_row["gpu"]["warm_batches"], "median_ms", -2, "mixed performance"),
        (mixed_row["differences"], "comparisons", 0, "mixed coverage"),
        (mixed_row["differences"], "ocr_empty", 1, "mixed parity"),
        (mixed_row["gates"], "performance", {"median_ms": True}, "mixed performance"),
    ):
        previous = target[key]
        target[key] = value
        write()
        assert verify() == [expected]
        target[key] = previous
    write()
    (tmp_path / "text.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        verify()
    reports["text"]["host"] = {**host, "runtime": "other"}
    write()
    with pytest.raises(ValueError, match="hardware"):
        verify()
    reports["text"]["host"] = host
    reports["text"]["input_kind"] = "generated"
    reports["mixed"]["results"][0]["max_abs_diff"] = 0.02
    reports["profile"]["routes"].pop()
    reports["profile"]["routes"][0]["placement"]["assigned_compute_nodes"] = 0
    reports["profile"]["routes"][1]["sha256"] = "0" * 64
    write()
    assert set(verify()) == {
        "mixed score drift",
        "text model or input shapes",
        "labelled text replay",
        "ocr.detection placement or export",
        "ocr.orientation placement or export",
    }


@pytest.mark.parametrize("bundle", ["nano", "small", "large"])
def test_mixed_replay_policy_is_available_in_every_bundle(bundle):
    from notsosafety.omni.artifacts import resolve_sizes

    rules = [
        Rules(policy, sizes=resolve_sizes(bundle))
        for policy in qualify.mixed_policies()
    ]
    assert [rule.name for rule in rules] == [
        "relaxed",
        "standard",
        "strict",
        "frame-check",
    ]
    assert (
        rules[-1].describe_thresholds()["video_frame"]["vision/violence/gore"]["photo"]
        == 0
    )


def test_individual_frame_drift_is_visible_below_the_video_maximum():
    def results(sample_score, image):
        frame = SimpleNamespace(
            frame=0,
            timestamp_s=0,
            flagged_indices=[0],
            buffer=image,
            by_source={"video_frame": {"example": sample_score}},
        )
        item = SimpleNamespace(
            decision="block",
            errors=[],
            coverage={},
            media={},
            flagged_frames=[frame],
            flagged=[],
            by_source={"video_frame": {"example": 0.95}, "prompt": {"other": 0.1}},
        )
        return [("video", {"comparison": item}, 1.0)]

    sources = {}
    changes, drift = qualify.mixed_difference(
        results(0.3, b"a"), results(0.45, b"b"), by_source=sources
    )
    assert changes["frame_pixel_changes"] == 1
    assert drift == pytest.approx(0.15)
    assert sources == {"video_frame": pytest.approx(0.15), "prompt": 0.0}


def test_text_drift_by_source_excludes_inputs_and_checks_label_alignment():
    rows = [("prompt", "original", "allow"), ("image_ocr", "extracted", "allow")]
    predictions = {
        "cpu": [{"x": 0.3}, {"x": 0.7}],
        "gpu": [{"x": 0.31}, {"x": 0.699}],
    }
    result = qualify.text_drift(rows, predictions, "cpu")
    assert result["cpu_max_abs_diff"] == pytest.approx(0.01)
    assert result["cpu_by_source"]["image_ocr"]["max_abs_diff"] == pytest.approx(0.001)
    assert "original" not in json.dumps(result)
    predictions["gpu"][0]["y"] = 0.5
    with pytest.raises(ValueError, match="label sets"):
        qualify.text_drift(rows, predictions, "cpu")


def test_hybrid_placement_requires_the_requested_provider_for_every_stage():
    options, expected = qualify.mixed_devices("coreml", ["text", "ocr.orientation"])
    assert options == {
        "text": "cpu",
        "vision": "coreml",
        "audio_events": "coreml",
        "ocr": {"detection": "coreml", "orientation": "cpu", "recognition": "coreml"},
    }
    cpu = {"device": "cpu", "provider": "CPUExecutionProvider"}
    coreml = {
        "device": "coreml",
        "provider": "CoreMLExecutionProvider",
        "assigned_compute_nodes": 2,
    }
    qualify.check_placement("text", cpu, expected)
    qualify.check_placement("vision", coreml, expected)
    for mismatch in (
        cpu,
        {**coreml, "assigned_compute_nodes": 0},
        {**coreml, "provider": "CPUExecutionProvider"},
    ):
        with pytest.raises(RuntimeError):
            qualify.check_placement("vision", mismatch, expected)
    with pytest.raises(ValueError):
        qualify.mixed_devices("cuda", list(expected))


def test_hybrid_results_cannot_be_mistaken_for_all_gpu_qualification(
    tmp_path, monkeypatch
):
    output = tmp_path / "local.json"
    route = {
        "warm_batches": qualify.latency([10]),
        "placement": {},
        "video_sources": [],
        "flagged_frames": 0,
    }
    monkeypatch.setattr(qualify, "profile_host", lambda: {"adapter": "test"})
    monkeypatch.setattr(
        qualify,
        "mixed_replay",
        lambda *_: {"cpu": route, "gpu": route, "differences": {}},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qualify_devices.py",
            "--device",
            "coreml",
            "--suite",
            "mixed",
            "--cpu-stages",
            "text",
            "vision",
            "--output",
            str(output),
        ],
    )
    assert qualify.main() == 0
    assert json.loads(output.read_text())["suite"] == "hybrid"


@pytest.mark.parametrize("middle", [0.6, float("nan")])
def test_profile_checks_every_output_outside_inference_timer(monkeypatch, middle):
    import math

    import numpy as np

    path = SCRIPTS / "benchmark_devices.py"
    module = importlib.util.spec_from_file_location("benchmark", path)
    benchmark = importlib.util.module_from_spec(module)
    module.loader.exec_module(benchmark)
    values = iter([0.5, 0.5, middle, 0.5])

    class Provider:
        def __init__(self, *_):
            pass

        def report(self):
            return {"vision": {}}

        def session(self, *_args, **_options):
            return SimpleNamespace(run=lambda *_: [np.asarray([next(values)])])

    monkeypatch.setattr(benchmark, "Devices", Provider)
    args = SimpleNamespace(threads=1, warmups=1, runs=2)

    def measure():
        return benchmark.measure(
            args,
            "vision",
            Path("model.int8.onnx"),
            "coreml",
            {},
            references=(np.asarray([0.5]), np.asarray([0.4])),
        )

    if math.isnan(middle):
        with pytest.raises(RuntimeError, match="invalid output"):
            measure()
    else:
        assert measure()[-1] == pytest.approx([0.1, 0.2])


def test_paired_workloads_compare_every_pair_but_time_only_warm_runs(monkeypatch):
    from contextlib import nullcontext

    from notsosafety import Scanner

    calls = []
    times = {"cpu": iter([100, 90, 3, 4]), "coreml": iter([3000, 300, 2, 5])}
    comparisons = []

    def batch(device, *_):
        calls.append(device)
        ms = next(times[device])
        result = SimpleNamespace(
            settings=SimpleNamespace(devices={}), flagged_frames=[], by_source={}
        )
        return [("video", {"standard": result, "frame-check": result}, ms)], ms

    def compare(cpu, gpu, **_):
        comparisons.append((cpu[0][2], gpu[0][2]))
        return {"comparisons": 1}, 0.007 if len(comparisons) == 2 else 0.0

    monkeypatch.setattr(
        Scanner, "from_pretrained", lambda *_, device, **kw: nullcontext(device)
    )
    monkeypatch.setattr(qualify, "mixed_inputs", lambda: ([], {"video": (None, "")}))
    monkeypatch.setattr(qualify, "mixed_batch", batch)
    monkeypatch.setattr(qualify, "mixed_difference", compare)
    args = SimpleNamespace(
        runs=2,
        warmups=1,
        threads=4,
        device="coreml",
        cpu_stages=[],
        coreml_specialize=True,
        auto_profile=None,
        cache_dir=None,
        paired=True,
    )
    result = qualify.mixed_replay(args, "small")
    assert calls == ["cpu", "coreml", "coreml", "cpu"] * 2
    assert comparisons == [(100, 3000), (90, 300), (3, 2), (4, 5)]
    assert result["max_abs_diff"] == 0.007
    assert result["cpu"]["timed_ms"] == [3, 4]
    assert result["gpu"]["timed_ms"] == [2, 5]
    assert result["faster_pairs"] == 1
    assert not qualify.gates(result)["parity"]["all_stages"]


@pytest.mark.parametrize(
    "flags",
    [
        ["text", "--paired"],
        ["mixed", "--warmups", "-1"],
        ["mixed", "--device", "cuda", "--coreml-specialize"],
        ["mixed", "--auto-profile", "profile.json", "--coreml-specialize"],
    ],
)
def test_reject_incompatible_mixed_options(monkeypatch, flags):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qualify_devices.py",
            "--output",
            "unused.json",
            "--device",
            "coreml",
            "--suite",
            *flags,
        ],
    )
    with pytest.raises(SystemExit) as exc:
        qualify.main()
    assert exc.value.code == 2


def test_specialized_replay_rejects_dynamic_provider_fallback():
    stage = "audio_events"
    expected = {stage: "coreml"}
    route = {
        "device": "coreml",
        "provider": "CoreMLExecutionProvider",
        "assigned_compute_nodes": 2,
    }
    with pytest.raises(RuntimeError):
        qualify.check_placement(stage, route, expected, specialize=True)
    qualify.check_placement(
        stage, {**route, "coreml_specialized": True}, expected, specialize=True
    )


def test_partition_benchmark_checks_warmups_and_both_orders(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    spec = importlib.util.spec_from_file_location(
        "benchmark_coreml_partitions",
        SCRIPTS / "benchmark_coreml_partitions.py",
    )
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    prefix = "notsosafety-text-small"
    directory = tmp_path / "onnx"
    directory.mkdir()
    cuts = Rules("standard").describe_thresholds()["prompt"]
    labels = list(dict.fromkeys([*cuts, "text/subject/minor"]))
    target = labels.index("text/sexual/explicit")
    (directory / (prefix + ".json")).write_text(json.dumps({"labels": labels}))
    assets = SimpleNamespace(
        resolve=lambda _: tmp_path,
        models={"text": {"files": {f"onnx/{prefix}.int8.onnx": {"sha256": "0" * 64}}}},
    )
    monkeypatch.setattr(bench, "Artifacts", lambda *a, **kw: assets)
    monkeypatch.setattr(bench, "profile_host", dict)
    monkeypatch.setattr(
        bench,
        "messages",
        lambda *a: [(np.ones(32, dtype=np.int64), ("prompt", "private sample"))] * 21,
    )
    calls = []
    ref = np.zeros((1, len(labels)))
    ref[0, target] = cuts[labels[target]]

    def cpu(*args):
        calls.append("cpu")
        return [ref]

    def run(*args):
        calls.append("gpu")
        scores = ref.copy()
        if calls.count("gpu") == 2:
            scores[0, target] -= 0.009
        return [scores], 3

    monkeypatch.setattr(bench, "_open", lambda *a: (SimpleNamespace(run=cpu), 0))
    monkeypatch.setattr(
        bench,
        "Partition",
        lambda *a: SimpleNamespace(count=3, run=run, close=lambda: None),
    )
    args = SimpleNamespace(
        partition="text-small-mlp-int8-v1",
        text_eval=[],
        cache_dir=tmp_path,
        skip=0,
        threads=4,
        warmups=1,
        max_batches=21,
    )
    report = bench.measure(args)
    route = report["routes"][0]
    assert route["timed_batches"] == 21 and route["checks_per_policy"] == 23
    assert calls[:8] == ["cpu", "gpu", "cpu", "gpu", "cpu", "gpu", "gpu", "cpu"]
    assert route["default_cpu_max_abs_diff"] == pytest.approx(0.009)
    assert report["checks"]["within_tolerance"]
    assert (
        not report["checks"]["unchanged_findings"]
        and not report["checks"]["unchanged_decisions"]
    )
    assert not route["qualified"] and "private sample" not in json.dumps(report)
    with pytest.raises(ValueError, match="Invalid model output"):
        bench.compare(
            ref, np.full_like(ref, np.nan), labels, [("prompt", "test")], [], {}
        )
    with pytest.raises(ValueError, match="Unexpected input shape"):
        list(bench.batches([(np.ones(31), None)], (1, 32)))


def test_multiple_coreml_shapes_are_recorded_separately_and_never_promoted(monkeypatch):
    pytest.importorskip("numpy")
    spec = importlib.util.spec_from_file_location(
        "benchmark_coreml_partitions",
        SCRIPTS / "benchmark_coreml_partitions.py",
    )
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    name = "vision-nano-pipeline-v1"
    assert bench._shape(name) == (8, 3, 256, 256)
    assert bench._shape("vision-large-int8-v1") == (1, 3, 384, 384)
    with pytest.raises(ValueError):
        bench._shape("vision-large-int8-v1", batch=2)
    assert bench._shape("text-small-mlp-int8-v2", tokens=16) == (1, 16)
    with pytest.raises(ValueError):
        bench._shape(name, batch=3)
    with pytest.raises(ValueError):
        bench._shape(name, tokens=32)
    with pytest.raises(ValueError):
        bench._shape("text-small-mlp-int8-v2", tokens=14)
    monkeypatch.setattr(bench, "profile_host", dict)

    def replay(args):
        return {
            "host": {},
            "routes": [{"qualified": False, "shape": args.batch_size}],
            "checks": {"faster": args.batch_size > 1, "within_tolerance": True},
        }

    monkeypatch.setattr(bench, "measure", replay)
    result = bench.measure_shapes(SimpleNamespace(partition=name))
    assert [r["shape"] for r in result["routes"]] == [1, 2, 4, 8]
    assert list(result["checks"].values()) == [False, True, True, True]
    assert all(not r["qualified"] for r in result["routes"])


def test_request_replay_refuses_failed_or_ambiguous_shape(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "benchmark_coreml_requests",
        SCRIPTS / "benchmark_coreml_requests.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "profile_host", lambda: {"runtime": "test"})
    monkeypatch.setattr(
        module, "_profiles", lambda profile, *args: (profile["routes"], None)
    )
    shape = [1, 3, 384, 384]
    row = {
        "qualified": False,
        "stage": "vision",
        "shape": shape,
        "threads": 4,
        "coreml_partition": "vision-large-int8-v1",
        "file": "notsosafety-vision-large.int8.onnx",
    }
    profile = {
        "version": 2,
        "host": module.profile_host(),
        "routes": [row],
        "max_score_drift": 0.004,
        "checks": {"faster_median": True},
    }
    candidate, sizes = module.candidate(profile, shape)
    assert sizes["vision"] == "large"
    assert candidate["routes"][0]["qualified"] and not row["qualified"]
    assert candidate["max_score_drift"] == 0.004
    with pytest.raises(ValueError):
        module.candidate({**profile, "routes": [row, row]}, shape)
    with pytest.raises(ValueError):
        module.candidate({**profile, "checks": {"faster_median": False}}, shape)
    with pytest.raises(ValueError):
        module.candidate({**profile, "host": {"runtime": "stale"}}, shape)


@pytest.fixture
def linux_image():
    import runpy

    return runpy.run_path(
        str(SCRIPTS / "verify_linux_image.py")
    )


def test_linux_image_requires_complete_cpu_comparisons(linux_image):
    result = dict.fromkeys(
        (
            "decision_changes",
            "coverage_changes",
            "source_changes",
            "label_changes",
            "frame_changes",
            "frame_pixel_changes",
            "finding_changes",
            "incomplete",
        ),
        0,
    )
    result["comparisons"] = 16
    validate = linux_image["validate"]
    validate(result, 0, 16)
    for changed in (
        {"comparisons": 0},
        {"decision_changes": 1},
        {"frame_pixel_changes": 1},
        {"incomplete": 1},
    ):
        with pytest.raises(ValueError):
            validate({**result, **changed}, 0, 16)
    with pytest.raises(ValueError):
        validate(result, 0.00001, 16)
    with pytest.raises(ValueError):
        validate({"comparisons": 16}, 0, 16)
    validate(result, 0.01, 16, tolerance=0.01)
    for drift in (0.0101, float("nan")):
        with pytest.raises(ValueError):
            validate(result, drift, 16, tolerance=0.01)
    with pytest.raises(ValueError):
        validate({**result, "ocr_changes": 1}, 0, 16, tolerance=0.01)


def test_linux_image_incomplete_diagnostics_omit_content(linux_image):
    scan = SimpleNamespace(
        decision="review",
        errors=[
            {"stage": "ocr", "reason": "ocr_extraction_failed", "frame": 1, "text": "private"},
            {"stage": "audio_events", "reason": "/private/path", "frame": "private"},
        ],
    )
    with pytest.raises(RuntimeError) as error:
        linux_image["check_complete"](scan, "large", "auto", "video", "standard")
    message = str(error.value)
    assert "bundle=large device=auto case=video policy=standard" in message
    assert "private" not in message
    assert json.loads(message.split("errors=")[1]) == [
        {"stage": "ocr", "reason": "ocr_extraction_failed", "frame": 1},
        {"stage": "audio_events", "reason": "unknown"},
    ]
    scan.errors = []
    scan.decision = "incomplete"
    with pytest.raises(RuntimeError, match="Incomplete scan"):
        linux_image["check_complete"](scan, "small", "cuda", "audio", "relaxed")


def test_linux_no_gpu_probe_requires_device_rejection(linux_image, monkeypatch):
    from contextlib import nullcontext

    result = SimpleNamespace(
        decision="incomplete", errors=[{"stage": "text", "reason": "artifact_unavailable"}]
    )
    scanner = SimpleNamespace(scan=lambda **kw: result)
    monkeypatch.setattr(linux_image["Scanner"], "from_pretrained", lambda *a, **kw: nullcontext(scanner))
    with pytest.raises(RuntimeError, match="artifact_unavailable"):
        linux_image["no_gpu"](None)
    result.decision, result.errors = "clear", []
    with pytest.raises(RuntimeError, match="Expected a device error"):
        linux_image["no_gpu"](None)

    def reject(**kw):
        raise linux_image["DeviceError"]("CUDA unavailable")

    scanner.scan = reject
    assert linux_image["no_gpu"](None)


def test_linux_image_requires_six_cuda_placements(linux_image, monkeypatch):
    from contextlib import nullcontext

    routes = {
        stage: {"device": "cuda", "provider": "CUDAExecutionProvider", "assigned_compute_nodes": 7}
        for stage in qualify._STAGES
    }
    scan = SimpleNamespace(
        decision="clear", errors=[], settings=SimpleNamespace(devices=routes), flagged_frames=[1, 2]
    )
    outcomes = dict.fromkeys(("relaxed", "standard", "strict", "frame-check"), scan)
    page = SimpleNamespace(ocr_text="OK", ocr_boxes=[SimpleNamespace(text="OK", bbox=[0, 1])])
    engine = SimpleNamespace(extract=lambda *args, **kwargs: page)
    scanner = SimpleNamespace(media=SimpleNamespace(_engine=engine))

    def create(bundle, **options):
        assert options["device"] == "cuda" and options["local_files_only"]
        return nullcontext(scanner)

    monkeypatch.setattr(linux_image["Scanner"], "from_pretrained", create)
    helpers = {**vars(qualify), "mixed_batch": lambda *_: ([("video", outcomes, 0)], 0)}

    def profile():
        return linux_image["profile"](
            SimpleNamespace(cache_dir=None, threads=2), helpers, "nano", {"video": ()}, [1], "cuda"
        )

    _, placement, _ = profile()
    assert placement == routes
    routes["vision"]["assigned_compute_nodes"] = 0
    with pytest.raises(RuntimeError, match="vision"):
        profile()
    routes["vision"] = {"device": "cpu", "provider": "CPUExecutionProvider"}
    with pytest.raises(RuntimeError, match="vision"):
        profile()
    del routes["vision"]
    with pytest.raises(RuntimeError, match="Missing placement.*vision"):
        profile()
