"""Guard the Vision model boundary and exercise real opt-in placement."""

import asyncio
import io
import os
from threading import Event, current_thread
from types import SimpleNamespace

import pytest

from notsosafety.omni import coreml_small
from notsosafety.omni.artifacts import MANIFEST
from notsosafety.omni.devices import profile_host

_FILE = "notsosafety-vision-small.int8.onnx"


def _fixed_control():
    return {
        "median_ms": 77,
        "p95_ms": 83,
        "default_cpu_max_abs_diff": 0.0001,
        "policies": {
            key: {"decision_changes": 0, "finding_changes": 0} for key in ("standard", "relaxed", "strict")
        },
    }


def test_stream_requires_successful_fixed_cpu_measurements():
    from notsosafety.omni.coreml_partitions import supports

    row = {
        "device": "coreml",
        "stage": "vision",
        "file": _FILE,
        "shape": [3, 3, 256, 256],
        "coreml_partition": "vision-small-stream-v1",
        "gpu_ms": 70,
        "gpu_p95_ms": 75,
    }
    assert not supports(row)
    row["fixed_cpu"] = control = _fixed_control()
    assert supports(row)
    for field, value in (
        ("median_ms", 70),
        ("p95_ms", 74),
        ("default_cpu_max_abs_diff", 0.0101),
        ("policies", {}),
        ("median_ms", float("nan")),
    ):
        assert not supports({**row, "fixed_cpu": {**control, field: value}})
    control["policies"]["relaxed"]["finding_changes"] = 1
    assert not supports(row)


@pytest.mark.parametrize("shape", [(8, 3, 256, 256), (True, 3, 256, 256), (1, 3, 224, 224), (1,), None])
def test_small_partition_has_a_single_shape(tmp_path, shape):
    with pytest.raises(ValueError, match="tile"):
        coreml_small.split(tmp_path / _FILE, shape)


def test_small_refuses_changed_graph_before_loading(tmp_path, monkeypatch):
    pin = MANIFEST["models"]["vision-small"]["files"]["onnx/" + _FILE]
    monkeypatch.setitem(pin, "size", 3)
    path = tmp_path / _FILE
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="digest"):
        coreml_small.split(path, (1, 3, 256, 256))


@pytest.mark.skipif(os.getenv("NOTSOSAFETY_TEST_DEVICE") != "coreml", reason="Requires Apple silicon")
@pytest.mark.parametrize(
    "bundle,threads,count,partition",
    [
        ("small", 4, 1, "vision-small-int8-v2"),
        *(("nano", 1 if n < 4 else 2, n, "vision-nano-pipeline-v1") for n in (1, 2, 4, 8)),
        *(("small", 4, n, "vision-small-int8-v3") for n in (1, 2, 4, 8)),
        ("small", 4, 5, "vision-small-stream-v1"),
    ],
)
def test_async_partition_matches_cpu_and_does_not_leak_to_other_shapes(bundle, threads, count, partition):
    pytest.importorskip("onnx")
    from PIL import Image

    from notsosafety import AsyncScanner, Checks, Scanner

    filename = f"notsosafety-vision-{bundle}.int8.onnx"
    pin = MANIFEST["models"][f"vision-{bundle}"]["files"]["onnx/" + filename]
    # In-memory test fixture for dispatch, never exported as a profile.
    row = {
        "stage": "vision",
        "device": "coreml",
        "file": filename,
        "sha256": pin["sha256"],
        "shape": [count, 3, 256, 256],
        "threads": threads,
        "coreml_partition": partition,
        "qualified": True,
        "cpu_ms": 80,
        "gpu_ms": 70,
        "cpu_p95_ms": 85,
        "gpu_p95_ms": 75,
        "timed_batches": 32,
        "assigned_compute_nodes": 7,
        "default_cpu_max_abs_diff": 0.009,
        "decision_changes": 0,
        "finding_changes": 0,
    }
    if partition == "vision-small-stream-v1":
        row["fixed_cpu"] = _fixed_control()
    profile = {"version": 2, "host": profile_host(), "routes": [row]}
    opts = {
        "checks": Checks.only("vision"),
        "threads": threads,
        "local_files_only": True,
        "cache_dir": os.environ.get("NOTSOSAFETY_TEST_CACHE"),
    }
    samples = []
    for i in range(8):
        png = io.BytesIO()
        Image.new("RGB", (256, 256), (i * 31, 45, 129)).save(png, "PNG")
        samples.append(png.getvalue())
    with Scanner.from_pretrained(bundle, device="cpu", **opts) as cpu:
        refs = {n: cpu.scan_batch(samples[:n]) for n in (count, 3)}

    async def replay():
        scanner = await AsyncScanner.from_pretrained(bundle, device="auto", device_profile=profile, **opts)
        async with scanner:
            if partition in ("vision-small-int8-v3", "vision-small-stream-v1"):
                await scanner.warmup()
                planned = (await scanner.plan())["devices"]["vision"]["prepared_partitions"]
                assert len(planned) == 1 and planned[0]["assigned_compute_nodes"] > 0
            for n in (count, 3, count):
                results = await scanner.scan_batch(samples[:n])
                for observed, reference in zip(results, refs[n], strict=True):
                    assert not observed.errors and not reference.errors
                    route = observed.settings.devices["vision"]
                    if n == count:
                        assert route["coreml_partition"] == partition
                        assert route["assigned_compute_nodes"] > 0
                        assert route["prefix_provider"] == "CPUExecutionProvider"
                    else:
                        assert route["device"] == "cpu"
                        assert "coreml_partition" not in route
                    assert observed.scores_worst and observed.scores_worst == pytest.approx(
                        reference.scores_worst, rel=0, abs=0.01 if n == count else 0
                    )
                    assert observed.decision == reference.decision
                    assert [(f.label, f.action) for f in observed.flagged] == [
                        (f.label, f.action) for f in reference.flagged
                    ]

    asyncio.run(replay())


def test_packed_shapes_share_dynamic_prefix_but_compile_separate_suffixes(tmp_path, monkeypatch):
    from notsosafety.omni import devices
    from notsosafety.omni.coreml_partitions import Partition

    path = tmp_path / _FILE
    calls = []

    def split(file, shape, *, packed):
        assert file == path and packed
        calls.append(("split", shape[0]))
        return b"cpu", b"suffix"

    def session(stage, source, threads, device, *, dimensions=None):
        assert stage == "vision" and threads == 4
        calls.append((source, dimensions))
        return SimpleNamespace(get_inputs=list, get_outputs=list), 7

    monkeypatch.setattr(coreml_small, "split", split)
    monkeypatch.setattr(devices, "_open", session)
    shared = {}
    a, b = (Partition("vision-small-int8-v3", path, (n, 3, 256, 256), 4, shared=shared) for n in (1, 4))
    assert a.cpu is b.cpu and a.gpu is not b.gpu
    assert calls == [("split", 1), (b"cpu", None), (b"suffix", {"batch": 1}), (b"suffix", {"batch": 4})]
    with pytest.raises(ValueError):
        Partition("vision-small-int8-v3", path, (3, 3, 256, 256), 4, shared=shared)


def test_precomputed_query_and_key_value_preserve_weights():
    np = pytest.importorskip("numpy")
    onnx = pytest.importorskip("onnx")
    weights = np.arange(2304 * 768, dtype=np.float32).reshape((2304, 768))
    values = {"model.backbone.head.attention.in_proj_weight": onnx.numpy_helper.from_array(weights)}
    folded = coreml_small._pack_attention(values)
    assert folded == {"split_with_sizes_split_0", "val_642", "val_644"}
    query, key_value = (onnx.numpy_helper.to_array(values[k]) for k in ("val_642", "val_644"))
    assert query.shape == (1, 768, 768) and key_value.shape == (1, 768, 1536)
    np.testing.assert_array_equal(np.concatenate((query, key_value), axis=2)[0].T, weights)


def _tiles(n):
    np = pytest.importorskip("numpy")
    series = np.arange(n, dtype=np.float32).reshape(n, 1, 1, 1)
    return {"pixels": np.broadcast_to(series, (n, 3, 256, 256))}


def test_all_stream_counts_share_one_compiled_program_and_preserve_order(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    from notsosafety.omni import devices
    from notsosafety.omni.coreml_partitions import PARTITIONS, Partition

    name = "vision-small-stream-v1"
    path = tmp_path / _FILE
    opened = []
    shared = {}
    calls = []

    def split(source, shape, *, packed):
        assert source == path and packed and shape == (1, 3, 256, 256)
        return b"prefix", b"suffix"

    def session(stage, source, threads, device, *, dimensions=None):
        opened.append((source, dimensions))

        def run(names, inputs):
            if device == "cpu":
                assert inputs["pixels"].shape == (1, 3, 256, 256)
                return [inputs["pixels"][:, 0, 0, 0]]
            assert names == ["probs", "other"]
            calls.append(int(inputs["add_20"][0]))
            return [inputs["add_20"] + 1, inputs["add_20"] + 2]

        return SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="pixels" if device == "cpu" else "add_20")],
            get_outputs=lambda: [SimpleNamespace(name="add_20")],
            run=run,
        ), 23

    monkeypatch.setattr(coreml_small, "split", split)
    monkeypatch.setattr(devices, "_open", session)
    assert PARTITIONS[name][2] == {(n, 3, 256, 256) for n in range(1, 9)}
    for n in (5, 2, 3, 4, 1, 6, 7, 8, 3):
        candidate = Partition(name, path, (n, 3, 256, 256), 4, shared=shared)
        try:
            with pytest.raises(ValueError):
                candidate.run(None, _tiles(n + 1))
            calls.clear()
            (a, b), count = candidate.run(["probs", "other"], _tiles(n))
            assert count == 23 and calls == list(range(n))
            np.testing.assert_array_equal(a, np.arange(n) + 1)
            np.testing.assert_array_equal(b, np.arange(n) + 2)
        finally:
            candidate.close()
    assert opened == [(b"prefix", None), (b"suffix", {"batch": 1})]


@pytest.mark.parametrize("error", ["cpu", "coreml", None])
def test_stream_overlaps_one_tile_and_drains_worker_on_failure(error):
    first_started, second_started = Event(), Event()
    workers = set()

    def prefix(names, inputs):
        value = inputs["pixels"][:, 0, 0, 0]
        if value[0] == 1:
            assert first_started.wait(3)
            second_started.set()
            if error == "cpu":
                raise RuntimeError("cpu")
        return [value]

    def suffix(names, inputs):
        workers.add(current_thread())
        first_started.set()
        assert second_started.wait(3)
        if error == "coreml":
            raise RuntimeError("coreml")
        return [inputs["add_20"]]

    program = SimpleNamespace(cpu=SimpleNamespace(run=prefix), gpu=SimpleNamespace(run=suffix))
    stream = coreml_small.TileStream(program, (3, 3, 256, 256))
    try:
        if error:
            with pytest.raises(RuntimeError, match=error):
                stream.run(["probs"], _tiles(3))
        else:
            assert stream.run(["probs"], _tiles(3))[0].tolist() == [0, 1, 2]
        assert len(workers) == 1 and not workers.pop().is_alive()
    finally:
        stream.close()


@pytest.mark.parametrize(
    "shape", [None, (), (True, 3, 256, 256), (0, 3, 256, 256), (9, 3, 256, 256), (2, 3, 384, 384)]
)
def test_stream_rejects_unbounded_or_wrong_shapes(shape):
    with pytest.raises(ValueError):
        coreml_small.TileStream(None, shape)
