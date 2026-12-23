"""Bound the Large Vision partition to one tile and verify the real provider."""

from __future__ import annotations

import io
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from notsosafety.omni import coreml_large
from notsosafety.omni.artifacts import MANIFEST
from notsosafety.omni.coreml_partitions import PARTITIONS, Partition

_FILE = "notsosafety-vision-large.int8.onnx"
_ROUTE = "vision-large-int8-v1"
_SHAPE = (1, 3, 384, 384)
_PIN = MANIFEST["models"]["vision-large"]["files"]["onnx/" + _FILE]


@pytest.mark.parametrize(
    "shape",
    [
        None,
        (),
        (1,),
        [1, 3, 384, 384],
        (0, 3, 384, 384),
        (2, 3, 384, 384),
        (8, 3, 384, 384),
        (1, 3, 256, 256),
        (1, 384, 384, 3),
        (True, 3, 384, 384),
        (1, 3, 384.0, 384),
    ],
)
def test_large_rejects_other_inputs_before_model_io(tmp_path, shape):
    with pytest.raises(ValueError, match="384"):
        coreml_large.split(tmp_path / _FILE, shape)


def test_large_requires_the_exact_pinned_graph(tmp_path, monkeypatch):
    path = tmp_path / _FILE
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="pinned"):
        coreml_large.split(path, _SHAPE)
    with pytest.raises(ValueError, match="pinned"):
        coreml_large.split(tmp_path / "other.onnx", _SHAPE)
    monkeypatch.setitem(_PIN, "size", 3)
    with pytest.raises(ValueError, match="digest"):
        coreml_large.split(path, _SHAPE)


@pytest.mark.parametrize("channels", [1152, 4304])
def test_weight_projection_ignores_unoccupied_tail(channels):
    np = pytest.importorskip("numpy")
    onnx = pytest.importorskip("onnx")
    groups = (channels + 127) // 128
    codes = (np.arange(2 * groups * 128) % 256).astype(np.uint8).reshape(2, groups, 128)
    factors = np.linspace(-0.25, 0.25, 2 * groups, dtype=np.float32).reshape(2, groups)
    node = onnx.helper.make_node(
        "MatMulNBits",
        ["x", "weight", "scale"],
        ["result"],
        K=channels,
        N=2,
        bits=8,
        block_size=128,
        accuracy_level=4,
        domain="com.microsoft",
    )
    tensors = {"weight": onnx.numpy_helper.from_array(codes), "scale": onnx.numpy_helper.from_array(factors)}
    actual, k = coreml_large._matrix(node, tensors)
    assert actual.shape == (groups * 128, 2) and k == channels
    expected = (codes.reshape(2, -1)[:, :channels].astype(np.float32) - 128) * np.repeat(
        factors, 128, axis=1
    )[:, :channels]
    np.testing.assert_array_equal(actual[:channels], expected.T)
    np.testing.assert_array_equal(actual[channels:], 0)
    tensors["scale"] = onnx.numpy_helper.from_array(factors[:, :-1])
    with pytest.raises(ValueError, match="dimensions"):
        coreml_large._matrix(node, tensors)


def test_large_registers_only_a_single_fixed_suffix(tmp_path, monkeypatch):
    from notsosafety.omni import devices

    assert PARTITIONS[_ROUTE] == ("vision", _FILE, {_SHAPE})
    path = tmp_path / _FILE
    calls = []
    monkeypatch.setattr(coreml_large, "split", lambda p, s: (b"head", b"tail"))

    def fake_open(stage, source, threads, device, *, dimensions=None):
        calls.append((stage, source, threads, device, dimensions))
        return SimpleNamespace(get_inputs=list, get_outputs=list), 31

    monkeypatch.setattr(devices, "_open", fake_open)
    with pytest.raises(ValueError):
        Partition(_ROUTE, path, (2, 3, 384, 384), 4)
    candidate = Partition(_ROUTE, path, _SHAPE, 4)
    assert calls == [("vision", b"head", 4, "cpu", None), ("vision", b"tail", 4, "coreml", {"batch": 1})]
    candidate.close()


@pytest.mark.skipif(
    os.getenv("NOTSOSAFETY_TEST_DEVICE") != "coreml", reason="Requires Apple silicon and cached Large graph"
)
def test_large_live_one_tile_and_cpu_fallback(tmp_path):
    pytest.importorskip("onnx")
    from PIL import Image

    from notsosafety import Checks, Scanner
    from notsosafety.omni.devices import profile_host

    if image := os.getenv("NOTSOSAFETY_TEST_VISION_IMAGE"):
        sample = Path(image).read_bytes()
    else:
        stream = io.BytesIO()
        Image.new("RGB", (256, 256), (62, 45, 129)).save(stream, "PNG")
        sample = stream.getvalue()
    opts = {
        "checks": Checks.only("vision"),
        "threads": 4,
        "local_files_only": True,
        "cache_dir": os.getenv("NOTSOSAFETY_TEST_CACHE"),
    }
    # Synthetic dispatch metadata for this test only. No profile is exported.
    row = {
        "stage": "vision",
        "device": "coreml",
        "file": _FILE,
        "sha256": _PIN["sha256"],
        "shape": list(_SHAPE),
        "threads": 4,
        "coreml_partition": _ROUTE,
        "qualified": True,
        "cpu_ms": 100,
        "gpu_ms": 90,
        "cpu_p95_ms": 110,
        "gpu_p95_ms": 95,
        "timed_batches": 32,
        "assigned_compute_nodes": 31,
        "default_cpu_max_abs_diff": 0.005,
        "decision_changes": 0,
        "finding_changes": 0,
    }
    profile = {"version": 2, "host": profile_host(), "routes": [row]}
    with Scanner.from_pretrained("large", device="cpu", **opts) as cpu:
        refs = {n: cpu.scan_batch([sample] * n) for n in (1, 2)}
    with Scanner.from_pretrained(
        "large", device="auto", device_profile=profile, coreml_cache_dir=tmp_path, **opts
    ) as scanner:
        scanner.warmup()
        (planned,) = scanner.plan()["devices"]["vision"]["prepared_partitions"]
        assert planned["coreml_cache"] == "created"
        for n in (1, 2, 1):
            for observed, reference in zip(scanner.scan_batch([sample] * n), refs[n], strict=True):
                assert not observed.errors and not reference.errors
                placement = observed.settings.devices["vision"]
                if n == 1:
                    assert placement["coreml_partition"] == _ROUTE
                    assert placement["prefix_provider"] == "CPUExecutionProvider"
                    assert placement["assigned_compute_nodes"] > 0
                else:
                    assert placement["device"] == "cpu" and "coreml_partition" not in placement
                assert observed.scores_worst and observed.scores_worst == pytest.approx(
                    reference.scores_worst, abs=0.01 if n == 1 else 0, rel=0
                )
                assert observed.decision == reference.decision
                assert [(f.label, f.action) for f in observed.flagged] == [
                    (f.label, f.action) for f in reference.flagged
                ]
