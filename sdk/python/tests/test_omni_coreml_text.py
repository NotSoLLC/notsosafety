"""Pinned Text graph partition, CPU reconstruction and optional live Core ML routing."""

from __future__ import annotations

import os

import pytest

from notsosafety.omni import coreml_text
from notsosafety.omni.artifacts import MANIFEST
from notsosafety.omni.devices import PROVIDERS, profile_host

_FILE = "notsosafety-text-small.int8.onnx"
_PIN = MANIFEST["models"]["text-small"]["files"]["onnx/" + _FILE]


@pytest.mark.parametrize("heads,width", [(6, 8), (6, 32), (12, 65)])
def test_joined_rotation_preserves_separate_queries_keys_and_values(heads, width):
    np = pytest.importorskip("numpy")
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    helper = onnx.helper
    layer = "/model/backbone/layers.0/attn/"
    root = "/model/backbone/"
    wqkv = layer + "Wqkv/MatMul_output_0"
    cosine = root + "rotary_emb/Cast_1_output_0"
    sine = root + "rotary_emb/Cast_2_output_0"
    groups = [layer + suffix + "_output_0" for suffix in ("Cast_8", "Cast_9", "Transpose_2")]
    rng = np.random.default_rng(129)
    feeds = {
        wqkv: rng.normal(size=(1, width, 3 * heads * 64)).astype(np.float32),
        cosine: rng.normal(size=(1, width, 64)).astype(np.float32),
        sine: rng.normal(size=(1, width, 64)).astype(np.float32),
        "logits": rng.normal(size=(1, heads, width, width)).astype(np.float32),
    }
    outputs = [*groups, layer + "Add_2_output_0"]
    graph = helper.make_graph(
        [
            *(helper.make_node("Identity", [wqkv], [name]) for name in groups),
            helper.make_node("Add", ["logits", root + "Where_3_output_0"], [outputs[-1]]),
        ],
        "rotation",
        [helper.make_tensor_value_info(k, onnx.TensorProto.FLOAT, v.shape) for k, v in feeds.items()],
        [
            helper.make_tensor_value_info(
                k, onnx.TensorProto.FLOAT, [1, heads, width, width if k == outputs[-1] else 64]
            )
            for k in outputs
        ],
    )
    coreml_text._joint_attention(graph, (1, width), heads=heads, layers=1)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    onnx.checker.check_model(model)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    cpu = ort.InferenceSession(model.SerializeToString(), opts, providers=[PROVIDERS["cpu"]])
    observed = cpu.run(None, feeds)
    q, k, v = feeds[wqkv].reshape(1, width, 3, heads, 64).transpose(2, 0, 3, 1, 4)
    for original, result in zip((q, k), observed[:2], strict=True):
        rotated = np.concatenate((-original[..., 32:], original[..., :32]), axis=-1)
        np.testing.assert_array_equal(result, original * feeds[cosine] + rotated * feeds[sine])
    np.testing.assert_array_equal(observed[2], v)
    np.testing.assert_array_equal(observed[3], feeds["logits"])


def test_joined_rotation_rejects_masked_lengths_and_unexpected_graphs():
    onnx = pytest.importorskip("onnx")
    with pytest.raises(ValueError, match="unpadded"):
        coreml_text._joint_attention(onnx.GraphProto(), (1, 66), heads=12, layers=1)
    with pytest.raises(ValueError, match="layout"):
        coreml_text._joint_attention(onnx.GraphProto(), (1, 8), heads=6, layers=1)


@pytest.mark.parametrize(
    "size,partition,length",
    [("small", "text-small-mlp-int8-v3", 32), ("base", "text-base-blocks-int8-v2", 65)],
)
def test_joint_partitions_require_fixed_cpu_evidence(size, partition, length):
    from notsosafety.omni.coreml_partitions import supports

    row = {
        "coreml_partition": partition,
        "shape": [1, length],
        "device": "coreml",
        "stage": "text",
        "file": f"notsosafety-text-{size}.int8.onnx",
        "gpu_ms": 5,
        "gpu_p95_ms": 6,
    }
    assert not supports(row)
    row["fixed_cpu"] = {
        "median_ms": 6,
        "p95_ms": 7,
        "default_cpu_max_abs_diff": 0.0,
        "policies": {
            key: {"decision_changes": 0, "finding_changes": 0} for key in ("relaxed", "standard", "strict")
        },
    }
    assert supports(row)
    assert not supports({**row, "shape": [1, length + 1]})
    row["fixed_cpu"]["median_ms"] = 4
    assert not supports(row)


@pytest.mark.parametrize("shape", [(1, 31), (1, 33), (8, 32), (True, 32), (1, 32.0), (1,), None])
def test_partition_refuses_other_shapes_before_loading_weights(tmp_path, shape):
    with pytest.raises(ValueError, match="32-token"):
        coreml_text.split(tmp_path / _FILE, shape)


def test_partition_verifies_input_before_parsing(tmp_path, monkeypatch):
    data = b"unrecognized model"
    path = tmp_path / _FILE
    path.write_bytes(data)
    with pytest.raises(ValueError, match="pinned"):
        coreml_text.split(path, (1, 32))
    monkeypatch.setitem(_PIN, "size", len(data))
    with pytest.raises(ValueError, match="digest"):
        coreml_text.split(path, (1, 32))
    wrong = tmp_path / "different.onnx"
    wrong.write_bytes(data)
    with pytest.raises(ValueError, match="pinned"):
        coreml_text.split(wrong, (1, 32))


def test_lowering_preserves_per_token_block_rounding():
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    np = pytest.importorskip("numpy")
    h = onnx.helper
    # Two blocks with different dynamic ranges, including a zero block.
    x = np.zeros((1, 2, 256), dtype=np.float32)
    x[0, 0, :5] = [127, -0.5, 1.5, 2.5, -3.5]
    x[0, 1, :4] = [254, -0.5, 3, -6]
    x[0, 1, 128:132] = [-63.5, 0.25, 0.75, 1.25]
    w = np.full((2, 2, 128), 128, dtype=np.uint8)
    w[:, :, 1:5] = [[129, 130, 131, 132], [127, 126, 125, 124]]
    scales = np.array([[1, 0.5], [-0.25, 2]], dtype=np.float32)
    values = {k: onnx.numpy_helper.from_array(a, k) for k, a in (("w", w), ("s", scales))}
    node = h.make_node(
        "MatMulNBits",
        ["x", "w", "s"],
        ["y"],
        name="linear",
        K=256,
        N=2,
        bits=8,
        block_size=128,
        accuracy_level=4,
    )
    nodes = coreml_text._projection(node, values, (1, 2))
    graph = h.make_graph(
        nodes,
        "rounding",
        [h.make_tensor_value_info("x", onnx.TensorProto.FLOAT, list(x.shape))],
        [h.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 2, 2])],
        [v for k, v in values.items() if k not in ("s", "w")],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=9)
    session = ort.InferenceSession(model.SerializeToString(), providers=[PROVIDERS["cpu"]])
    actual = session.run(None, {"x": x})[0]
    blocks = x.reshape(2, 2, 128)
    steps = np.maximum(np.max(np.abs(blocks), axis=2, keepdims=True) / 127, 1e-30)
    quantized = np.rint(blocks / steps) * steps
    weights = (w.astype(np.float32) - 128) * scales[:, :, None]
    expected = quantized.reshape(1, 2, 256) @ weights.reshape(2, 256).T
    assert not np.array_equal(expected, x @ weights.reshape(2, 256).T)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.skipif(os.environ.get("NOTSOSAFETY_TEST_DEVICE") != "coreml", reason="Requires Apple silicon")
def test_live_text_partition_is_exact_shape_only():
    """Use the real scanner on both sides of the 32-token boundary, then reuse it."""
    pytest.importorskip("onnx")
    from notsosafety import Checks, Scanner

    # This fixture exercises routing. It never activates a profile for other users.
    route = {
        "qualified": True,
        "stage": "text",
        "file": _FILE,
        "sha256": _PIN["sha256"],
        "shape": [1, 32],
        "threads": 4,
        "device": "coreml",
        "coreml_partition": "text-small-mlp-int8-v1",
        "assigned_compute_nodes": 3,
        "timed_batches": 143,
        "cpu_ms": 7.028,
        "gpu_ms": 6.928,
        "cpu_p95_ms": 7.525,
        "gpu_p95_ms": 7.381,
        "default_cpu_max_abs_diff": 0.000022,
        "decision_changes": 0,
        "finding_changes": 0,
    }
    profile = {"version": 2, "host": profile_host(), "routes": [route]}
    options = {
        "checks": Checks.only("text"),
        "threads": 4,
        "local_files_only": True,
        "cache_dir": os.environ.get("NOTSOSAFETY_TEST_CACHE"),
    }
    # The pinned tokenizer adds start and end markers to these one-token words.
    messages = [" ".join([word] * n) for word, n in (("sun", 29), ("hello", 30), ("tree", 31), ("cat", 30))]
    with Scanner.from_pretrained("small", device="cpu", **options) as cpu:
        expected = [cpu.scan(text=message) for message in messages]
    with Scanner.from_pretrained("small", device="auto", device_profile=profile, **options) as scanner:
        for i, (message, reference) in enumerate(zip(messages, expected, strict=True)):
            actual = scanner.scan(text=message)
            assert not actual.errors and not reference.errors
            route = actual.settings.devices["text"]
            if i in (1, 3):
                assert route["coreml_partition"] == "text-small-mlp-int8-v1"
                assert route["prefix_provider"] == PROVIDERS["cpu"]
                assert route["provider"] == PROVIDERS["coreml"]
                assert route["assigned_compute_nodes"] >= 3
            else:
                assert route["provider"] == PROVIDERS["cpu"]
                assert "coreml_partition" not in route
            assert actual.scores_worst and actual.scores_worst == pytest.approx(
                reference.scores_worst, rel=0, abs=0.01 if i in (1, 3) else 0
            )
            assert actual.decision == reference.decision
            assert [(f.label, f.action, f.source) for f in actual.flagged] == [
                (f.label, f.action, f.source) for f in reference.flagged
            ]


@pytest.mark.parametrize(
    "shape", [(1, 3), (1, 17), (1, 32), (1, 64), (8, 32), (True, 16), (1, 16.0), (1,), None]
)
def test_compact_partition_rejects_unknown_shapes(tmp_path, shape):
    with pytest.raises(ValueError, match="shape"):
        coreml_text.TextPartition(tmp_path / _FILE, shape, 2, {})


def test_compact_partition_rejects_unverified_embedding(tmp_path, monkeypatch):
    data = b"unrecognized model"
    path = tmp_path / _FILE
    path.write_bytes(data)
    shape = min(coreml_text.TEXT_SHAPES)
    shared = {}
    monkeypatch.setitem(_PIN, "size", len(data))
    with pytest.raises(ValueError, match="digest"):
        coreml_text.TextPartition(path, shape, 2, shared)
    assert not shared
    with pytest.raises(TypeError, match="shared Text weights"):
        coreml_text.TextPartition(path, shape, 2, {_PIN["sha256"]: object()})


@pytest.mark.parametrize(
    "builder", [coreml_text.TextPartition, coreml_text.JointTextPartition, coreml_text.JointBaseTextPartition]
)
def test_compact_partition_rejects_padding_and_releases_references(builder):
    from types import SimpleNamespace

    np = pytest.importorskip("numpy")
    route = builder.__new__(builder)
    route.shape = (1, 16)
    route.weights = SimpleNamespace(table=np.zeros((10, 384), dtype=np.float32))
    for i in range(5):
        ids = np.ones(route.shape, dtype=np.int64)
        mask = np.ones_like(ids)
        if i == 0:
            mask[0, -1] = 0
        elif i == 1:
            ids[0, 0] = -1
        elif i == 2:
            ids[0, 0] = 10
        elif i == 3:
            ids = ids[:, :15]
        else:
            mask = mask.astype(np.float32)
        with pytest.raises(ValueError, match="unpadded"):
            route.run(None, {"input_ids": ids, "attention_mask": mask})
    route.close()
    route.close()
    assert route.weights is route.cpu is route.gpu is None
    with pytest.raises(RuntimeError, match="closed"):
        route.run(None, {})


@pytest.mark.skipif(os.environ.get("NOTSOSAFETY_TEST_DEVICE") != "coreml", reason="Requires Apple silicon")
def test_live_compact_routes_reuse_the_embedding_and_release_it(monkeypatch):
    import weakref

    pytest.importorskip("onnx")
    from notsosafety import Checks, Scanner

    # Measured shapes and timings are local routing fixtures only.
    routes = [
        {
            "qualified": True,
            "stage": "text",
            "file": _FILE,
            "sha256": _PIN["sha256"],
            "shape": [1, width],
            "threads": 2,
            "device": "coreml",
            "coreml_partition": "text-small-mlp-int8-v2",
            "assigned_compute_nodes": 3,
            "timed_batches": count,
            "cpu_ms": normal,
            "gpu_ms": hybrid,
            "cpu_p95_ms": normal_p95,
            "gpu_p95_ms": hybrid_p95,
            "default_cpu_max_abs_diff": 0.00005,
            "decision_changes": 0,
            "finding_changes": 0,
        }
        for width, count, normal, hybrid, normal_p95, hybrid_p95 in (
            (16, 90, 6.021, 5.980, 6.754, 6.561),
            (24, 90, 8.448, 7.768, 8.858, 8.469),
        )
    ]
    profile = {"version": 2, "host": profile_host(), "routes": routes}
    refs = []

    class ObservedPartition(coreml_text.TextPartition):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            assert not self.weights.table.flags.writeable
            refs.append(weakref.ref(self.weights))

    monkeypatch.setattr(coreml_text, "TextPartition", ObservedPartition)
    options = {
        "checks": Checks.only("text"),
        "threads": 2,
        "local_files_only": True,
        "cache_dir": os.environ.get("NOTSOSAFETY_TEST_CACHE"),
    }
    lengths = (15, 16, 17, 23, 24, 25, 16)
    words = ("sun", "cat", "tree", "hello", "blue", "sun", "blue")
    messages = [" ".join([w] * (n - 2)) for w, n in zip(words, lengths, strict=True)]
    with Scanner.from_pretrained("small", device="cpu", **options) as cpu:
        expected = [cpu.scan(text=x) for x in messages]
    with Scanner.from_pretrained("small", device="auto", device_profile=profile, **options) as scanner:
        for length, text, reference in zip(lengths, messages, expected, strict=True):
            result = scanner.scan(text=text)
            assert not result.errors and not reference.errors
            routed = length in (16, 24)
            entry = result.settings.devices["text"]
            assert entry["provider"] == PROVIDERS["coreml" if routed else "cpu"]
            assert entry.get("coreml_partition") == ("text-small-mlp-int8-v2" if routed else None)
            assert result.decision == reference.decision
            assert result.scores_worst == pytest.approx(
                reference.scores_worst, rel=0, abs=0.01 if routed else 0
            )
        assert len(refs) == 2 and refs[0]() is refs[1]() and refs[0]() is not None
    assert refs[0]() is None


def test_embedding_sharing_is_per_scanner_and_never_caches_predictions(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from notsosafety.omni import devices

    np = pytest.importorskip("numpy")
    loads = []
    executions = []

    class Weights:
        def __init__(self, path):
            loads.append(path)
            self.input_name = "vectors"
            self.graph = b"example"
            self.table = np.arange(12, dtype=np.float32).reshape(4, 3)
            self.table.flags.writeable = False

    def fake_open(stage, model, threads, device):
        def run(outputs, inputs):
            executions.append(device)
            return [next(iter(inputs.values()))]

        return SimpleNamespace(run=run), 3

    monkeypatch.setattr(coreml_text, "_TextWeights", Weights)
    monkeypatch.setattr(coreml_text, "_graphs", lambda *args, **kwargs: (b"cpu", b"coreml"))
    monkeypatch.setitem(sys.modules, "onnx", SimpleNamespace(load_from_string=lambda value: value))
    monkeypatch.setattr(devices, "_open", fake_open)
    path = tmp_path / _FILE
    a, b = sorted(coreml_text.TEXT_SHAPES)[:2]
    shared = {}
    first = coreml_text.TextPartition(path, a, 2, shared)
    second = coreml_text.TextPartition(path, b, 2, shared)
    separate = coreml_text.TextPartition(path, a, 2, {})
    assert loads == [path, path]
    assert first.weights is second.weights and separate.weights is not second.weights
    assert not np.shares_memory(first.weights.table, separate.weights.table)
    first.close()
    separate.close()
    for index in (1, 2, 1):
        ids = np.full(b, index, dtype=np.int64)
        result = second.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0]
        np.testing.assert_array_equal(result, second.weights.table[ids])
    assert executions == ["cpu", "coreml"] * 3
    second.close()


@pytest.mark.parametrize("shape", [(1, 48), (1, 63), (2, 64), (True, 64), (1, 64.0), None, (8, 8)])
def test_base_partition_requires_a_reviewed_shape(tmp_path, shape):
    with pytest.raises(ValueError, match="shape"):
        coreml_text.BaseTextPartition(tmp_path / "notsosafety-text-base.int8.onnx", shape, 2, {})


def test_base_partition_does_not_accept_small_or_corrupted_weights(tmp_path, monkeypatch):
    shape = min(coreml_text.BASE_TEXT_SHAPES)
    with pytest.raises(ValueError, match="pinned"):
        coreml_text.BaseTextPartition(tmp_path / _FILE, shape, 2, {})
    file = "notsosafety-text-base.int8.onnx"
    pin = MANIFEST["models"]["text-base"]["files"]["onnx/" + file]
    path = tmp_path / file
    path.write_bytes(b"unrecognized")
    monkeypatch.setitem(pin, "size", path.stat().st_size)
    shared = {}
    with pytest.raises(ValueError, match="digest"):
        coreml_text.BaseTextPartition(path, shape, 2, shared)
    assert not shared


@pytest.mark.skipif(os.environ.get("NOTSOSAFETY_TEST_DEVICE") != "coreml", reason="Requires Apple silicon")
@pytest.mark.parametrize("partition", ["text-base-blocks-int8-v1", "text-base-blocks-int8-v2"])
def test_live_base_text_unpadded_partition(partition):
    """Check the actual graph, including offload of both complete final blocks."""
    from contextlib import closing

    from notsosafety.omni.artifacts import Artifacts, resolve_sizes
    from notsosafety.omni.coreml_partitions import Partition
    from notsosafety.omni.devices import _assignments, _open

    np = pytest.importorskip("numpy")
    pytest.importorskip("onnx")
    Tokenizer = pytest.importorskip("tokenizers").Tokenizer
    root = (
        Artifacts(os.environ.get("NOTSOSAFETY_TEST_CACHE"), True, sizes=resolve_sizes(text="base")).resolve(
            "text"
        )
        / "onnx"
    )
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    shape = (1, 64)
    messages = [" ".join([word] * (shape[1] - 2)) for word in ("tree", "cat", "blue")]
    feeds = []
    for text in messages:
        ids = np.asarray([tokenizer.encode(text).ids], dtype=np.int64)
        assert ids.shape == shape
        feeds.append({"input_ids": ids, "attention_mask": np.ones_like(ids)})
    path = root / "notsosafety-text-base.int8.onnx"
    cpu, _ = _open("text", path, 2, "cpu")
    reference = [cpu.run(["probs"], feed)[0] for feed in feeds]
    del cpu
    with closing(Partition(partition, path, shape, 2)) as candidate:
        assert candidate.count == 13
        assigned = _assignments(candidate.pipeline.gpu, PROVIDERS["coreml"])
        assert assigned["MatMul"] == 12 and assigned["Gemm"] == 1
        assert not _assignments(candidate.pipeline.gpu, PROVIDERS["cpu"])
        for feed, expected in zip(feeds, reference, strict=True):
            outputs, count = candidate.run(["probs"], feed)
            assert count == 13
            np.testing.assert_allclose(outputs[0], expected, rtol=0, atol=0.01)
        feeds[0]["attention_mask"][0, -1] = 0
        with pytest.raises(ValueError, match="unpadded"):
            candidate.run(["probs"], feeds[0])
