"""Exercise the Nano partition contract offline, without requiring Apple hardware."""

from threading import Event, current_thread
from types import SimpleNamespace

import numpy as np
import pytest

from notsosafety.omni.artifacts import MANIFEST
from notsosafety.omni.coreml_nano import Pipeline, split

_FILE = "notsosafety-vision-nano.int8.onnx"


def _batch(count=8):
    tiles = np.arange(count, dtype=np.float32).reshape(count, 1, 1, 1)
    return {"pixels": np.broadcast_to(tiles, (count, 3, 256, 256))}


@pytest.mark.parametrize("batch", [2, 4, 8])
def test_pipeline_overlaps_groups_without_reordering_outputs(batch):
    started, second = Event(), Event()

    def prefix(names, inputs):
        assert names is None
        values = inputs["pixels"][:, 0, 0, 0]
        assert len(values) == batch // 2
        if values[0] == batch // 2:
            assert started.wait(5)
            second.set()
        return [values * 10]

    def suffix(names, inputs):
        assert names == ["probs", "aux"]
        values = inputs["pixels"][:, 0, 0, 0]
        if values[0] == 0:
            started.set()
            assert second.wait(5)
        return [inputs["features"] + values, values + 1]

    runner = Pipeline(SimpleNamespace(run=prefix), SimpleNamespace(run=suffix), "features", batch=batch)
    try:
        probs, aux = runner.run(["probs", "aux"], _batch(batch))
        np.testing.assert_array_equal(probs, np.arange(batch) * 11)
        np.testing.assert_array_equal(aux, np.arange(batch) + 1)
    finally:
        runner.close()


@pytest.mark.parametrize("failure", ["prefix", "worker", "suffix"])
def test_native_failures_drain_worker_and_close(failure):
    first_done = Event()
    workers = []

    def prefix(names, inputs):
        second = inputs["pixels"][0, 0, 0, 0] == 4
        if second and failure == "prefix":
            raise ArithmeticError("prefix")
        return [second]

    def suffix(names, inputs):
        if not inputs["features"]:
            workers.append(current_thread())
            try:
                if failure == "worker":
                    raise ArithmeticError("worker")
                return [np.zeros(4)]
            finally:
                first_done.set()
        raise ArithmeticError("suffix")

    runner = Pipeline(SimpleNamespace(run=prefix), SimpleNamespace(run=suffix), "features")
    try:
        with pytest.raises(ArithmeticError, match=failure):
            runner.run(None, _batch())
        assert first_done.is_set()
    finally:
        runner.close()
        runner.close()
    assert len(workers) == 1 and not workers[0].is_alive()


@pytest.mark.parametrize("shape", [(4, 3, 256, 256), (8, 3, 384, 384), (8, 256, 256, 3), (9, 3, 256, 256)])
def test_pipeline_rejects_wrong_shape_before_placement(shape):
    runner = Pipeline(None, None, "features")
    try:
        with pytest.raises(ValueError, match="8 Nano"):
            runner.run(None, {"pixels": SimpleNamespace(shape=shape)})
    finally:
        runner.close()


def test_single_tile_uses_one_direct_call_without_a_worker():
    order = []
    caller = current_thread()

    def prefix(names, inputs):
        assert current_thread() is caller
        assert inputs["pixels"].shape == (1, 3, 256, 256)
        order.append("prefix")
        return [np.array([[0.75]], dtype=np.float32)]

    def suffix(names, inputs):
        assert current_thread() is caller
        assert names == ["probs"]
        order.append("suffix")
        return [inputs["features"]]

    runner = Pipeline(SimpleNamespace(run=prefix), SimpleNamespace(run=suffix), "features", batch=1)
    try:
        np.testing.assert_array_equal(runner.run(["probs"], _batch(1))[0], [[0.75]])
        assert order == ["prefix", "suffix"]
    finally:
        runner.close()


@pytest.mark.parametrize("batch", [0, 3, 5, 6, 4.0, 8.0, True, "8", 16])
def test_split_rejects_unmeasured_batches_before_io(tmp_path, batch):
    with pytest.raises(ValueError, match="Unsupported Nano"):
        split(tmp_path / _FILE, batch)
    with pytest.raises(ValueError, match="Unsupported Nano"):
        Pipeline(None, None, None, batch=batch)


def test_split_requires_pinned_bytes_before_loading_onnx(tmp_path):
    with pytest.raises(ValueError, match="pinned"):
        split(tmp_path / "another.onnx", 8)
    source = tmp_path / _FILE
    source.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="pinned"):
        split(source, 8)
    size = MANIFEST["models"]["vision-nano"]["files"][f"onnx/{_FILE}"]["size"]
    with source.open("r+b") as handle:
        handle.truncate(size)
    with pytest.raises(ValueError, match="digest"):
        split(source, 8)


def test_lower_preserves_unsigned_saturation_and_round_to_even():
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from notsosafety.omni.coreml_nano import _lower

    helper = onnx.helper
    data = np.array([-1000, -0.875, -0.625, -0.375, 0, 0.125, 0.375, 0.625, 65, 1000], dtype=np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("QuantizeLinear", ["input", "scale", "offset"], ["quant"]),
            helper.make_node("DequantizeLinear", ["quant", "scale", "offset"], ["out"]),
        ],
        "unsigned-activation",
        [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, data.shape)],
        [helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT, data.shape)],
        [
            onnx.numpy_helper.from_array(np.asarray(0.25, np.float32), "scale"),
            onnx.numpy_helper.from_array(np.asarray(3, np.uint8), "offset"),
        ],
    )

    def run():
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
        onnx.checker.check_model(model)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        session = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])
        return session.run(None, {"input": data})[0]

    expected = run()
    _lower(graph)
    assert [op.op_type for op in graph.node] == ["Div", "Round", "Clip", "Mul"]
    np.testing.assert_array_equal(run(), expected)


@pytest.mark.parametrize("batch", [1, 2, 4, 8])
def test_registered_partition_assigns_exact_suffix_shape(tmp_path, monkeypatch, batch):
    from notsosafety.omni import coreml_nano, devices
    from notsosafety.omni.coreml_partitions import Partition

    opened = []
    calls = []
    path = tmp_path / _FILE

    def fake_split(graph, n):
        assert graph == path and n == batch
        return b"head", b"tail", "feature"

    def fake_open(stage, blob, threads, device, *, dimensions=None):
        assert stage == "vision" and threads == 2
        opened.append((device, blob, dimensions))

        def run(names, feed):
            values = feed["pixels"][:, 0, 0, 0]
            if device == "cpu":
                return [values * 2]
            assert names == ["probs"]
            calls.append(len(values))
            return [feed["feature"] + values]

        return SimpleNamespace(run=run), 7 if device == "coreml" else 0

    monkeypatch.setattr(coreml_nano, "split", fake_split)
    monkeypatch.setattr(devices, "_open", fake_open)
    half = max(1, batch // 2)
    partition = Partition("vision-nano-pipeline-v1", path, (batch, 3, 256, 256), 2)
    try:
        assert opened == [("cpu", b"head", None), ("coreml", b"tail", {"batch": half})]
        values, count = partition.run(["probs"], _batch(batch))
        assert count == 7
        assert calls == [half] * (batch // half)
        np.testing.assert_array_equal(values[0], np.arange(batch) * 3)
    finally:
        partition.close()


@pytest.mark.parametrize("cache", [False, True])
def test_nano_shares_prefix_and_compiled_suffix_across_shapes(tmp_path, monkeypatch, cache):
    from notsosafety.omni import coreml_cache, coreml_nano, devices

    file = tmp_path / _FILE
    split_calls = []
    openings = []
    keys = []

    def fake_split(path, batch):
        assert path == file
        split_calls.append(batch)
        return b"source", b"tail", "feature"

    def fake_open(stage, data, threads, device, *, dimensions=None, cache_dir=None):
        assert stage == "vision" and threads == 2
        openings.append((device, dimensions))
        if device == "coreml":
            assert (cache_dir is not None) == cache
        else:
            assert cache_dir is None

        def run(names, feed):
            if device == "cpu":
                return [feed["pixels"][:, 0, 0, 0]]
            assert len(feed["feature"]) == dimensions["batch"]
            return [feed["feature"] + 1]

        return SimpleNamespace(run=run), 9 if device == "coreml" else 0

    def cached(root, key, build):
        assert root == tmp_path and key not in keys
        keys.append(key)
        return build(tmp_path / key), "created"

    monkeypatch.setattr(coreml_nano, "split", fake_split)
    monkeypatch.setattr(devices, "_open", fake_open)
    monkeypatch.setattr(devices, "profile_host", lambda: {"adapter": "test"})
    monkeypatch.setattr(coreml_cache, "open_cached", cached)
    shared = {}
    sessions = []
    try:
        for batch in (2, 1, 4, 8, 2):
            pipeline, count, status = coreml_nano.prepare(
                file, (batch, 3, 256, 256), 2, shared=shared, cache_dir=tmp_path if cache else None
            )
            sessions.append(pipeline)
            assert count == 9 and status == ("created" if cache else None)
            assert pipeline.prefix is sessions[0].prefix
            np.testing.assert_array_equal(pipeline.run(None, _batch(batch))[0], np.arange(batch) + 1)
            if batch == 1:
                assert pipeline.suffix is sessions[0].suffix
                sessions[0].close()
                np.testing.assert_array_equal(pipeline.run(None, _batch(1))[0], [1])
        assert sessions[-1].suffix is sessions[0].suffix
        assert sessions[-1]._executor is not sessions[0]._executor
        assert split_calls == [2]
        assert openings == [
            ("cpu", None),
            ("coreml", {"batch": 1}),
            ("coreml", {"batch": 2}),
            ("coreml", {"batch": 4}),
        ]
        assert len(keys) == (3 if cache else 0)
    finally:
        for pipeline in sessions:
            pipeline.close()


@pytest.mark.parametrize(
    "shape", [None, (), [1, 3, 256, 256], (True, 3, 256, 256), (3, 3, 256, 256), (2, 3, 384, 384)]
)
def test_nano_prepare_rejects_unknown_shapes_before_loading(tmp_path, shape):
    from notsosafety.omni.coreml_nano import prepare

    with pytest.raises(ValueError, match="Nano"):
        prepare(tmp_path / _FILE, shape, 2)
