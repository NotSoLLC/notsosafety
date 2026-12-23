"""Bounded one-tile Core ML partition for the pinned Large Vision model."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .artifacts import MANIFEST

_FILE = "notsosafety-vision-large.int8.onnx"
_BOUNDARY = "add_48"
_POOLED = {"val_1461_Q8", "val_1475_Q8"}


def _matrix(node, values):
    """Expand symmetric Q8 weights. The final K block may be partially occupied."""
    import numpy as np
    from onnx import numpy_helper

    dims = {a.name: a.i for a in node.attribute}
    if (dims.get("bits"), dims.get("block_size"), dims.get("accuracy_level")) != (8, 128, 4):
        raise ValueError("Unsupported Large Vision projection")
    k, n = dims["K"], dims["N"]
    _, name, scales = node.input
    weights = numpy_helper.to_array(values[name])
    factors = numpy_helper.to_array(values[scales])
    groups = (k + 127) // 128
    if weights.shape != (n, groups, 128) or factors.shape != (n, groups):
        raise ValueError("Unexpected Large Vision weight dimensions")
    dense = weights.astype(np.float32)
    dense -= 128
    dense *= factors[..., None]
    dense = dense.reshape(n, -1)
    dense[:, k:] = 0
    return dense.T, k


def _lower(graph):
    """Pack attention weights and emulate the CPU's 128-value activation rounding."""
    import numpy as np
    from onnx import helper, numpy_helper

    values = {t.name: t for t in graph.initializer}
    attention = numpy_helper.to_array(values["model.backbone.head.attention.in_proj_weight"])
    if attention.shape != (3456, 1152):
        raise ValueError("Unexpected Large Vision attention dimensions")
    for name, weight in zip(("val_1422", "val_1424"), np.split(attention, [1152], axis=0), strict=True):
        values[name] = numpy_helper.from_array(weight.T[None], name)
    folded = {"split_with_sizes_split_0", "val_1422", "val_1424"}
    nodes = []
    rounded = {}

    def const(name, arr):
        values[name] = numpy_helper.from_array(np.asarray(arr), name)
        return name

    axis = const("coreml_axis", [3])
    negate = const("coreml_neg", np.float32(-1))
    epsilon = const("coreml_eps", np.float32(1e-16))
    limit = const("coreml_max", np.float32(127))

    def quantize(source, weight, channels, k):
        def op(kind, *args, **attrs):
            name = f"{weight}_{len(nodes)}"
            nodes.append(helper.make_node(kind, args, [name], name=name, **attrs))
            return name

        length = 1 if weight in _POOLED else 729
        if channels > k:
            # MLP projections consume 4,304 values, so the final 128-wide
            # group has 80 values. Zeroes preserve its absolute peak.
            padding = const(weight + "_pad", np.zeros((1, length, channels - k), dtype=np.float32))
            source = op("Concat", source, padding, axis=2)
        shape = const(weight + "_blocks", [-1, length, channels // 128, 128])
        x = op("Reshape", source, shape)
        peak = op("ReduceMax", op("Max", x, op("Mul", x, negate)), axis)
        scale = op("Div", op("Max", peak, epsilon), limit)
        codes = op("Round", op("Div", x, scale))
        restored = const(weight + "_restored", [-1, length, channels])
        return op("Reshape", op("Mul", codes, scale), restored)

    for node in graph.node:
        if node.output[0] in folded:
            continue
        if node.op_type == "Shape" and node.input[0] == "pixels":
            node.input[0] = _BOUNDARY
        if node.op_type != "MatMulNBits":
            nodes.append(node)
            continue
        source, weight, _ = node.input
        matrix, k = _matrix(node, values)
        dense = const(weight + "_dense", matrix[None])
        if source not in rounded:
            rounded[source] = quantize(source, weight, matrix.shape[0], k)
        nodes.append(
            helper.make_node("MatMul", [rounded[source], dense], node.output, name=node.name + "_dense")
        )
    live = {name for node in nodes for name in node.input}
    del graph.initializer[:]
    graph.initializer.extend(t for name, t in values.items() if name in live)
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.input[0]
    del graph.value_info[:]


def split(path: Path, shape: tuple[int, ...]) -> tuple[bytes, bytes]:
    """Keep the original prefix and delegate the final blocks and pooling head."""
    if not isinstance(shape, tuple) or shape != (1, 3, 384, 384) or any(type(x) is not int for x in shape):
        raise ValueError("Large Vision requires one 384px tile")
    pin = MANIFEST["models"]["vision-large"]["files"][f"onnx/{_FILE}"]
    if path.name != _FILE or path.stat().st_size != pin["size"]:
        raise ValueError("Expected the pinned Large INT8 Vision graph")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin["sha256"]:
        raise ValueError("Invalid Large Vision digest")
    import onnx
    from onnx.utils import Extractor

    extractor = Extractor(onnx.load_from_string(data))
    del data
    suffix = extractor.extract_model(["pixels", _BOUNDARY], ["probs"])
    prefix = extractor.extract_model(["pixels"], [_BOUNDARY])
    del extractor
    cpu = prefix.SerializeToString()
    del prefix
    _lower(suffix.graph)
    # Check the exact bytes consumed by ORT. Passing a ModelProto would
    # temporarily serialize another copy of the expanded weight matrices.
    gpu = suffix.SerializeToString()
    del suffix
    onnx.checker.check_model(gpu)
    return cpu, gpu
