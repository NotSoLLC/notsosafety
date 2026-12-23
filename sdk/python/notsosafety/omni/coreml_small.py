"""Small Vision hybrid inference with the last two blocks on Core ML."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .artifacts import MANIFEST

_FILE = "notsosafety-vision-small.int8.onnx"
_BOUNDARY = "add_20"
# The pooled classifier operates on one token instead of the 16 x 16 patch grid.
_POOLED = {"val_681_Q8", "val_695_Q8"}


BATCHES = (1, 2, 4, 8)
STREAM_BATCHES = tuple(range(1, 9))


def _pack_attention(values):
    """Precompute the pinned pooling head's query and key/value projections."""
    import numpy as np
    from onnx import numpy_helper

    matrix = numpy_helper.to_array(values["model.backbone.head.attention.in_proj_weight"])
    query, key_value = np.split(matrix, [768], axis=0)
    for name, block in (("val_642", query), ("val_644", key_value)):
        values[name] = numpy_helper.from_array(block.T[None], name)
    return {"split_with_sizes_split_0", "val_642", "val_644"}


def _lower(graph, *, packed=False):
    """Retain CPU-style activation rounding in the accelerated projections."""
    import numpy as np
    from onnx import helper, numpy_helper

    from .coreml_partitions import _dense_weight

    values = {t.name: t for t in graph.initializer}
    folded = _pack_attention(values) if packed else set()
    nodes = []
    rounded = {}

    def const(name, data):
        values[name] = numpy_helper.from_array(np.asarray(data), name)
        return name

    axis = const("coreml_axis", [3])
    negate = const("coreml_neg", np.float32(-1))
    epsilon = const("coreml_eps", np.float32(1e-16))
    limit = const("coreml_max", np.float32(127))

    def quantize(source, weight, channels):
        def op(kind, *args):
            name = f"{weight}_{len(nodes)}"
            nodes.append(helper.make_node(kind, args, [name], name=name))
            return name

        length = 1 if weight in _POOLED else 256
        blocks = const(weight + "_blocks", [-1, length, channels // 128, 128])
        x = op("Reshape", source, blocks)
        # Abs causes a CPU partition on some Core ML runtime versions.
        peak = op("ReduceMax", op("Max", x, op("Mul", x, negate)), axis)
        scale = op("Div", op("Max", peak, epsilon), limit)
        codes = op("Round", op("Div", x, scale))
        shape = const(weight + "_original", [-1, length, channels])
        return op("Reshape", op("Mul", codes, scale), shape)

    for node in graph.node:
        if node.output[0] in folded:
            continue
        if node.op_type == "Shape" and node.input[0] == "pixels":
            # Only the batch dimension is used after this boundary.
            node.input[0] = _BOUNDARY
        if node.op_type != "MatMulNBits":
            nodes.append(node)
            continue
        source, weight, _ = node.input
        matrix = _dense_weight(node, values)
        # An explicit singleton batch keeps weights in Core ML's binary
        # weight store instead of expanding them into inline constants.
        dense = const(weight + "_weight", matrix[None] if packed else matrix)
        # Shared attention projections use the same rounded input.
        if source not in rounded:
            rounded[source] = quantize(source, weight, matrix.shape[0])
        nodes.append(
            helper.make_node("MatMul", [rounded[source], dense], node.output, name=node.name + "_gemm")
        )

    live = {name for n in nodes for name in n.input}
    del graph.initializer[:]
    graph.initializer.extend(t for name, t in values.items() if name in live)
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.input[0]
    del graph.value_info[:]


def split(path: Path, shape: tuple[int, ...], *, packed=False) -> tuple[bytes, bytes]:
    allowed = BATCHES if packed else (1,)
    if (
        not isinstance(shape, tuple)
        or shape[1:] != (3, 256, 256)
        or shape[0] not in allowed
        or any(type(x) is not int for x in shape)
    ):
        raise ValueError("Unsupported Small Vision tile count or dimensions")
    pin = MANIFEST["models"]["vision-small"]["files"][f"onnx/{_FILE}"]
    if path.name != _FILE or path.stat().st_size != pin["size"]:
        raise ValueError("Expected the pinned Small INT8 Vision graph")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin["sha256"]:
        raise ValueError("Invalid Small INT8 Vision digest")

    import onnx

    extractor = onnx.utils.Extractor(onnx.load_from_string(data))
    del data
    prefix = extractor.extract_model(["pixels"], [_BOUNDARY])
    suffix = extractor.extract_model(["pixels", _BOUNDARY], ["probs"])
    del extractor
    cpu = prefix.SerializeToString()
    del prefix
    _lower(suffix.graph, packed=packed)
    gpu = suffix.SerializeToString()
    del suffix
    onnx.checker.check_model(gpu)
    return cpu, gpu


class TileStream:
    """Overlap the next tile's CPU work with one outstanding Core ML call."""

    def __init__(self, program, shape):
        if (
            not isinstance(shape, tuple)
            or shape[1:] != (3, 256, 256)
            or shape[0] not in STREAM_BATCHES
            or any(type(x) is not int for x in shape)
        ):
            raise ValueError("Unsupported Small Vision tile stream")
        self.program = program
        self.shape = shape

    def run(self, output_names, inputs):
        import numpy as np

        pixels = inputs["pixels"]
        if pixels.shape != self.shape:
            raise ValueError("Unexpected Small Vision tile count or size")
        if len(pixels) == 1:
            return self.program.run(output_names, inputs)[0]
        outputs = []
        # The executor lives only for this call. Its context drains the prior
        # tile on errors before the caller can release the accelerator lock.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision-coreml") as worker:
            pending = None
            for tile in pixels:
                features = self.program.cpu.run(None, {"pixels": tile[None]})[0]
                if pending is not None:
                    outputs.append(pending.result())
                pending = worker.submit(self.program.gpu.run, output_names, {_BOUNDARY: features})
            outputs.append(pending.result())
        return [np.concatenate(parts) for parts in zip(*outputs, strict=True)]

    def close(self):
        # One shared program backs all allowed counts. No worker survives run().
        self.program = None
