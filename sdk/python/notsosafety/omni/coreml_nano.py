"""Optional Core ML partition of the pinned Nano INT8 Vision export."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .artifacts import MANIFEST

_BOUNDARY = "conv2d_33_DequantizeLinear_Output"
_FILE = "notsosafety-vision-nano.int8.onnx"
_BATCHES = (1, 2, 4, 8)


def _validate_batch(batch):
    if type(batch) is not int or batch not in _BATCHES:
        raise ValueError(f"Unsupported Nano tile batch. Choose from {_BATCHES}.")


def _lower(graph):
    """Express the final two blocks' quantization with Core ML supported operations."""
    import numpy as np
    from onnx import helper, numpy_helper

    values = {tensor.name: numpy_helper.to_array(tensor) for tensor in graph.initializer}
    nodes = []
    pending = {}

    def constant(name, array):
        graph.initializer.append(numpy_helper.from_array(array, name))

    for node in graph.node:
        if node.op_type == "QuantizeLinear":
            pending[node.output[0]] = node
            continue
        if node.op_type != "DequantizeLinear":
            nodes.append(node)
            continue
        key, scale, zero = node.input
        output = node.output[0]
        if key in values:
            # The pinned 1D biases and OIHW kernels both use per-output scales.
            weight = values[key].astype(np.float32)
            shape = (-1,) + (1,) * (weight.ndim - 1)
            weight -= values[zero].astype(np.float32).reshape(shape)
            weight *= values[scale].reshape(shape)
            constant(output, weight)
            continue
        # With a shared scalar scale and uint8 zero point, quantize followed by
        # dequantize is round-to-even with shifted saturation bounds.
        source = pending.pop(key)
        if list(source.input[1:]) != [scale, zero] or values[zero].dtype != np.uint8:
            raise ValueError("Unexpected Nano activation quantizer")
        offset = int(values[zero].item())
        constant(key + "_lo", np.asarray(-offset, np.float32))
        constant(key + "_hi", np.asarray(255 - offset, np.float32))
        for op, inputs, dest in (
            ("Div", [source.input[0], scale], key + "_scaled"),
            ("Round", [key + "_scaled"], key + "_rounded"),
            ("Clip", [key + "_rounded", key + "_lo", key + "_hi"], key + "_clipped"),
            ("Mul", [key + "_clipped", scale], output),
        ):
            nodes.append(helper.make_node(op, inputs, [dest], name=key + "_" + op))
    if pending:
        raise ValueError("Unpaired Nano activation quantizer")
    used = {name for node in nodes for name in node.input}
    constants = [tensor for tensor in graph.initializer if tensor.name in used]
    del graph.initializer[:]
    graph.initializer.extend(constants)
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.value_info[:]


def split(path: Path, batch: int = 8) -> tuple[bytes, bytes, str]:
    """Build an unchanged CPU prefix and a GPU suffix for one measured batch.

    The caller fixes the suffix batch to max(1, batch // 2) at session creation.
    The suffix also consumes pixels for shape arithmetic in the pooling head.
    Neither model is written to the artifact cache.
    """
    _validate_batch(batch)
    pin = MANIFEST["models"]["vision-nano"]["files"][f"onnx/{_FILE}"]
    if path.name != _FILE or path.stat().st_size != pin["size"]:
        raise ValueError("Expected the pinned Nano INT8 Vision graph")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin["sha256"]:
        raise ValueError("Invalid Nano INT8 Vision digest")

    import onnx
    from onnx.utils import Extractor

    base = onnx.shape_inference.infer_shapes(onnx.load_from_string(data))
    extractor = Extractor(base)
    prefix = extractor.extract_model(["pixels"], [_BOUNDARY])
    suffix = extractor.extract_model(["pixels", _BOUNDARY], ["probs"])
    _lower(suffix.graph)
    cpu, gpu = prefix.SerializeToString(), suffix.SerializeToString()
    onnx.checker.check_model(cpu)
    onnx.checker.check_model(gpu)
    return cpu, gpu, _BOUNDARY


class Pipeline:
    """Run one tile directly, or overlap two equal groups within a scanner call."""

    def __init__(self, prefix, suffix, boundary_key, *, batch=8):
        _validate_batch(batch)
        self.batch = batch
        self.prefix = prefix
        self.suffix = suffix
        self.boundary_key = boundary_key
        self._executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="nano-coreml") if batch > 1 else None
        )

    def _prepare(self, pixels):
        features = self.prefix.run(None, {"pixels": pixels})[0]
        return {"pixels": pixels, self.boundary_key: features}

    def run(self, output_names, inputs):
        import numpy as np

        pixels = inputs["pixels"]
        if pixels.shape != (self.batch, 3, 256, 256):
            raise ValueError(f"Expected {self.batch} Nano tiles of size 256 by 256")
        if self._executor is None:
            return self.suffix.run(output_names, self._prepare(pixels))
        half = self.batch // 2
        first = self._executor.submit(self.suffix.run, output_names, self._prepare(pixels[:half]))
        try:
            second = self._prepare(pixels[half:])
        finally:
            # Always drain outstanding native work before releasing the scanner lock.
            left = first.result()
        right = self.suffix.run(output_names, second)
        return [np.concatenate(pair) for pair in zip(left, right, strict=True)]

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(wait=True)


def prepare(path: Path, shape: tuple[int, ...], threads: int, *, shared=None, cache_dir=None):
    """Share the CPU prefix and one static program per distinct suffix batch.

    The caller serializes setup and execution within a scanner. Each pipeline
    owns its own executor while the scanner keeps the sessions alive.
    """
    from .devices import _open

    if not isinstance(shape, tuple) or shape[1:] != (3, 256, 256) or any(type(x) is not int for x in shape):
        raise ValueError("Expected a fixed batch of Nano tiles")
    batch = shape[0]
    _validate_batch(batch)
    if shared is None:
        shared = {}
    name = "vision-nano-pipeline-v1"
    key = (name, path, threads)
    if key not in shared:
        cpu, gpu, boundary = split(path, batch)
        prefix, _ = _open("vision", cpu, threads, "cpu")
        shared[key] = prefix, gpu, boundary
    prefix, gpu, boundary = shared[key]
    size = max(1, batch // 2)
    suffix_key = (key, size, cache_dir)
    if suffix_key not in shared:
        dims = {"batch": size}
        status = None
        if cache_dir is None:
            compiled = _open("vision", gpu, threads, "coreml", dimensions=dims)
        else:
            from .coreml_cache import _key, open_cached
            from .devices import profile_host

            cache_key = _key(gpu, name, dims, threads, profile_host())

            def build(folder):
                return _open("vision", gpu, threads, "coreml", dimensions=dims, cache_dir=folder)

            compiled, status = open_cached(cache_dir, cache_key, build)
        shared[suffix_key] = compiled, status
    (suffix, count), status = shared[suffix_key]
    return Pipeline(prefix, suffix, boundary, batch=batch), count, status
