"""Exact-shape CPU and Core ML partitions for reviewed local profiles.

A route is code-defined. A profile can select an existing partition but cannot
supply model bytes, graph operations or paths. Builders verify the original
export before modifying a copy in memory.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from .coreml_nano import _BATCHES as NANO_BATCHES
from .coreml_small import BATCHES as SMALL_BATCHES
from .coreml_small import STREAM_BATCHES
from .coreml_text import BASE_TEXT_SHAPES, JOINT_TEXT_SHAPES, TEXT_SHAPES

FIXED_CPU_REQUIRED = frozenset(
    ("vision-small-stream-v1", "text-small-mlp-int8-v3", "text-base-blocks-int8-v2")
)

# Each entry bounds the possible set of compiled sessions for one model.
# Changing the graph transformation requires a new partition identifier.
PARTITIONS = {
    "vision-small-stream-v1": (
        "vision",
        "notsosafety-vision-small.int8.onnx",
        {(n, 3, 256, 256) for n in STREAM_BATCHES},
    ),
    "vision-large-int8-v1": (
        "vision",
        "notsosafety-vision-large.int8.onnx",
        {(1, 3, 384, 384)},
    ),
    "vision-small-int8-v3": (
        "vision",
        "notsosafety-vision-small.int8.onnx",
        {(n, 3, 256, 256) for n in SMALL_BATCHES},
    ),
    "text-small-mlp-int8-v2": ("text", "notsosafety-text-small.int8.onnx", TEXT_SHAPES),
    "text-small-mlp-int8-v3": ("text", "notsosafety-text-small.int8.onnx", JOINT_TEXT_SHAPES),
    "text-base-blocks-int8-v2": ("text", "notsosafety-text-base.int8.onnx", BASE_TEXT_SHAPES),
    "text-base-blocks-int8-v1": (
        "text",
        "notsosafety-text-base.int8.onnx",
        BASE_TEXT_SHAPES,
    ),
    "vision-small-int8-v2": (
        "vision",
        "notsosafety-vision-small.int8.onnx",
        {(1, 3, 256, 256)},
    ),
    "text-small-mlp-int8-v1": ("text", "notsosafety-text-small.int8.onnx", {(1, 32)}),
    "vision-nano-pipeline-v1": (
        "vision",
        "notsosafety-vision-nano.int8.onnx",
        {(n, 3, 256, 256) for n in NANO_BATCHES},
    ),
}


def _fixed_control_passed(row):
    """A fixed CPU comparison may rule out a route even when dynamic CPU is slower."""
    control = row.get("fixed_cpu")
    if not isinstance(control, Mapping):
        return False
    for field, target in (("median_ms", "gpu_ms"), ("p95_ms", "gpu_p95_ms")):
        baseline, measured = control.get(field), row.get(target)
        if not all(type(v) in (float, int) and math.isfinite(v) for v in (baseline, measured)):
            return False
        if not 0 < measured < baseline:
            return False
    drift = control.get("default_cpu_max_abs_diff")
    policies = control.get("policies")
    return (
        type(drift) in (float, int)
        and 0 <= drift <= 0.01
        and isinstance(policies, Mapping)
        and set(policies) == {"relaxed", "standard", "strict"}
        and all(
            isinstance(p, Mapping)
            and all(type(p.get(k)) is int and p[k] == 0 for k in ("decision_changes", "finding_changes"))
            for p in policies.values()
        )
    )


def supports(row):
    name = row.get("coreml_partition")
    if not isinstance(name, str) or name not in PARTITIONS:
        return False
    if (name in FIXED_CPU_REQUIRED or "fixed_cpu" in row) and not _fixed_control_passed(row):
        return False
    stage, filename, shapes = PARTITIONS[name]
    return (
        row["device"] == "coreml"
        and row["stage"] == stage
        and row["file"] == filename
        and tuple(row["shape"]) in shapes
        and not row.get("coreml_specialized")
    )


def _dense_weight(node, values):
    import numpy as np
    from onnx import numpy_helper

    spec = {a.name: a.i for a in node.attribute}
    if (spec.get("bits"), spec.get("block_size"), spec.get("accuracy_level")) != (
        8,
        128,
        4,
    ):
        raise ValueError("Unsupported INT8 projection")
    _, weight, scale = node.input
    k, n = spec["K"], spec["N"]
    weights = numpy_helper.to_array(values[weight])
    scales = numpy_helper.to_array(values[scale])
    if weights.shape != (n, k // 128, 128) or scales.shape != (n, k // 128):
        raise ValueError("Unexpected INT8 projection shape")
    return ((weights.astype(np.float32) - 128) * scales[:, :, None]).reshape(n, k).T


class Partition:
    """Run the CPU prefix and the assigned Core ML suffix on every call."""

    def __init__(self, name, path, shape, threads, *, cache_dir=None, shared=None):
        from .devices import _open

        stage, filename, shapes = PARTITIONS[name]
        if shape not in shapes or path.name != filename:
            raise ValueError("Incompatible Core ML partition")
        self.pipeline = None
        self.cache_status = None
        if stage == "text" and name != "text-small-mlp-int8-v1":
            from .coreml_text import (
                BaseTextPartition,
                JointBaseTextPartition,
                JointTextPartition,
                TextPartition,
            )

            builder = {
                "text-small-mlp-int8-v2": TextPartition,
                "text-small-mlp-int8-v3": JointTextPartition,
                "text-base-blocks-int8-v1": BaseTextPartition,
                "text-base-blocks-int8-v2": JointBaseTextPartition,
            }[name]
            self.pipeline = builder(path, shape, threads, shared)
            self.count = self.pipeline.count
            return
        if name == "vision-nano-pipeline-v1":
            from .coreml_nano import prepare

            self.pipeline, self.count, self.cache_status = prepare(
                path, shape, threads, shared=shared, cache_dir=cache_dir
            )
            return
        dimensions = None
        if shared is None:
            shared = {}
        if name == "vision-small-stream-v1":
            from .coreml_small import TileStream

            # Reuse the pinned v3 one-tile program (including its disk key).
            # Only the dispatch order differs. The outer route still requires
            # separate measurements and approval for every input tile count.
            key = (name, path, threads, cache_dir)
            if key not in shared:
                shared[key] = Partition(
                    "vision-small-int8-v3", path, (1, 3, 256, 256), threads, cache_dir=cache_dir
                )
            program = shared[key]
            self.pipeline = TileStream(program, shape)
            self.count = program.count
            self.cache_status = program.cache_status
            return
        if name in {"vision-small-int8-v2", "vision-small-int8-v3"}:
            from .coreml_small import split

            # The prefix and source suffix have a dynamic batch dimension.
            # Only the compiled Core ML session depends on the tile count.
            key = (name, path, threads)
            if key not in shared:
                cpu, gpu = split(path, shape, packed=name == "vision-small-int8-v3")
                shared[key] = (_open(stage, cpu, threads, "cpu")[0], gpu)
                del cpu
            self.cpu, gpu = shared[key]
            dimensions = {"batch": shape[0]}
        elif name == "vision-large-int8-v1":
            from .coreml_large import split

            cpu, gpu = split(path, shape)
            self.cpu, _ = _open(stage, cpu, threads, "cpu")
            del cpu
            dimensions = {"batch": shape[0]}
        elif name == "text-small-mlp-int8-v1":
            from .coreml_text import split

            cpu, gpu = split(path, shape)
            self.cpu, _ = _open(stage, cpu, threads, "cpu")
            del cpu
        else:
            raise ValueError("Unknown partition")
        if cache_dir is not None and stage == "vision":
            from .coreml_cache import _key, open_cached
            from .devices import profile_host

            key = _key(gpu, name, dimensions, threads, profile_host())

            def build(directory):
                return _open(
                    stage,
                    gpu,
                    threads,
                    "coreml",
                    dimensions=dimensions,
                    cache_dir=directory,
                )

            (self.gpu, self.count), self.cache_status = open_cached(cache_dir, key, build)
        else:
            self.gpu, self.count = _open(stage, gpu, threads, "coreml", dimensions=dimensions)
        self.hidden = tuple(x.name for x in self.cpu.get_outputs())
        self.passthrough = tuple(x.name for x in self.gpu.get_inputs() if x.name not in self.hidden)
        self.parameters = tuple(x.name for x in self.cpu.get_inputs())

    def run(self, output_names, inputs):
        if self.pipeline is not None:
            return self.pipeline.run(output_names, inputs), self.count
        hidden = self.cpu.run(None, {k: inputs[k] for k in self.parameters})
        feed = {k: inputs[k] for k in self.passthrough}
        feed.update(zip(self.hidden, hidden, strict=True))
        return self.gpu.run(output_names, feed), self.count

    def close(self):
        if self.pipeline is not None:
            self.pipeline.close()
