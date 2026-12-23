"""Optional exact-length Text partitions for Core ML."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .artifacts import MANIFEST

# A local profile still has to qualify the exact length on the target host.
TEXT_SHAPES = frozenset((1, n) for n in (8, 15, 16, 24, 31))

BASE_TEXT_SHAPES = frozenset((1, n) for n in (59, 62, 64, 65))
JOINT_TEXT_SHAPES = TEXT_SHAPES | {(1, 32)}

_FILE = "notsosafety-text-small.int8.onnx"
_BASE_FILE = "notsosafety-text-base.int8.onnx"
_BASE_BOUNDARY = "/model/backbone/layers.19/Add_1_output_0"
_BOUNDARY = "/model/backbone/layers.21/Add_output_0"


def _dependencies(graph, output, boundary=None):
    """Return the topologically ordered ancestors of one tensor up to a cut."""
    needed = {output}
    nodes = []
    for node in reversed(graph.node):
        if any(key != boundary and key in needed for key in node.output):
            nodes.append(node)
            needed.update(node.input)
    return list(reversed(nodes))


def _joint_attention(graph, shape, *, heads, layers):
    """Apply the original rotary math to Q and K together on the CPU prefix.

    Each projection stores Q, K and V in consecutive head groups. Transpose
    them once, then use the original sine, cosine and roundoff order. Keep V
    separate from the rotation. Dead branches are pruned by _dependencies.
    """
    import numpy as np
    from onnx import helper, numpy_helper

    if shape[0] != 1 or not 1 <= shape[1] <= 65:
        raise ValueError("Expected one unpadded message of at most 65 tokens")
    constants = {
        "joined_heads": [1, shape[1], 3 * heads, 64],
        "joined_kv": [2 * heads, heads],
        "joined_halves": [32, 32],
        "joined_qk": [heads, heads],
    }
    graph.initializer.extend(
        numpy_helper.from_array(np.asarray(value, dtype=np.int64), name) for name, value in constants.items()
    )
    nodes = []
    root = "/model/backbone/"
    targets = {f"{root}layers.{i}/attn/" for i in range(layers)}
    combined, masks = set(), set()
    for node in graph.node:
        key = node.output[0]
        path, _, suffix = key.rpartition("/")
        prefix = path + "/"
        if prefix not in targets:
            nodes.append(node)
            continue
        if suffix == "Cast_8_output_0":

            def op(kind, inputs, outputs, scope=prefix, **attrs):
                nodes.append(helper.make_node(kind, inputs, [scope + x for x in outputs], **attrs))

            op("Reshape", [prefix + "Wqkv/MatMul_output_0", "joined_heads"], ["qkv"])
            op("Transpose", [prefix + "qkv"], ["transposed"], perm=[0, 2, 1, 3])
            op("Split", [prefix + "transposed", "joined_kv"], ["qk", "Transpose_2_output_0"], axis=1)
            op("Split", [prefix + "qk", "joined_halves"], ["left", "right"], axis=3)
            op("Neg", [prefix + "right"], ["negated"])
            op("Concat", [prefix + "negated", prefix + "left"], ["reversed"], axis=3)
            op("Mul", [prefix + "qk", root + "rotary_emb/Cast_1_output_0"], ["cosine"])
            op("Mul", [prefix + "reversed", root + "rotary_emb/Cast_2_output_0"], ["sine"])
            op("Add", [prefix + "cosine", prefix + "sine"], ["rotated"])
            op("Split", [prefix + "rotated", "joined_qk"], [suffix, "Cast_9_output_0"], axis=1)
            combined.add(prefix)
        elif suffix == "Add_2_output_0":
            # Both pinned exports use a radius of 64. No pair of positions
            # in an unpadded input of up to 65 tokens can be masked out.
            if node.input[1] not in (root + "Where_1_output_0", root + "Where_3_output_0"):
                raise ValueError("Unexpected Text attention mask")
            nodes.append(helper.make_node("Identity", [node.input[0]], [key]))
            masks.add(prefix)
        elif suffix not in ("Cast_9_output_0", "Transpose_2_output_0"):
            nodes.append(node)
    if combined != targets or masks != targets:
        raise ValueError("Unexpected Text attention layout")
    del graph.node[:]
    graph.node.extend(nodes)


def _projection(node, values, shape):
    """Lower the pinned 8-bit projections to Core ML supported operations.

    Input quantization is per token and per consecutive block of 128 channels.
    Both input and weight scales matter. Dequantizing the weights alone would
    skip the activation rounding in the original CPU kernel.
    """
    import numpy as np
    from onnx import helper, numpy_helper

    from .coreml_partitions import _dense_weight

    source = node.input[0]
    dense = _dense_weight(node, values)
    k = dense.shape[0]
    nodes = []

    def const(suffix, data):
        name = node.name + "_" + suffix
        values[name] = numpy_helper.from_array(np.asarray(data), name)
        return name

    def op(kind, *inputs, output=None, **attrs):
        name = f"{node.name}_{len(nodes)}_{kind}"
        result = output or name
        nodes.append(helper.make_node(kind, inputs, [result], name=name, **attrs))
        return result

    batch, width = shape
    x = op("Reshape", source, const("shape", [batch * width, k // 128, 128]))
    # A max with the negated input keeps this part on Core ML on supported hosts.
    magnitude = op("Max", x, op("Mul", x, const("negative", np.float32(-1))))
    peak = op("ReduceMax", magnitude, const("axis", [2]), keepdims=1)
    step = op("Div", peak, const("limit", np.float32(127)))
    step = op("Max", step, const("epsilon", np.float32(1e-30)))
    codes = op("Round", op("Div", x, step))
    x = op("Reshape", op("Mul", codes, step), const("out", [batch, width, k]))
    op("MatMul", x, const("w", dense), output=node.output[0])
    return nodes


def _suffix(model, hidden, mask, shape):
    from onnx import TensorProto, helper

    values = {v.name: v for v in model.graph.initializer}
    nodes = []
    projections = 0
    for node in _dependencies(model.graph, "probs", _BOUNDARY):
        if node.op_type == "MatMulNBits":
            nodes.extend(_projection(node, values, shape))
            projections += 1
        else:
            nodes.append(node)
    if projections != 2:
        raise ValueError("Expected two Small Text projections")
    live = {k for node in nodes for k in node.input}
    graph = helper.make_graph(
        nodes,
        "text_classifier",
        [mask, hidden],
        [helper.make_tensor_value_info("probs", TensorProto.FLOAT, [shape[0], 19])],
        [value for name, value in values.items() if name in live],
    )
    return helper.make_model(graph, ir_version=model.ir_version, opset_imports=model.opset_import)


def split(path: Path, shape: tuple[int, int]) -> tuple[bytes, bytes]:
    """Build fixed-shape CPU and Core ML graphs in memory, with no padding."""
    if type(shape) is not tuple or shape != (1, 32) or any(type(x) is not int for x in shape):
        raise ValueError("The Small Text partition requires one 32-token input")
    model = _read_model(path)
    return _graphs(model, shape)


def _read_model(path, size="small"):
    filename = f"notsosafety-text-{size}.int8.onnx"
    pin = MANIFEST["models"][f"text-{size}"]["files"][f"onnx/{filename}"]
    if path.name != filename or path.stat().st_size != pin["size"]:
        raise ValueError(f"Expected the pinned {size.title()} INT8 Text graph")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin["sha256"]:
        raise ValueError(f"Invalid {size.title()} INT8 Text digest")

    import onnx

    return onnx.load_from_string(data)


def _graphs(model, shape, *, embedding_input=None):
    import onnx
    from onnx import TensorProto, helper

    hidden = helper.make_tensor_value_info(_BOUNDARY, TensorProto.FLOAT, [*shape, 384])
    ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, shape)
    mask = helper.make_tensor_value_info("attention_mask", TensorProto.INT64, shape)
    suffix = _suffix(model, hidden, mask, shape)
    if embedding_input is not None:
        import numpy as np
        from onnx import numpy_helper

        # The caller checks for an all-one mask on every invocation. This lets
        # the fixed-shape compiler remove the mask generation and reductions.
        ones = numpy_helper.from_array(np.ones(shape, dtype=np.int64), mask.name)
        del suffix.graph.input[0]
        suffix.graph.initializer.append(ones)
    onnx.checker.check_model(suffix)

    # Reuse the source graph's 375 MiB embedding rather than copying it.
    graph = model.graph
    nodes = _dependencies(graph, _BOUNDARY)
    live = {k for node in nodes for k in node.input}
    for i in reversed(range(len(graph.initializer))):
        if graph.initializer[i].name not in live:
            del graph.initializer[i]
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.value_info[:]
    del graph.input[:]
    if embedding_input is None:
        graph.input.extend([ids, mask])
    else:
        if any(ids.name in n.input and n.op_type != "Shape" for n in nodes):
            raise ValueError("Unexpected dependency on the Text token IDs")
        constants = [ones, numpy_helper.from_array(np.zeros(shape, np.int64), ids.name)]
        graph.initializer.extend(t for t in constants if t.name in live)
        graph.input.append(helper.make_tensor_value_info(embedding_input, TensorProto.FLOAT, [*shape, 384]))
    del graph.output[:]
    graph.output.append(hidden)
    return model.SerializeToString(), suffix.SerializeToString()


class _TextWeights:
    """Keep a single immutable embedding table for all lengths of one scanner."""

    def __init__(self, path):
        model = _read_model(path, "base" if path.name == _BASE_FILE else "small")
        from onnx import numpy_helper

        graph = model.graph
        for i, node in enumerate(graph.node):
            if node.op_type == "Gather" and list(node.input) == [
                "model.backbone.embeddings.tok_embeddings.weight",
                "input_ids",
            ]:
                self.input_name = node.output[0]
                table_name = node.input[0]
                del graph.node[i]
                break
        else:
            raise ValueError("Missing Text token lookup")
        for i, tensor in enumerate(graph.initializer):
            if tensor.name == table_name:
                self.table = numpy_helper.to_array(tensor)
                self.table.flags.writeable = False
                del graph.initializer[i]
                break
        else:
            raise ValueError("Missing Text token embeddings")
        self.graph = model.SerializeToString()


class TextPartition:
    """Recompute embeddings, CPU layers and Core ML classification on each call."""

    _size = "small"
    _file = _FILE
    _boundary = _BOUNDARY
    _shapes = TEXT_SHAPES

    def _models(self, model):
        return _graphs(model, self.shape, embedding_input=self.weights.input_name)

    def __init__(self, path: Path, shape: tuple[int, int], threads: int, shared=None):
        if (
            type(shape) is not tuple
            or len(shape) != 2
            or any(type(x) is not int for x in shape)
            or shape not in self._shapes
        ):
            raise ValueError("Unsupported Text partition shape")
        if path.name != self._file:
            raise ValueError("Expected the pinned INT8 Text graph")
        self.shape = shape
        pin = MANIFEST["models"][f"text-{self._size}"]["files"][f"onnx/{self._file}"]["sha256"]
        if shared is None:
            shared = {}
        if pin not in shared:
            shared[pin] = _TextWeights(path)
        self.weights = shared[pin]
        if not isinstance(self.weights, _TextWeights):
            raise TypeError("Invalid shared Text weights")
        import onnx

        from .devices import _open

        cpu, gpu = self._models(onnx.load_from_string(self.weights.graph))
        self.cpu, _ = _open("text", cpu, threads, "cpu")
        del cpu
        self.gpu, self.count = _open("text", gpu, threads, "coreml")

    def run(self, output_names, inputs):
        import numpy as np

        if self.weights is None:
            raise RuntimeError("Text partition is closed")
        ids, mask = inputs["input_ids"], inputs["attention_mask"]
        if (
            ids.shape != self.shape
            or mask.shape != self.shape
            or ids.dtype != np.int64
            or mask.dtype != np.int64
            or not np.all(mask == 1)
            or ids.min() < 0
            or ids.max() >= len(self.weights.table)
        ):
            raise ValueError("Expected unpadded Text inputs of the compiled shape")
        vectors = self.weights.table[ids]
        hidden = self.cpu.run(None, {self.weights.input_name: vectors})[0]
        return self.gpu.run(output_names, {self._boundary: hidden})

    def close(self):
        self.cpu = self.gpu = self.weights = None


class BaseTextPartition(TextPartition):
    """Run the final two Base transformer blocks and classifier on Core ML."""

    _size = "base"
    _file = _BASE_FILE
    _boundary = _BASE_BOUNDARY
    _shapes = BASE_TEXT_SHAPES

    def _models(self, model):
        import numpy as np
        from onnx import TensorProto, helper, numpy_helper

        graph = model.graph
        hidden = helper.make_tensor_value_info(self._boundary, TensorProto.FLOAT, [*self.shape, 768])
        vectors = helper.make_tensor_value_info(
            self.weights.input_name, TensorProto.FLOAT, [*self.shape, 768]
        )
        output = helper.make_tensor_value_info("probs", TensorProto.FLOAT, [self.shape[0], 19])
        # Token lookup runs before the prefix. IDs now supply only a shape.
        constants = [
            numpy_helper.from_array(np.ones(self.shape, np.int64), "attention_mask"),
            numpy_helper.from_array(np.zeros(self.shape, np.int64), "input_ids"),
        ]
        values = {v.name: v for v in [*graph.initializer, *constants]}

        def encode(name, nodes, source, target):
            if any("input_ids" in n.input and n.op_type != "Shape" for n in nodes):
                raise ValueError("Unexpected dependency on the Text token IDs")
            live = {key for node in nodes for key in node.input}
            subgraph = helper.make_graph(
                nodes, name, [source], [target], [v for k, v in values.items() if k in live]
            )
            return helper.make_model(
                subgraph, ir_version=model.ir_version, opset_imports=model.opset_import
            ).SerializeToString()

        prefix = encode("prefix", _dependencies(graph, self._boundary), vectors, hidden)
        # The mask uses the embedding shape. The residual stream has identical
        # dimensions, so its shape can be read locally inside the suffix.
        for node in graph.node:
            if (
                node.op_type == "Shape"
                and node.input[0] == "/model/backbone/embeddings/norm/LayerNormalization_output_0"
            ):
                node.input[0] = self._boundary
        nodes = []
        projections = 0
        for node in _dependencies(graph, "probs", self._boundary):
            if node.op_type == "MatMulNBits":
                nodes.extend(_projection(node, values, self.shape))
                projections += 1
            elif node.op_type == "Neg":
                # Keep the rotary operations on the same execution provider.
                values["minus_one"] = numpy_helper.from_array(np.array(-1, dtype=np.float32), "minus_one")
                nodes.append(
                    helper.make_node("Mul", [node.input[0], "minus_one"], node.output, name=node.name)
                )
            else:
                nodes.append(node)
        if projections != 8:
            raise ValueError("Expected eight Base Text projections")
        return prefix, encode("suffix", nodes, hidden, output)


class JointTextPartition(TextPartition):
    """Share Q and K rotation in all 22 Small CPU attention layers."""

    _shapes = JOINT_TEXT_SHAPES

    def _models(self, model):
        _joint_attention(model.graph, self.shape, heads=6, layers=22)
        return super()._models(model)


class JointBaseTextPartition(BaseTextPartition):
    """Share Q and K rotation in the first 20 Base CPU attention layers."""

    def _models(self, model):
        _joint_attention(model.graph, self.shape, heads=12, layers=20)
        return super()._models(model)
