"""Stage-specific local ONNX Runtime selection and placement diagnostics.

Explicit accelerator requests require an available provider and verified compute
placement. Automatic placement uses CPU until a qualified profile matches the
pinned export, runtime, input shape and host.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import TIMEOUT_MAX, RLock

from .coreml_cache import CacheUnavailable
from .coreml_partitions import Partition, supports

PROVIDERS = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "directml": "DmlExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
}
OCR_STAGES = {
    "Det": "ocr.detection",
    "Cls": "ocr.orientation",
    "Rec": "ocr.recognition",
}
_MODELS = {"vision", "text", "audio_events", "ocr"}
_COMPUTE = ("conv", "matmul", "gemm", "attention", "qlinear", "lstm", "gru")


class DeviceError(ValueError):
    """The requested provider cannot run the named model or OCR stage."""


def _normalise(value, keys):
    if isinstance(value, Mapping):
        if not value or not keys or set(value).difference(keys):
            raise DeviceError("Invalid device map")
        return {
            k: _normalise(v, {"detection", "orientation", "recognition"} if k == "ocr" else None)
            for k, v in value.items()
        }
    if not isinstance(value, str) or value not in {*PROVIDERS, "auto"}:
        raise DeviceError("Expected auto, cpu, cuda, directml or coreml")
    return value


def _stage(name):
    return "audio_events" if name == "audio" else name


def _stages(families):
    for name in families:
        if name == "ocr":
            yield from OCR_STAGES.values()
        else:
            yield _stage(name)


def _accelerator():
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Darwin" and machine == "arm64":
        return "coreml"
    if machine in {"amd64", "x86_64"}:
        return {"Linux": "cuda", "Windows": "directml"}.get(system)
    return None


@lru_cache(maxsize=1)
def _preload_cuda(preload):
    # The empty directory selects the NVIDIA libraries installed alongside ORT.
    # Loading them can also register the CUDA provider in newer ORT builds.
    preload(directory="")


def _require(stage, device):
    if device != _accelerator():
        raise DeviceError(f"{stage}: {device} is unsupported on this operating system or architecture")
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise DeviceError(f"{stage}: missing ONNX Runtime for {device}") from exc
    if device == "cuda" and hasattr(ort, "preload_dlls"):
        try:
            _preload_cuda(ort.preload_dlls)
        except (ImportError, OSError, RuntimeError) as exc:
            raise DeviceError(f"{stage}: could not load CUDA and cuDNN libraries") from exc
    if PROVIDERS[device] not in ort.get_available_providers():
        raise DeviceError(f"{stage}: install ONNX Runtime with {PROVIDERS[device]}")


def profile_host():
    """Bind benchmarks to a runtime and adapter, without persisting serial numbers."""
    import onnxruntime as ort

    info = {
        "system": platform.system(),
        "machine": platform.machine(),
        "release": platform.release(),
        "runtime": ort.__version__,
        "adapter": "",
    }
    if _accelerator() == "coreml":
        command = ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]
    elif _accelerator() == "cuda":
        command = [
            "nvidia-smi",
            "--query-gpu=name,driver_version",
            "--format=csv,noheader",
        ]
    elif _accelerator() == "directml":
        command = [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion | ConvertTo-Json -Compress",
        ]
    else:
        return info
    try:
        info["adapter"] = subprocess.check_output(
            command, text=True, timeout=5, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def _provider_precision(device, stage, default, accelerated="fp16"):
    # The pinned INT8 Vision and FP32 Audio exports reduce drift on Core ML.
    # It can delegate their convolutions and attention products while ORT
    # retains unsupported quantized weight projections on CPU.
    if device in ("auto", "cpu") or (device == "coreml" and stage in {"vision", "audio_events"}):
        return default
    return accelerated


# Core ML compiles a separate program per shape. Bound both the input sizes and
# the lifetime number of compilations, including failures. Never pad OCR pixels.
_COREML_LIMITS = {"ocr.detection": 2, "ocr.recognition": 4, "audio_events": 2}


def _coreml_shape_limit(stage, *, sizes=None, filename=None):
    # Audio Base already delegates its dynamic graph. Compiling additional
    # programs for it can exceed the server's entire request deadline.
    if stage == "audio_events" and (
        (sizes and sizes.get("audio") == "base") or filename == "notsosafety-audio-base.fp32.onnx"
    ):
        return 1
    return _COREML_LIMITS.get(stage, 0)


def _fixed_dimensions(stage, shape):
    if not all(type(dim) is int and dim > 0 for dim in shape):
        return None
    if stage == "audio_events" and tuple(shape[1:]) == (64, 1008) and shape[0] <= 2:
        return {"batch": shape[0]}
    if len(shape) != 4 or shape[1] != 3:
        return None
    n, _, h, w = shape
    if stage == "ocr.detection" and n == 1 and max(h, w) <= 960:
        axes = (n, h, w)
    elif stage == "ocr.recognition" and n <= 4 and h == 48 and w <= 1024:
        axes = (n, w)
    else:
        return None
    return {f"DynamicDimension.{index}": size for index, size in enumerate(axes)}


def _valid_export(row, sizes):
    stage, name, digest = row["stage"], row["file"], row["sha256"]
    if stage.startswith("ocr."):
        from .media import _OCR_MODELS

        return any(OCR_STAGES[key] == stage and graph == (name, digest) for key, graph in _OCR_MODELS.items())
    from .artifacts import MANIFEST

    family = "audio" if stage == "audio_events" else stage
    partitioned = "coreml_partition" in row
    if partitioned and not supports(row):
        return False
    return any(
        key.startswith(f"{family}-")
        and (sizes is None or key == f"{family}-{sizes[family]}")
        and (
            partitioned
            or name.endswith(f".{_provider_precision(row['device'], stage, spec['precision'])}.onnx")
        )
        and spec["files"].get(f"onnx/{name}", {}).get("sha256") == digest
        for key, spec in MANIFEST["models"].items()
    )


def _calibration_digest(row):
    """Bind a measured partition to its tokenizer, checkpoint and preset cutoffs."""
    from .artifacts import MANIFEST, threshold_table

    stage = row["stage"]
    size = row["file"].split(".")[0].rsplit("-", 1)[-1]
    spec = MANIFEST["models"][f"{stage}-{size}"]
    data = (
        spec["revision"],
        spec["files"].get("onnx/tokenizer.json"),
        threshold_table({stage: size}),
    )
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _request_passed(row, limit):
    """Never approve a failed full-request replay by changing a single flag."""
    result = row.get("request_measurement")
    if not isinstance(result, Mapping) or result.get("calibration_sha256") != _calibration_digest(row):
        return False
    for key in ("cpu_ms", "gpu_ms", "cpu_p95_ms", "gpu_p95_ms"):
        value = result.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            return False
    errors = (
        "incomplete",
        "decision_changes",
        "finding_changes",
        "coverage_changes",
        "source_changes",
        "label_changes",
        "placement_changes",
    )
    return (
        type(result.get("pairs")) is int
        and result["pairs"] >= 21
        and all(type(result.get(k)) is int and result[k] == 0 for k in errors)
        and result["gpu_ms"] < result["cpu_ms"]
        and result["gpu_p95_ms"] < result["cpu_p95_ms"]
        and type(result.get("max_abs_diff")) in (float, int)
        and 0 <= result["max_abs_diff"] <= min(0.01, limit)
    )


def _profiles(profile, eligible, threads, sizes):
    if profile is None or not eligible:
        return (), "no_validated_route"
    if not isinstance(profile, Mapping):
        with Path(profile).open(encoding="utf-8") as stream:
            profile = json.load(stream)
    if (
        not isinstance(profile, Mapping)
        or type(profile.get("version")) is not int
        or profile["version"] not in (1, 2)
        or not isinstance(profile.get("routes"), list)
    ):
        raise DeviceError("Invalid device profile")
    limit = profile.get("max_score_drift", 0.01)
    if type(limit) not in (int, float) or not 0 <= limit <= 1:
        raise DeviceError("Invalid device profile score tolerance")
    routes = []
    for row in profile["routes"]:
        if not isinstance(row, Mapping):
            raise DeviceError("Invalid device profile row")
        if row.get("qualified") is not True or row.get("stage") not in eligible:
            continue
        try:
            if (
                row["device"] not in {"cuda", "coreml", "directml"}
                or not isinstance(row["shape"], (tuple, list))
                or not row["shape"]
                or not all(type(v) is int and v > 0 for v in row["shape"])
                or not isinstance(row["file"], str)
                or not isinstance(row["sha256"], str)
                or type(row["threads"]) is not int
                or row["threads"] <= 0
                or not all(
                    type(row[k]) in (float, int) and math.isfinite(row[k]) and row[k] > 0
                    for k in ("cpu_ms", "gpu_ms")
                )
            ):
                raise DeviceError("Invalid device profile parameters")
        except (KeyError, TypeError) as exc:
            raise DeviceError("Missing device profile parameters") from exc
        # Do not promote a row with a tail-latency regression or a failed
        # measurement, even if a profile was subsequently marked qualified.
        if row.get("coreml_specialized", False) is not False and (
            row.get("coreml_specialized") is not True
            or row["device"] != "coreml"
            or not _coreml_shape_limit(row["stage"], filename=row["file"])
            or not _fixed_dimensions(row["stage"], row["shape"])
            or "default_cpu_max_abs_diff" not in row
            or "gpu_p95_ms" not in row
        ):
            continue
        # Version 1 readers would treat a partition as a whole-graph request.
        if "coreml_partition" in row and (
            profile["version"] != 2
            or not supports(row)
            or "cpu_p95_ms" not in row
            or "gpu_p95_ms" not in row
            or type(row.get("assigned_compute_nodes")) is not int
            or row["assigned_compute_nodes"] <= 0
            or type(row.get("timed_batches")) is not int
            or row["timed_batches"] < 21
            or any(
                type(row.get(k)) is not int or row[k] != 0 for k in ("decision_changes", "finding_changes")
            )
            or type(row.get("default_cpu_max_abs_diff")) not in (int, float)
            or not 0 <= row["default_cpu_max_abs_diff"] <= min(0.01, limit)
        ):
            continue
        if row.get("error") or (
            "checks" in row
            and (
                not isinstance(row["checks"], Mapping)
                or not row["checks"]
                or not all(value is True for value in row["checks"].values())
            )
        ):
            continue
        # Compare with the reference used for decisions. A fast provider can
        # reproduce its own export while diverging from the ordinary CPU graph.
        if "default_cpu_max_abs_diff" in row or "max_score_drift" in profile:
            error = row.get("default_cpu_max_abs_diff")
            if type(error) not in (int, float) or not 0 <= error <= limit:
                continue
        if "cpu_p95_ms" in row or "gpu_p95_ms" in row:
            timings = (row.get("cpu_p95_ms"), row.get("gpu_p95_ms"))
            if not all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in timings):
                raise DeviceError("Missing or invalid p95 timings")
            if timings[1] >= timings[0]:
                continue
        if row["gpu_ms"] < row["cpu_ms"] and row["threads"] == threads and _valid_export(row, sizes):
            if "request_measurement" in row and (
                "coreml_partition" not in row or not _request_passed(row, limit)
            ):
                continue
            routes.append(deepcopy(row))
    # A session selects a single implementation for a given shape. Do not
    # let profile ordering silently choose between two approved measurements.
    keys = Counter((r["stage"], r["file"], tuple(r["shape"])) for r in routes)
    routes = [r for r in routes if keys[r["stage"], r["file"], tuple(r["shape"])] == 1]
    if not routes:
        return (), "no_validated_route"
    try:
        host = profile_host()
        if not host["adapter"] or profile.get("host") != host:
            return (), "profile_host_mismatch"
        for row in routes:
            _require(row["stage"], row["device"])
    except (DeviceError, ImportError):
        return (), "provider_unavailable"
    return tuple(routes), "shape_or_export_unqualified"


def _assignments(session, provider):
    """A registered EP alone says nothing about where the model runs."""
    nodes = Counter()
    for graph in session.get_provider_graph_assignment_info():
        if graph.ep_name == provider:
            nodes.update(node.op_type for node in graph.get_nodes())
    return nodes


def _failure_reason(error):
    """ORT may wrap a native memory error during setup or inference."""
    if isinstance(error, CacheUnavailable):
        return "coreml_cache_unavailable"
    for exc in (error, error.__cause__):
        if isinstance(exc, MemoryError) or any(
            message in str(exc).lower()
            for message in (
                "out of memory",
                "out_of_memory",
                "failed to allocate memory",
            )
        ):
            return "gpu_memory_limit"
    return "gpu_execution_failed"


def _probe_legacy(session, stage):
    """Use a single synthetic trace when the graph assignment API is absent."""
    import numpy as np

    defaults = {
        "vision": (1, 3, 256, 256),
        "audio_events": (1, 64, 1008),
        "text": (1, 32),
        "ocr.detection": (1, 3, 192, 640),
        "ocr.orientation": (1, 3, 48, 192),
        "ocr.recognition": (1, 3, 48, 320),
    }
    feed = {}
    for spec in session.get_inputs():
        shape = tuple(d if isinstance(d, int) else defaults[stage][i] for i, d in enumerate(spec.shape))
        feed[spec.name] = np.ones(shape, dtype=np.int64 if spec.type == "tensor(int64)" else np.float32)
    session.run(None, feed)
    return json.loads(Path(session.end_profiling()).read_text(encoding="utf-8"))


def _open(
    stage,
    path,
    threads,
    device,
    *,
    batch=None,
    length=None,
    dimensions=None,
    cache_dir=None,
):
    import onnxruntime as ort

    source = path if isinstance(path, bytes) else str(path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    if stage.startswith("ocr."):
        options.enable_cpu_mem_arena = False
    if device == "cpu":
        return ort.InferenceSession(source, options, providers=[PROVIDERS["cpu"]]), 0

    _require(stage, device)
    provider = PROVIDERS[device]
    config = {}
    if device == "directml":
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if device == "coreml":
        config = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}
        if cache_dir is not None:
            config["ModelCacheDirectory"] = str(cache_dir)
        for axis, size in (dimensions or {}).items():
            options.add_free_dimension_override_by_name(axis, size)
        if length is not None:
            options.add_free_dimension_override_by_name("batch", batch)
            options.add_free_dimension_override_by_name("seq", length)

    # Avoid logging host paths or model details on provider errors.
    options.log_severity_level = 4
    assignment_api = hasattr(ort.InferenceSession, "get_provider_graph_assignment_info")
    if assignment_api:
        options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")

    def create():
        session = ort.InferenceSession(
            source,
            options,
            providers=[(provider, config), PROVIDERS["cpu"]],
            enable_fallback=False,
        )
        session.disable_fallback()
        if provider not in session.get_providers():
            raise DeviceError(f"{stage}: {device} was unavailable at session initialization")
        return session

    try:
        if assignment_api:
            session = create()
            counts = _assignments(session, provider)
        else:
            with TemporaryDirectory(prefix="notsosafety-profile-") as tmp:
                options.enable_profiling = True
                options.profile_file_prefix = str(Path(tmp) / "provider")
                session = create()
                counts = Counter(
                    event["args"].get("op_name", "")
                    for event in _probe_legacy(session, stage)
                    if event.get("args", {}).get("provider") == provider
                )
    except DeviceError:
        raise
    except Exception as exc:
        raise DeviceError(f"{stage}: failed to initialize or verify {device}") from exc
    compute = sum(count for op, count in counts.items() if any(k in op.lower() for k in _COMPUTE))
    if not compute:
        raise DeviceError(f"{stage}: no model compute verified on {device}")
    return session, compute


class Devices:
    """One scanner's requested routes, eligible providers and last scan diagnostics."""

    def __init__(
        self,
        requested="auto",
        families=None,
        *,
        profile=None,
        threads=2,
        sizes=None,
        coreml_specialize=False,
        coreml_cache_dir=None,
        text_masking=False,
    ):
        if type(coreml_specialize) is not bool:
            raise DeviceError("coreml_specialize must be a boolean")
        self.coreml_specialize = coreml_specialize
        self.coreml_cache_dir = (
            Path(coreml_cache_dir).expanduser().absolute() if coreml_cache_dir is not None else None
        )
        self._prepared = {}
        self._sizes = dict(sizes or {})
        self._requested = _normalise(requested, _MODELS)
        self._routes = {}
        self._per_row = {}
        self._diagnostics = ContextVar("placement", default=None)
        self._active_rows = ContextVar("batch_rows", default=())
        self._unavailable = {}
        self._lock = RLock()
        self._gpu = RLock()
        eligible = set()
        for stage in _stages(sorted(_MODELS) if families is None else families):
            device = self.choice(stage)
            if device not in ("cpu", "auto"):
                _require(stage, device)
            if device == "auto" and not (stage == "text" and text_masking):
                eligible.add(stage)
        self._profile, self._reason = _profiles(profile, eligible, threads, sizes)

    @property
    def requested(self):
        return deepcopy(self._requested)

    def choice(self, stage):
        stage = _stage(stage)
        if isinstance(self._requested, str):
            return self._requested
        family, _, part = stage.partition(".")
        value = self._requested.get(family, "auto")
        return value.get(part, "auto") if isinstance(value, dict) else value

    def precision(self, family, default, accelerated="fp16", *, spec=None):
        device = self.choice(family)
        stage = _stage(family)
        if device == "auto" and spec is not None:
            for row in self._profile:
                name = row["file"]
                graph = spec["files"].get(f"onnx/{name}", {})
                if row["stage"] == stage and row["sha256"] == graph.get("sha256"):
                    if row.get("coreml_partition"):
                        return name.removesuffix(".onnx").rsplit(".", 1)[-1]
                    device = row["device"]
        return _provider_precision(device, stage, default, accelerated)

    def cpu_fallback(self, family, path):
        """Return the pinned CPU sibling of an automatic accelerator export."""
        if self.choice(family) != "auto" or not path.name.endswith(".fp16.onnx"):
            return None
        from .artifacts import MANIFEST

        for spec in MANIFEST["models"].values():
            if f"onnx/{path.name}" in spec["files"]:
                precision = spec["precision"]
                if precision == "fp16":
                    return None
                cpu = path.with_name(path.name.removesuffix("fp16.onnx") + precision + ".onnx")
                return cpu, precision, spec["files"][f"onnx/{cpu.name}"]
        raise DeviceError(f"{family}: missing pinned CPU fallback")

    def unavailable(self, family):
        with self._lock:
            self._unavailable[_stage(family)] = "gpu_artifact_unavailable"

    def plan(self, families):
        plan = {}
        for stage in _stages(families):
            requested = self.choice(stage)
            if requested == "auto":
                eligible = sorted({p["device"] for p in self._profile if p["stage"] == stage})
                eligible.append("cpu")
            else:
                eligible = [requested]
            plan[stage] = {"requested": requested, "eligible": eligible}
            with self._lock:
                if stage in self._prepared:
                    plan[stage]["prepared_partitions"] = deepcopy(self._prepared[stage])
            limit = _coreml_shape_limit(stage, sizes=self._sizes)
            if requested == "coreml" and self.coreml_specialize and limit:
                plan[stage]["coreml_shape_limit"] = limit
        return plan

    def begin(self):
        # A short prompt can make progress while a video is extracting OCR.
        # Keep placement records local to the worker that began this pass.
        self._diagnostics.set(({}, {}))

    def _records(self):
        return self._diagnostics.get() or (self._routes, self._per_row)

    @contextmanager
    def batch_rows(self, owners):
        # A single call can include multiple token lengths or image tile counts.
        token = self._active_rows.set(set(owners))
        try:
            yield
        finally:
            self._active_rows.reset(token)

    def _record(
        self,
        stage,
        device,
        precision,
        reason,
        count,
        *,
        specialized=False,
        partition=None,
        cache_status=None,
    ):
        entry = {
            "device": device,
            "provider": PROVIDERS[device],
            "precision": precision,
        }
        if partition:
            entry["coreml_partition"] = partition
            entry["prefix_provider"] = PROVIDERS["cpu"]
        if cache_status:
            entry["coreml_cache"] = cache_status
        if specialized:
            entry["coreml_specialized"] = True
        if reason:
            entry["fallback_reason"] = reason
        if count:
            entry["assigned_compute_nodes"] = count
        with self._lock:
            routes, per_row = self._records()
            destinations = [routes]
            destinations.extend(per_row.setdefault(i, {}) for i in self._active_rows.get())
            for destination in destinations:
                routes = destination.setdefault(stage, [])
                if entry not in routes:
                    routes.append(entry)

    def report(self, row=None):
        with self._lock:
            routes, per_row = self._records()
            records = per_row.get(row, routes)
            return {
                stage: {
                    "requested": self.choice(stage),
                    **(
                        deepcopy(routes[0])
                        if len(routes) == 1
                        else {"device": "mixed", "routes": deepcopy(routes)}
                    ),
                }
                for stage, routes in sorted(records.items())
            }

    def summary(self):
        with self._lock:
            routes, _ = self._records()
            used = {row["device"] for records in routes.values() for row in records}
            return "mixed" if len(used) > 1 else next(iter(used), "cpu")

    def session(self, family, path, threads, *, precision):
        return _Session(self, _stage(family), Path(path), threads, precision)


class _Session:
    """Manage one stage and its bounded set of optional accelerator sessions."""

    def __init__(self, owner, stage, path, threads, precision):
        self.owner = owner
        self.stage = stage
        self.path = path
        self.threads = threads
        self.precision = precision
        self.requested = owner.choice(stage)
        self._compiled = None
        self._fixed = {}
        self._partitions = {}
        self._shared = {}
        self._partition_failures = {}
        self._limit = _coreml_shape_limit(stage, sizes=owner._sizes, filename=path.name)
        self._failed = owner._unavailable.get(stage)
        fallback = owner.cpu_fallback(stage, path)
        cpu_path, self.cpu_precision = fallback[:2] if fallback else (path, precision)
        # Even equal-length INT8 Text batches can differ from isolated calls
        # by a few low bits on x86 Linux. A cutoff may be exactly at a score.
        # Use the actual CPU export here, including the fallback for CUDA.
        self._single_text_rows = (
            stage == "text"
            and self.cpu_precision == "int8"
            and platform.system() == "Linux"
            and platform.machine().lower() in {"amd64", "x86_64"}
        )
        self._routes = {
            tuple(p["shape"]): p
            for p in owner._profile
            if p["stage"] == stage and p["file"] == path.name and p["threads"] == threads
        }
        self.primary = "cpu" if self.requested == "auto" else self.requested
        if stage == "text" and self.primary == "coreml":
            self._compiled = (1, 32)
            self.raw, self.count = _open(stage, path, threads, self.primary, batch=1, length=32)
        else:
            self.raw, self.count = _open(stage, cpu_path, threads, self.primary)

    def __getattr__(self, key):
        return getattr(self.raw, key)

    def close_partitions(self):
        for session in self._partitions.values():
            session.close()
        self._partitions.clear()
        self._shared.clear()

    def _partition(self, name, shape):
        # Caller holds the accelerator lock, including when warming up.
        if shape not in self._partitions:
            options = {}
            if name in (
                "vision-small-int8-v3",
                "vision-small-stream-v1",
                "vision-nano-pipeline-v1",
                "text-small-mlp-int8-v2",
                "text-small-mlp-int8-v3",
                "text-base-blocks-int8-v1",
                "text-base-blocks-int8-v2",
            ):
                options["shared"] = self._shared
            if self.owner.coreml_cache_dir is not None:
                options["cache_dir"] = self.owner.coreml_cache_dir
            self._partitions[shape] = Partition(name, self.path, shape, self.threads, **options)
        return self._partitions[shape]

    def warmup_partitions(self):
        if self.requested != "auto" or self._failed:
            return
        prepared = []
        with self.owner._gpu:
            for shape, row in self._routes.items():
                if not (name := row.get("coreml_partition")):
                    continue
                details = {"coreml_partition": name, "shape": list(shape)}
                try:
                    partition = self._partition(name, shape)
                    self._partition_failures.pop(shape, None)
                    details["assigned_compute_nodes"] = partition.count
                    if status := getattr(partition, "cache_status", None):
                        details["coreml_cache"] = status
                except Exception as exc:  # noqa: BLE001 - keep the CPU route available for this shape
                    self._partition_failures[shape] = details["fallback_reason"] = _failure_reason(exc)
                    if not self._partitions:
                        self._shared.clear()
                prepared.append(details)
        if prepared:
            with self.owner._lock:
                self.owner._prepared[self.stage] = prepared

    def _accelerated(self, device, output_names, inputs, *, one_window=False):
        if self.stage == "text" and device == "coreml":
            import numpy as np

            batch, length = inputs["input_ids"].shape
            size = max(32, 1 << (length - 1).bit_length())
            if self._compiled != (batch, size):
                session, count = _open(
                    self.stage,
                    self.path,
                    self.threads,
                    device,
                    batch=batch,
                    length=size,
                )
                self._compiled = (batch, size)
                if self.primary == "cpu":
                    self._accelerator = session, count
                else:
                    self.raw, self.count = session, count
            if length != size:
                inputs = {name: np.pad(arr, ((0, 0), (0, size - length))) for name, arr in inputs.items()}
        if self.primary == "cpu":
            if self._compiled is None:
                self._accelerator = _open(self.stage, self.path, self.threads, device)
                self._compiled = ()
            session, count = self._accelerator
        else:
            session, count = self.raw, self.count
        if one_window or (self.stage == "vision" and device == "coreml"):
            # Bound native memory for large Vision tiles. For Audio Base,
            # switching window counts repeatedly triggers costly shape changes.
            batch = next(iter(inputs.values()))
            if batch.shape[0] > 1 and (one_window or batch.shape[-1] >= 384):
                import numpy as np

                # Keep each audio length paired with its own spectrogram.
                if any(value.shape[0] != len(batch) for value in inputs.values()):
                    raise ValueError("Mismatched input batch sizes")
                parts = [
                    session.run(output_names, {name: value[i : i + 1] for name, value in inputs.items()})
                    for i in range(len(batch))
                ]
                return [np.concatenate(rows, axis=0) for rows in zip(*parts, strict=True)], count
        return session.run(output_names, inputs), count

    def _specialized(self, shape, output_names, inputs):
        # Called under the scanner's accelerator lock. A full cache must not
        # cause unbounded recompilation as user-controlled image widths vary.
        if shape not in self._fixed:
            dimensions = _fixed_dimensions(self.stage, shape)
            if not dimensions or len(self._fixed) >= self._limit:
                return None
            self._fixed[shape] = None
            self._fixed[shape] = _open(self.stage, self.path, self.threads, "coreml", dimensions=dimensions)
        compiled = self._fixed[shape]
        if compiled is None:
            return None
        session, count = compiled
        try:
            return session.run(output_names, inputs), count
        except Exception:
            self._fixed[shape] = None
            raise

    def _dispatch(self, device, use_fixed, output_names, inputs):
        """Run under the accelerator lock. Return a reason if auto should use CPU."""
        if use_fixed and device == "coreml" and self._limit:
            if self.stage == "audio_events" and self._limit == 1:
                # Reuse the native dynamic graph with a stable single-window
                # input. Separate fixed Audio Base programs take minutes to load.
                return (
                    self._accelerated(device, output_names, inputs, one_window=True),
                    True,
                    None,
                )
            shape = tuple(next(iter(inputs.values())).shape)
            try:
                fixed = self._specialized(shape, output_names, inputs)
            except Exception as exc:
                if self.requested == "auto":
                    return None, False, _failure_reason(exc)
                if _failure_reason(exc) == "gpu_memory_limit":
                    raise
                fixed = None
            if fixed is not None:
                return fixed, True, None
            # Dynamic execution is still on the requested provider, but has
            # no benchmark for a profile that requires a fixed shape.
            if self.requested == "auto":
                return None, False, "coreml_shape_unavailable"
        return self._accelerated(device, output_names, inputs), False, None

    def run(self, output_names, inputs, *, run_options=None):
        reason = None
        specialized = False
        partition = None
        cache_status = None
        use_fixed = self.owner.coreml_specialize
        device = self.primary
        timeout = -1
        if self.requested == "auto":
            shape = tuple(next(iter(inputs.values())).shape)
            row = self._routes.get(shape)
            # Auto must use the exact mode that the operator benchmarked.
            use_fixed = row is not None and row.get("coreml_specialized", False)
            if not row:
                reason = self.owner._reason
            elif self._failed:
                reason = self._failed
            elif shape in self._partition_failures:
                reason = self._partition_failures[shape]
            else:
                device = row["device"]
                partition = row.get("coreml_partition")
                # An automatic request should not spend its entire measured
                # latency advantage waiting behind other accelerator work.
                timeout = min(TIMEOUT_MAX, (row["cpu_ms"] - row["gpu_ms"]) / 1000)
                if "request_measurement" in row:
                    request = row["request_measurement"]
                    timeout = min(timeout, (request["cpu_ms"] - request["gpu_ms"]) / 1000)
        if device != "cpu":
            # Serialize accelerator use including DirectML and session replacement.
            if not self.owner._gpu.acquire(timeout=timeout):
                device, reason = "cpu", "gpu_queue_busy"
            else:
                try:
                    if self._failed:
                        device, reason = "cpu", self._failed
                    elif partition:
                        if shape in self._partition_failures:
                            device, reason = "cpu", self._partition_failures[shape]
                        else:
                            session = self._partition(partition, shape)
                            output, count = session.run(output_names, inputs)
                            cache_status = getattr(session, "cache_status", None)
                    else:
                        result, specialized, reason = self._dispatch(device, use_fixed, output_names, inputs)
                        if result is None:
                            device = "cpu"
                        else:
                            output, count = result
                except Exception as exc:
                    if self.requested != "auto":
                        if isinstance(exc, DeviceError):
                            raise
                        raise DeviceError(f"{self.stage}: {device} inference failed") from exc
                    reason = _failure_reason(exc)
                    if partition:
                        self._partition_failures[shape] = reason
                        if failed := self._partitions.pop(shape, None):
                            failed.close()
                        if not self._partitions:
                            self._shared.clear()
                    else:
                        self._accelerator = None
                        self._compiled = None
                        self._failed = reason
                    device = "cpu"
                finally:
                    self.owner._gpu.release()
        if device == "cpu":
            partition = None
            count = 0
            options = () if run_options is None else (run_options,)
            if self._single_text_rows and inputs["input_ids"].shape[0] > 1:
                import numpy as np

                parts = [
                    self.raw.run(output_names, {key: value[i : i + 1] for key, value in inputs.items()}, *options)
                    for i in range(inputs["input_ids"].shape[0])
                ]
                output = [np.concatenate(rows, axis=0) for rows in zip(*parts, strict=True)]
            else:
                output = self.raw.run(output_names, inputs, *options)
        precision = self.cpu_precision if device == "cpu" else self.precision
        self.owner._record(
            self.stage,
            device,
            precision,
            reason,
            count,
            specialized=specialized,
            partition=partition,
            cache_status=cache_status,
        )
        return output
