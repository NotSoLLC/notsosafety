"""Device contract tests. Set NOTSOSAFETY_TEST_DEVICE for live, offline accelerator runs."""

from __future__ import annotations

import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from notsosafety.omni import devices
from notsosafety.omni.artifacts import MANIFEST, Artifacts, resolve_sizes
from notsosafety.omni.devices import PROVIDERS, DeviceError, Devices

_VISION = MANIFEST["models"]["vision-small"]
_FILE = "notsosafety-vision-small.fp16.onnx"
_SHA = _VISION["files"]["onnx/" + _FILE]["sha256"]
_HOST = {"adapter": "synthetic test adapter", "runtime": "test"}


def _candidate(**values):
    row = {
        "stage": "vision",
        "shape": [1, 3, 256, 256],
        "file": _FILE,
        "sha256": _SHA,
        "device": "cuda",
        "threads": 2,
        "cpu_ms": 40,
        "gpu_ms": 10,
        "qualified": True,
    }
    return {"version": 1, "host": _HOST, "routes": [{**row, **values}]}


def _inputs(count=1):
    return {"pixels": SimpleNamespace(shape=(count, 3, 256, 256))}


@pytest.fixture
def fake_ort(monkeypatch):
    state = SimpleNamespace(
        providers=list(PROVIDERS.values()),
        attempted=[],
        assigned=True,
        fail=None,
        active=0,
        concurrent=0,
    )

    class Options:
        def add_session_config_entry(self, key, value):
            assert (key, value) == ("session.record_ep_graph_assignment_info", "1")

        def add_free_dimension_override_by_name(self, name, value):
            setattr(self, name, value)

    class Session:
        def __init__(self, path, options, providers, **kwargs):
            self.path = Path(path)
            self.options = options
            self.ep = providers[0] if isinstance(providers[0], str) else providers[0][0]
            state.attempted.append(self.ep)
            if self.ep != PROVIDERS["cpu"]:
                assert kwargs["enable_fallback"] is False
                if state.fail == "init":
                    raise RuntimeError("incompatible driver")

        def disable_fallback(self):
            self.disabled = True

        def get_providers(self):
            return [self.ep, PROVIDERS["cpu"]]

        def get_provider_graph_assignment_info(self):
            assert self.disabled
            return [
                SimpleNamespace(
                    ep_name=self.ep if state.assigned else PROVIDERS["cpu"],
                    get_nodes=lambda: [SimpleNamespace(op_type="Conv")],
                )
            ]

        def run(self, output_names, inputs):
            state.active += 1
            state.concurrent = max(state.concurrent, state.active)
            try:
                if self.ep != PROVIDERS["cpu"] and state.fail == "oom":
                    raise MemoryError()
                state.inputs = inputs
                time.sleep(0.001)
                return [self.ep]
            finally:
                state.active -= 1

    runtime = SimpleNamespace(
        get_available_providers=lambda: state.providers,
        SessionOptions=Options,
        InferenceSession=Session,
        ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL="sequential"),
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    monkeypatch.setattr(devices.platform, "system", lambda: "Linux")
    monkeypatch.setattr(devices.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(devices, "profile_host", lambda: _HOST)
    return state


@pytest.mark.parametrize("device", ["cpu", "auto"])
@pytest.mark.parametrize("size", ["large", "small", "nano"])
def test_vision_cpu_keeps_int8_images_independent(tmp_path, fake_ort, monkeypatch, device, size):
    np = pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    from notsosafety.omni.artifacts import threshold_table
    from notsosafety.omni.models import Models

    labels = list(threshold_table({"vision": size}))
    stem = f"notsosafety-vision-{size}"
    precision = MANIFEST["models"]["vision-" + size]["precision"]
    root = tmp_path / "onnx"
    root.mkdir()
    (root / (stem + ".json")).write_text(json.dumps({
        "format": "notsosafety-vision-onnx/1", "image_size": 4, "labels": labels,
        "files": {precision: f"{stem}.{precision}.onnx"}, "output": {"name": "probs"},
    }))
    sizes = resolve_sizes(size)
    owner = Devices(device, ["vision"], sizes=sizes)
    models = Models(lambda _: tmp_path, devices=owner, sizes=sizes)
    calls = []

    def run(names, feed):
        pixels = feed["pixels"]
        calls.append(len(pixels))
        return [np.repeat((pixels[:, 0, 0, 0:1] + 1) / 2, len(labels), axis=1)]

    try:
        monkeypatch.setattr(models._get("vision").session.raw, "run", run)
        items = [image.new("RGB", (4, 4), color) for color in ("black", "red", "blue")]
        results = models.vision_batch(items)
        assert [r[labels[0]] for r in results] == [0, 1, 0]
        assert calls == ([1, 1, 1] if precision == "int8" else [3])
    finally:
        models.close()


@pytest.mark.parametrize("device", ["cpu", "auto"])
def test_int8_text_preserves_individual_scores_and_row_order(fake_ort, monkeypatch, device):
    np = pytest.importorskip("numpy")
    # An unqualified batch on a selected CUDA graph uses its CPU sibling.
    variant = "int8" if device == "cpu" else "fp16"
    owner = Devices(device, ["text"])
    session = owner.session("text", f"notsosafety-text-small.{variant}.onnx", 2, precision=variant)
    assert session.cpu_precision == "int8"
    calls = []

    def run(names, feed):
        assert feed["attention_mask"].shape == feed["input_ids"].shape
        calls.append(len(feed["input_ids"]))
        scores = feed["input_ids"][:, :1].astype(np.float32) / 8
        return [np.nextafter(scores, 1.0) if calls[-1] > 1 else scores]

    monkeypatch.setattr(session.raw, "run", run)
    ids = np.array([[1, 2], [3, 4], [2, 1]])
    feed = dict(input_ids=ids, attention_mask=np.ones_like(ids))
    assert session.run(["probs"], feed)[0].tolist() == [[0.125], [0.375], [0.25]]
    assert calls == [1, 1, 1]
    assert owner.report()["text"]["precision"] == "int8"
    if device == "auto":
        session._routes[ids.shape] = {"device": "cuda", "cpu_ms": 4, "gpu_ms": 2}
        assert session.run(None, feed) == [PROVIDERS["cuda"]]
        assert fake_ort.inputs["input_ids"].shape == (3, 2)
        assert calls == [1, 1, 1]


def test_global_cpu_and_disabled_stages_do_not_probe(monkeypatch):
    def unexpected(*args):
        pytest.fail("disabled accelerator was examined")

    monkeypatch.setattr(devices, "_require", unexpected)
    monkeypatch.setattr(devices, "profile_host", unexpected)
    owner = Devices("cpu", ["vision", "ocr"], profile="unused.json")
    assert owner.summary() == "cpu"
    assert owner.plan(["ocr"])["ocr.recognition"]["eligible"] == ["cpu"]
    assert Devices({"vision": "cuda"}, ["text"]).plan(["text"])["text"]["requested"] == "auto"
    assert Devices("cuda", []).plan([]) == {}


@pytest.mark.parametrize(
    "option",
    [
        {},
        {"ocr": {}},
        {"ocr": {"unknown": "cuda"}},
        {"audio": "cuda"},
        {"vision": {"detection": "cpu"}},
        "metal",
        "webgpu",
        True,
        None,
    ],
)
def test_invalid_device_selection(option):
    with pytest.raises(DeviceError):
        Devices(option)


def test_explicit_missing_provider_and_unsupported_platform(fake_ort):
    with pytest.raises(DeviceError, match="audio_events.*coreml"):
        Devices({"audio_events": "coreml"}, ["audio"])
    fake_ort.providers.remove(PROVIDERS["cuda"])
    with pytest.raises(DeviceError, match="ocr.recognition.*CUDAExecutionProvider"):
        Devices({"ocr": {"recognition": "cuda"}}, ["ocr"])


def test_cuda_preloads_nvidia_packages_before_provider_probe(fake_ort):
    calls = []
    fake_ort.providers.remove(PROVIDERS["cuda"])

    def preload(**kwargs):
        calls.append(kwargs)
        fake_ort.providers.append(PROVIDERS["cuda"])

    sys.modules["onnxruntime"].preload_dlls = preload
    Devices("cpu", ["vision"])
    owner = Devices("auto", ["vision"], profile=_candidate(), sizes={"vision": "nano"})
    assert owner.plan(["vision"])["vision"]["eligible"] == ["cpu"]
    assert calls == []
    owner = Devices("cuda", ["vision", "text", "ocr"])
    owner.session("vision", _FILE, 2, precision="fp16")
    assert calls == [{"directory": ""}]


def test_preload_failure_keeps_auto_on_cpu_and_rejects_forced_cuda(fake_ort):
    def preload(**kwargs):
        raise OSError("library missing")

    sys.modules["onnxruntime"].preload_dlls = preload
    with pytest.raises(DeviceError, match="vision.*CUDA"):
        Devices("cuda", ["vision"])
    owner = Devices("auto", ["vision"], profile=_candidate())
    assert owner.precision("vision", "int8", spec=_VISION) == "int8"
    owner.session("vision", _FILE, 2, precision="fp16").run(None, _inputs())
    assert owner.report()["vision"]["fallback_reason"] == "provider_unavailable"


def test_ocr_map_inheritance(fake_ort):
    routed = Devices({"ocr": {"detection": "cuda", "orientation": "cpu"}}, ["ocr"])
    routed.requested["ocr"]["orientation"] = "cuda"
    assert [routed.choice(name) for name in devices.OCR_STAGES.values()] == [
        "cuda",
        "cpu",
        "auto",
    ]
    all_ocr = Devices({"ocr": "cuda"}, ["ocr"])
    assert {all_ocr.choice(name) for name in devices.OCR_STAGES.values()} == {"cuda"}
    assert not fake_ort.attempted


def test_forced_gpu_never_silently_retries_on_cpu(fake_ort):
    owner = Devices("cuda", ["vision"])
    assert owner.precision("vision", "int8") == "fp16"
    fake_ort.assigned = False
    with pytest.raises(DeviceError, match="no model compute"):
        owner.session("vision", _FILE, 2, precision="fp16")
    fake_ort.assigned = True
    fake_ort.fail = "oom"
    model = owner.session("vision", _FILE, 2, precision="fp16")
    with pytest.raises(DeviceError, match="vision.*cuda"):
        model.run(None, _inputs())
    assert PROVIDERS["cpu"] not in fake_ort.attempted


@pytest.mark.parametrize("reason", ["init", "oom"])
def test_auto_retries_cpu_once_and_remembers_failed_route(fake_ort, reason):
    owner = Devices("auto", ["vision"], profile=_candidate())
    model = owner.session("vision", _FILE, 2, precision="fp16")
    fake_ort.fail = reason
    assert model.run(None, _inputs()) == [PROVIDERS["cpu"]]
    owner.begin()
    assert owner.report() == {}
    assert model.run(None, _inputs()) == [PROVIDERS["cpu"]]
    assert owner.report()["vision"]["fallback_reason"].startswith("gpu_")
    assert owner.report()["vision"]["precision"] == "int8"
    assert model.raw.path.name.endswith(".int8.onnx")
    assert model._accelerator is None
    assert fake_ort.attempted.count(PROVIDERS["cuda"]) == 1


def test_auto_only_uses_a_qualified_faster_exact_graph_shape_and_runtime(fake_ort):
    for change in (
        {"qualified": False},
        {"gpu_ms": 45},
        {"threads": 3},
        {"sha256": "0" * 64},
        {"cpu_p95_ms": 48, "gpu_p95_ms": 53},
        {"error": "invalid output"},
    ):
        owner = Devices("auto", ["vision"], profile=_candidate(**change))
        assert owner.precision("vision", "int8", spec=_VISION) == "int8"
        assert owner.session("vision", _FILE, 2, precision="fp16").run(None, _inputs()) == [PROVIDERS["cpu"]]
    owner = Devices("auto", ["vision"], profile={**_candidate(), "host": {"adapter": "another"}})
    assert owner.session("vision", _FILE, 2, precision="fp16").run(None, _inputs()) == [PROVIDERS["cpu"]]
    assert owner.report()["vision"]["fallback_reason"] == "profile_host_mismatch"
    assert PROVIDERS["cuda"] not in fake_ort.attempted
    profile = _candidate()
    owner = Devices("auto", ["vision"], profile=profile)
    profile["routes"][0]["shape"][0] = 123
    assert owner.precision("vision", "int8", spec=_VISION) == "fp16"
    session = owner.session("vision", _FILE, 2, precision="fp16")
    assert session.run(None, _inputs()) == [PROVIDERS["cuda"]]
    assert session.run(None, _inputs(2)) == [PROVIDERS["cpu"]]
    assert owner.summary() == "mixed"
    assert len(owner.report()["vision"]["routes"]) == 2
    assert [row["precision"] for row in owner.report()["vision"]["routes"]] == ["fp16", "int8"]


def test_auto_verifies_separate_cpu_graph_and_skips_missing_gpu_file(fake_ort, monkeypatch, tmp_path):
    from notsosafety.omni import artifacts

    opened = []

    def ensure(path, url, spec, offline):
        assert offline
        assert url.endswith("/onnx/" + path.name)
        assert _VISION["files"]["onnx/" + path.name] == spec
        opened.append(path.name)
        if path.name == _FILE:
            raise FileNotFoundError("offline")

    monkeypatch.setattr(artifacts, "_ensure", ensure)
    owner = Devices("auto", ["vision"], profile=_candidate())
    cache = artifacts.Artifacts(tmp_path, True, devices=owner)
    path = cache.resolve("vision") / "onnx" / _FILE
    assert "notsosafety-vision-small.int8.onnx" in opened
    assert _FILE in opened
    session = owner.session("vision", path, 2, precision="fp16")
    assert session.run(None, _inputs()) == [PROVIDERS["cpu"]]
    assert owner.report()["vision"]["fallback_reason"] == "gpu_artifact_unavailable"
    assert fake_ort.attempted == [PROVIDERS["cpu"]]
    with pytest.raises(FileNotFoundError):
        artifacts.Artifacts(tmp_path, True, devices=Devices("cuda", ["vision"])).resolve("vision")


def test_directml_sequential_and_serialized(fake_ort, monkeypatch):
    monkeypatch.setattr(devices.platform, "system", lambda: "Windows")
    session = Devices("directml", ["vision"]).session("vision", _FILE, 2, precision="fp16")
    assert not session.raw.options.enable_mem_pattern
    assert session.raw.options.execution_mode == "sequential"
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda _: session.run(None, _inputs()), range(10)))
    assert fake_ort.concurrent == 1


def test_auto_bounds_queue_wait_and_retries_a_free_provider(fake_ort):
    owner = Devices("auto", ["vision"], profile=_candidate(cpu_ms=11, gpu_ms=10))
    session = owner.session("vision", _FILE, 2, precision="fp16")
    with ThreadPoolExecutor(1) as pool, owner._gpu:
        result = pool.submit(session.run, None, _inputs())
        assert result.result(timeout=1) == [PROVIDERS["cpu"]]
    assert owner.report()["vision"]["fallback_reason"] == "gpu_queue_busy"
    owner.begin()
    assert session.run(None, _inputs()) == [PROVIDERS["cuda"]]
    assert owner.report()["vision"]["precision"] == "fp16"


def test_older_runtime_verifies_placement_with_ephemeral_synthetic_trace(fake_ort, monkeypatch):
    pytest.importorskip("numpy")
    monkeypatch.setattr(devices.platform, "system", lambda: "Windows")
    session = sys.modules["onnxruntime"].InferenceSession
    del session.get_provider_graph_assignment_info

    def end_profile(self):
        assert self.disabled and self.options.enable_profiling
        assert fake_ort.inputs["pixels"].shape == (1, 3, 256, 256)
        assert (fake_ort.inputs["pixels"] == 1).all()
        path = Path(self.options.profile_file_prefix + ".json")
        events = [{"args": {"provider": self.ep, "op_name": "Conv"}}]
        path.write_text(json.dumps(events), encoding="utf-8")
        return path

    session.end_profiling = end_profile
    session.get_inputs = lambda self: [
        SimpleNamespace(name="pixels", shape=("batch", 3, 256, 256), type="tensor(float)")
    ]
    model = Devices("directml", ["vision"]).session("vision", _FILE, 2, precision="fp16")
    assert model.count == 1
    assert not Path(model.raw.options.profile_file_prefix).parent.exists()


def test_coreml_lengths_keep_tokens_and_mask_padding(fake_ort, monkeypatch):
    np = pytest.importorskip("numpy")
    monkeypatch.setattr(devices.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(devices.platform, "machine", lambda: "arm64")
    session = Devices("coreml", ["text"]).session("text", "unused", 2, precision="fp16")
    for count, width in ((11, 32), (32, 32), (33, 64), (256, 256)):
        ids = np.ones((2, count), dtype=np.int64)
        session.run(None, {"input_ids": ids, "attention_mask": ids})
        mask = fake_ort.inputs["attention_mask"]
        assert mask.shape == (2, width) and np.all(mask[:, :count]) and not mask[:, count:].any()
        assert session.raw.options.seq == width and session.raw.options.batch == 2
        assert fake_ort.inputs["input_ids"][:, :count].tolist() == ids.tolist()


@pytest.mark.parametrize("bundle", ["nano", "small", "large"])
def test_coreml_export_selection_and_stale_profiles(fake_ort, monkeypatch, tmp_path, bundle):
    monkeypatch.setattr(devices.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(devices.platform, "machine", lambda: "arm64")
    sizes = resolve_sizes(bundle)
    forced = Devices("coreml", sizes, sizes=sizes)
    models = Artifacts(tmp_path, True, sizes=sizes, devices=forced).models
    vision_expected = "fp16" if bundle == "nano" else "int8"
    for family, expected in (("vision", vision_expected), ("audio", "fp32"), ("text", "fp16")):
        model = models[family]
        assert model["precision"] == expected
        stage = "audio_events" if family == "audio" else family
        spec = MANIFEST["models"][f"{family}-{sizes[family]}"]
        shape = {
            "vision": [1, 3, 384 if bundle == "large" else 256, 384 if bundle == "large" else 256],
            "audio": [1, 64, 1008],
            "text": [1, 32],
        }[family]
        for name, pin in spec["files"].items():
            if not name.endswith(".onnx"):
                continue
            profile = _candidate(
                stage=stage, file=Path(name).name, sha256=pin["sha256"], device="coreml", shape=shape
            )
            owner = Devices("auto", [family], sizes=sizes, profile=profile)
            eligible = owner.plan([family])[stage]["eligible"]
            if name.endswith(f".{expected}.onnx"):
                assert name in model["files"]
                assert eligible == ["coreml", "cpu"]
                assert owner.precision(family, spec["precision"], spec=spec) == expected
            else:
                assert name not in model["files"]
                assert eligible == ["cpu"]
                assert owner.precision(family, spec["precision"], spec=spec) == spec["precision"]


def test_nano_defaults_to_fp16_without_redundant_cpu_fallback(fake_ort, tmp_path):
    from notsosafety import Checks, Scanner

    sizes = resolve_sizes("nano")
    spec = MANIFEST["models"]["vision-nano"]
    assert spec["precision"] == "fp16"
    assert Artifacts(tmp_path, True, sizes=sizes).models["vision"]["precision"] == "fp16"
    owner = Devices("auto", ["vision"], sizes=sizes)
    assert owner.cpu_fallback("vision", tmp_path / "notsosafety-vision-nano.fp16.onnx") is None
    with Scanner.from_pretrained("nano", checks=Checks.only("vision"), device="auto", local_files_only=True) as scanner:
        plan = scanner.plan()
    assert plan["artifacts"]["vision"]["precision"] == "fp16"
    assert "fallback_precision" not in plan["artifacts"]["vision"]


@pytest.mark.parametrize(
    "family,precision,shape",
    [
        ("vision", "int8", [1, 3, 256, 256]),
        ("audio", "fp32", [1, 64, 1008]),
    ],
)
def test_matching_coreml_auto_prefetch_and_verified_compute(
    fake_ort, monkeypatch, tmp_path, family, precision, shape
):
    from notsosafety import Checks, Scanner
    from notsosafety.omni import artifacts

    monkeypatch.setattr(devices.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(devices.platform, "machine", lambda: "arm64")
    stage = "audio_events" if family == "audio" else family
    spec = MANIFEST["models"][f"{family}-small"]
    filename = f"notsosafety-{family}-small.{precision}.onnx"
    pin = spec["files"]["onnx/" + filename]
    profile = _candidate(stage=stage, device="coreml", file=filename, sha256=pin["sha256"], shape=shape)
    verified = []

    def ensure(path, url, info, offline):
        assert offline and url.endswith("/onnx/" + path.name)
        assert info == spec["files"]["onnx/" + path.name]
        if path.suffix == ".onnx":
            verified.append(path)

    monkeypatch.setattr(artifacts, "_ensure", ensure)
    for mode in ("coreml", "auto"):
        with Scanner(
            checks=Checks.only(stage),
            cache_dir=tmp_path,
            local_files_only=True,
            device=mode,
            device_profile=profile,
        ) as scanner:
            verified.clear()
            assert scanner.prefetch()[stage]["precision"] == precision
            assert [path.name for path in verified] == [filename]
            model = scanner.devices.session(family, verified[0], 2, precision=precision)
            feed = {"input": SimpleNamespace(shape=shape)}
            assert model.run(None, feed) == [PROVIDERS["coreml"]]
            report = scanner.devices.report()[stage]
            assert report["precision"] == precision and report["assigned_compute_nodes"] > 0

    fake_ort.assigned = False
    owner = Devices("auto", [family], profile=profile)
    model = owner.session(family, verified[0], 2, precision=precision)
    assert model.run(None, feed) == [PROVIDERS["cpu"]]
    assert owner.report()[stage]["fallback_reason"] == "gpu_execution_failed"


@pytest.mark.parametrize(
    "system,machine,device",
    [
        ("Linux", "x86_64", "cuda"),
        ("Windows", "AMD64", "directml"),
    ],
)
def test_coreml_profiles_are_not_portable_to_other_providers(
    fake_ort, monkeypatch, tmp_path, system, machine, device
):
    monkeypatch.setattr(devices.platform, "system", lambda: system)
    monkeypatch.setattr(devices.platform, "machine", lambda: machine)
    pinned = _FILE.replace("fp16", "int8")
    digest = _VISION["files"]["onnx/" + pinned]["sha256"]
    for candidate in ("coreml", device):
        profile = _candidate(device=candidate, file=pinned, sha256=digest)
        owner = Devices("auto", ["vision"], profile=profile)
        assert owner.plan(["vision"])["vision"]["eligible"] == ["cpu"]
    assert Devices("auto", ["vision"], profile=_candidate(device=device)).plan(["vision"])["vision"][
        "eligible"
    ] == [device, "cpu"]
    forced = Devices(device)
    assert all(
        spec["precision"] == "fp16" for spec in Artifacts(tmp_path, True, devices=forced).models.values()
    )
    assert fake_ort.attempted == []


@pytest.mark.skipif(
    not os.environ.get("NOTSOSAFETY_TEST_DEVICE"),
    reason="Requires a selected real accelerator",
)
def test_live_accelerator_with_mixed_ocr():
    from PIL import Image, ImageDraw, ImageFont

    from notsosafety import Checks, Scanner
    from notsosafety.audio_dsp import encode_wav_pcm16

    np = pytest.importorskip("numpy")
    device = os.environ["NOTSOSAFETY_TEST_DEVICE"]
    image = Image.new("RGB", (640, 200), "white")
    ImageDraw.Draw(image).text(
        (32, 30),
        "HELLO WORLD\nSAFETY CHECK",
        fill="black",
        font=ImageFont.load_default(size=42),
    )
    stream = io.BytesIO()
    image.save(stream, "PNG")
    selection = {
        "vision": device,
        "text": device,
        "audio_events": device,
        "ocr": {"detection": device, "orientation": "cpu", "recognition": device},
    }
    checks = Checks.only("vision", "text", "audio_events", "ocr")
    with Scanner.from_pretrained(
        "small",
        checks=checks,
        device=selection,
        local_files_only=True,
        cache_dir=os.environ.get("NOTSOSAFETY_TEST_CACHE"),
    ) as scanner:
        picture = scanner.scan(stream.getvalue(), text="Hello there!")
        audio = scanner.scan(encode_wav_pcm16(np.zeros(16000, dtype=np.float32)))
    assert not picture.errors and not audio.errors
    assert picture.settings.devices["ocr.orientation"]["device"] == "cpu"
    for stage in ("vision", "text", "ocr.detection", "ocr.recognition"):
        assert picture.settings.devices[stage]["assigned_compute_nodes"] > 0
    assert audio.settings.devices["audio_events"]["assigned_compute_nodes"] > 0
    if device == "coreml":
        assert picture.settings.devices["vision"]["precision"] == "int8"
        assert audio.settings.devices["audio_events"]["precision"] == "fp32"


@pytest.mark.skipif(
    not os.environ.get("NOTSOSAFETY_TEST_DEVICE"),
    reason="Requires a selected real accelerator",
)
def test_live_auto_unmatched_batch_preserves_cpu_graph_and_scores():
    """The fixture exercises dispatch only. It never writes a qualified profile."""
    from PIL import Image

    from notsosafety import Checks, Scanner

    device = os.environ["NOTSOSAFETY_TEST_DEVICE"]
    precision = "int8" if device == "coreml" else "fp16"
    file = f"notsosafety-vision-small.{precision}.onnx"
    digest = _VISION["files"]["onnx/" + file]["sha256"]
    profile = {**_candidate(device=device, file=file, sha256=digest), "host": devices.profile_host()}
    samples = []
    for color in ("navy", "white"):
        png = io.BytesIO()
        Image.new("RGB", (256, 256), color).save(png, "PNG")
        samples.append(png.getvalue())
    options = {
        "checks": Checks.only("vision"),
        "local_files_only": True,
        "cache_dir": os.environ.get("NOTSOSAFETY_TEST_CACHE"),
    }
    with Scanner.from_pretrained("small", device="cpu", **options) as cpu:
        reference = cpu.scan_batch(samples)
    with Scanner.from_pretrained("small", device="auto", device_profile=profile, **options) as scanner:
        accelerated = scanner.scan(samples[0])
        unmatched = scanner.scan_batch(samples)
        # The first image produces eight tiles in one CPU batch. The final tile
        # belongs solely to the second image and matches the one-tile profile.
        strip = io.BytesIO()
        Image.new("RGB", (1536, 256), "blue").save(strip, "PNG")
        mixed = scanner.scan_batch([strip.getvalue(), samples[0]])
        assert [row.settings.devices.vision.device for row in mixed] == ["cpu", device]
        assert [row.settings.devices.vision.precision for row in mixed] == ["int8", precision]
    assert accelerated.settings.devices["vision"]["device"] == device
    assert accelerated.settings.devices["vision"]["precision"] == precision
    for baseline, observed in zip(reference, unmatched, strict=True):
        assert not observed.errors
        assert observed.settings.devices["vision"]["device"] == "cpu"
        assert observed.settings.devices["vision"]["precision"] == "int8"
        assert observed.scores_worst == baseline.scores_worst
        assert observed.flagged == baseline.flagged


@pytest.mark.parametrize("delta", [0.01001, -1.0, float("nan"), float("inf"), None, True])
def test_auto_rejects_drift_against_default_cpu_despite_matching_accelerator_export(fake_ort, delta):
    profile = _candidate(default_cpu_max_abs_diff=delta, max_abs_diff=0.0)
    owner = Devices("auto", ["vision"], profile=profile)
    assert owner.precision("vision", "int8", spec=_VISION) == "int8"


def test_auto_honors_recorded_score_tolerance_and_requires_its_measurement(fake_ort):
    profile = _candidate(default_cpu_max_abs_diff=0.01)
    assert Devices("auto", ["vision"], profile=profile).precision("vision", "int8", spec=_VISION) == "fp16"
    profile["max_score_drift"] = 0.001
    assert Devices("auto", ["vision"], profile=profile).precision("vision", "int8", spec=_VISION) == "int8"
    del profile["routes"][0]["default_cpu_max_abs_diff"]
    assert Devices("auto", ["vision"], profile=profile).precision("vision", "int8", spec=_VISION) == "int8"
    for bad in (None, False, float("nan"), -1, 1.1):
        with pytest.raises(DeviceError):
            Devices("auto", ["vision"], profile={**profile, "max_score_drift": bad})


def test_coreml_large_vision_limits_tiles_and_keeps_their_order(fake_ort, monkeypatch):
    import numpy as np

    monkeypatch.setattr(devices.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(devices.platform, "machine", lambda: "arm64")
    owner = Devices("coreml", ["vision"])
    session = owner.session("vision", "notsosafety-vision-large.int8.onnx", 2, precision="int8")
    sizes = []

    def predict(names, inputs):
        pixels = inputs["pixels"]
        sizes.append(len(pixels))
        return [pixels[:, 0, 0, :2].copy(), pixels[:, 0, 0, 0].copy()]

    monkeypatch.setattr(session.raw, "run", predict)
    rows = np.arange(8, dtype=np.float32)
    pixels = np.broadcast_to(rows[:, None, None, None], (8, 3, 384, 384))
    first, second = session.run(None, {"pixels": pixels})
    assert sizes == [1] * 8
    np.testing.assert_array_equal(first[:, 0], rows)
    np.testing.assert_array_equal(second, rows)
    assert owner.report()["vision"]["device"] == "coreml"

    # Smaller Apple inputs and CPU still use the original batch.
    session.run(None, {"pixels": pixels[:, :, :256, :256]})
    cpu = Devices("cpu", ["vision"]).session("vision", _FILE, 2, precision="int8")
    monkeypatch.setattr(cpu.raw, "run", predict)
    cpu.run(None, {"pixels": pixels})
    assert sizes[-2:] == [8, 8]


@pytest.mark.parametrize(
    ("stage", "shape", "axes"),
    [
        (
            "ocr.detection",
            (1, 3, 192, 640),
            {"DynamicDimension.0": 1, "DynamicDimension.1": 192, "DynamicDimension.2": 640},
        ),
        ("ocr.recognition", (2, 3, 48, 347), {"DynamicDimension.0": 2, "DynamicDimension.1": 347}),
        ("audio_events", (2, 64, 1008), {"batch": 2}),
    ],
)
def test_fixed_coreml_uses_exact_axes_once(fake_ort, monkeypatch, stage, shape, axes):
    monkeypatch.setattr(devices.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(devices.platform, "machine", lambda: "arm64")
    owner = Devices("coreml", [stage], coreml_specialize=True)
    session = owner.session(stage, "input.onnx", 2, precision="fp32")
    feed = {"input": SimpleNamespace(shape=shape)}
    for _ in range(2):
        assert session.run(None, feed) == [PROVIDERS["coreml"]]
        assert fake_ort.inputs is feed
    assert len(fake_ort.attempted) == 2  # dynamic session and a single fixed program
    raw, _ = session._fixed[shape]
    assert all(getattr(raw.options, key) == value for key, value in axes.items())
    assert owner.report()[stage]["coreml_specialized"] is True
    assert owner.plan([stage])[stage]["coreml_shape_limit"] >= 1


def test_fixed_coreml_limits_compilation_including_errors(fake_ort, monkeypatch):
    monkeypatch.setattr(devices.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(devices.platform, "machine", lambda: "arm64")
    owner = Devices("coreml", ["ocr"], coreml_specialize=True)
    session = owner.session("ocr.recognition", "input.onnx", 2, precision="fp32")

    def recognize(width):
        owner.begin()
        assert session.run(None, {"x": SimpleNamespace(shape=(1, 3, 48, width))}) == [PROVIDERS["coreml"]]
        return owner.report()["ocr.recognition"].get("coreml_specialized", False)

    fake_ort.fail = "init"
    assert not recognize(310)
    fake_ort.fail = None
    assert not recognize(310)
    assert not recognize(2048)
    assert all(recognize(width) for width in (311, 312, 313))
    assert not any(recognize(width) for width in range(314, 337))
    assert recognize(311)
    assert len(session._fixed) == 4 and len(fake_ort.attempted) == 5
    assert not devices._fixed_dimensions("ocr.orientation", [1, 3, 48, 192])
    assert not devices._fixed_dimensions("audio_events", [3, 64, 1008])
    assert not devices._fixed_dimensions("ocr.detection", [1, 3, 1280, 1920])
    assert not devices._fixed_dimensions("ocr.recognition", [1, 3, 40, 320])
    with pytest.raises(DeviceError, match="boolean"):
        Devices("cpu", coreml_specialize=1)


def test_coreml_auto_specialization_requires_qualified_shape_and_preserves_cpu_fallback(
    fake_ort, monkeypatch
):
    from notsosafety.omni.media import _OCR_MODELS

    monkeypatch.setattr(devices.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(devices.platform, "machine", lambda: "arm64")
    stage = "ocr.recognition"
    filename, digest = _OCR_MODELS["Rec"]
    profile = _candidate(
        stage=stage,
        shape=[2, 3, 48, 320],
        file=filename,
        sha256=digest,
        device="coreml",
        coreml_specialized=True,
        cpu_p95_ms=44,
        gpu_p95_ms=14,
        default_cpu_max_abs_diff=0.0001,
    )
    feed = {"x": SimpleNamespace(shape=(2, 3, 48, 320))}

    def scanner():
        owner = Devices("auto", ["ocr"], profile=profile)
        session = owner.session(stage, filename, 2, precision="fp32")
        return owner, session

    owner, session = scanner()
    assert session.run(None, feed) == [PROVIDERS["coreml"]]
    assert owner.report()[stage]["coreml_specialized"]
    owner.begin()
    assert session.run(None, {"x": SimpleNamespace(shape=(2, 3, 48, 321))}) == [PROVIDERS["cpu"]]
    assert not owner.report()[stage].get("coreml_specialized")
    assert len(session._fixed) == 1
    owner, session = scanner()
    fake_ort.fail = "init"
    assert session.run(None, feed) == [PROVIDERS["cpu"]]
    assert owner.report()[stage]["fallback_reason"] == "gpu_execution_failed"
    fake_ort.fail = None
    assert session.run(None, feed) == [PROVIDERS["cpu"]]
    profile["routes"][0].pop("default_cpu_max_abs_diff")
    owner, session = scanner()
    assert session.run(None, feed) == [PROVIDERS["cpu"]]
    assert not session._fixed


def test_cli_specialization_is_local_and_opt_in(fake_ort, monkeypatch, capsys):
    from notsosafety.omni.cli import main

    monkeypatch.setattr(devices.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(devices.platform, "machine", lambda: "arm64")
    args = ["plan", "--offline", "--only", "audio_events", "--device", "coreml"]
    assert main(args) == 0
    assert "coreml_shape_limit" not in json.loads(capsys.readouterr().out)["devices"]["audio_events"]
    assert main([*args, "--coreml-specialize"]) == 0
    assert json.loads(capsys.readouterr().out)["devices"]["audio_events"]["coreml_shape_limit"] == 2
    assert not fake_ort.attempted


@pytest.mark.parametrize("with_lengths", [False, True])
def test_audio_base_avoids_expensive_fixed_programs(fake_ort, monkeypatch, with_lengths):
    monkeypatch.setattr(devices.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(devices.platform, "machine", lambda: "arm64")
    stage = "audio_events"
    owner = Devices("coreml", [stage], coreml_specialize=True, sizes={"audio": "base"})
    session = owner.session(stage, "notsosafety-audio-base.fp32.onnx", 2, precision="fp32")
    np = pytest.importorskip("numpy")
    calls = []

    def run(outputs, feed):
        assert feed["mel"].shape == (1, 64, 1008)
        calls.append(outputs)
        sample = feed["mel"][:, 0, 0]
        if with_lengths:
            np.testing.assert_array_equal(feed["valid_frames"], sample + 1)
        else:
            assert "valid_frames" not in feed
        return [sample, -sample]

    monkeypatch.setattr(session.raw, "run", run)
    for batch in (1, 2, 8):
        values = np.arange(batch)
        feed = {"mel": np.broadcast_to(values[:, None, None], (batch, 64, 1008))}
        if with_lengths:
            feed["valid_frames"] = values + 1
        first, second = session.run(["scores", "other"], feed)
        np.testing.assert_array_equal(first, values)
        np.testing.assert_array_equal(second, -values)
    assert calls == [["scores", "other"]] * 11
    assert not session._fixed and len(fake_ort.attempted) == 1
    assert owner.report()[stage]["coreml_specialized"]
    assert owner.plan([stage])[stage]["coreml_shape_limit"] == 1
    assert devices._coreml_shape_limit(stage, filename="notsosafety-audio-base.fp32.onnx") == 1


@pytest.mark.skipif(os.environ.get("NOTSOSAFETY_TEST_DEVICE") != "coreml", reason="Requires Apple silicon")
def test_live_async_coreml_audio_specialization_and_unmatched_batch():
    """Exercise both the compiled shape and CPU fallback on the actual Small graph."""
    import asyncio

    from notsosafety import AsyncScanner, Checks, Scanner
    from notsosafety.audio_dsp import encode_wav_pcm16

    np = pytest.importorskip("numpy")
    samples = 0.2 * np.sin(np.arange(13 * 16000, dtype=np.float32) * (440 * 2 * np.pi / 16000))
    short = encode_wav_pcm16(samples[:16000])
    long = encode_wav_pcm16(samples)
    filename = "notsosafety-audio-small.fp32.onnx"
    profile = _candidate(
        stage="audio_events",
        file=filename,
        sha256=MANIFEST["models"]["audio-small"]["files"]["onnx/" + filename]["sha256"],
        device="coreml",
        shape=[1, 64, 1008],
        coreml_specialized=True,
        cpu_p95_ms=50,
        gpu_p95_ms=16,
        default_cpu_max_abs_diff=0.000001,
    )
    profile["host"] = devices.profile_host()
    opts = {
        "checks": Checks.only("audio_events"),
        "threads": 2,
        "local_files_only": True,
        "cache_dir": os.environ.get("NOTSOSAFETY_TEST_CACHE"),
    }
    with Scanner.from_pretrained("small", device="cpu", **opts) as cpu:
        reference = cpu.scan(short)
        longer = cpu.scan(long)

    async def replay():
        scanner = await AsyncScanner.from_pretrained("small", device="auto", device_profile=profile, **opts)
        async with scanner:
            for payload, expected, fixed in (
                (short, reference, True),
                (long, longer, False),
                (short, reference, True),
            ):
                result = await scanner.scan(payload)
                assert not result.errors and not expected.errors
                entry = result.settings.devices["audio_events"]
                assert entry["device"] == ("coreml" if fixed else "cpu")
                assert entry.get("coreml_specialized", False) == fixed
                assert expected.scores_worst and result.scores_worst == pytest.approx(
                    expected.scores_worst, rel=0, abs=0.01 if fixed else 0
                )
                assert result.decision == expected.decision
                fields = ("label", "action", "source", "start_s", "end_s")
                assert [tuple(f.get(k) for k in fields) for f in result.flagged] == [
                    tuple(f.get(k) for k in fields) for f in expected.flagged
                ]

    asyncio.run(replay())


def test_cli_profile_uses_selected_thread_count(fake_ort, tmp_path, capsys):
    from notsosafety.omni.cli import main

    path = tmp_path / "local.json"
    path.write_text(json.dumps(_candidate(threads=4)), encoding="utf-8")
    args = [
        "plan",
        "--model",
        "small",
        "--offline",
        "--only",
        "vision",
        "--device",
        "auto",
        "--device-profile",
        str(path),
    ]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["devices"]["vision"]["eligible"] == ["cpu"]
    assert main([*args, "--threads", "4"]) == 0
    assert json.loads(capsys.readouterr().out)["devices"]["vision"]["eligible"] == ["cuda", "cpu"]


def _partition_candidate():
    file = "notsosafety-text-small.int8.onnx"
    return {
        **_candidate(
            stage="text",
            file=file,
            sha256=MANIFEST["models"]["text-small"]["files"]["onnx/" + file]["sha256"],
            shape=[1, 32],
            device="coreml",
            coreml_partition="text-small-mlp-int8-v1",
            cpu_p95_ms=45,
            gpu_p95_ms=12,
            assigned_compute_nodes=3,
            timed_batches=143,
            default_cpu_max_abs_diff=0.00002,
            decision_changes=0,
            finding_changes=0,
        ),
        "version": 2,
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"coreml_partition": "unknown"},
        {"timed_batches": 20},
        {"timed_batches": "143"},
        {"assigned_compute_nodes": 0},
        {"assigned_compute_nodes": True},
        {"finding_changes": False},
        {"coreml_partition": None},
        {"shape": [1, 31]},
        {"device": "cuda"},
        {"stage": "vision"},
        {"default_cpu_max_abs_diff": 0.0101},
        {"decision_changes": 1},
        {"finding_changes": 1},
        {"gpu_p95_ms": 50.0},
        {"coreml_specialized": True},
    ],
)
def test_partition_profile_rejects_unmeasured_or_unsafe_changes(fake_ort, monkeypatch, changes):
    monkeypatch.setattr(devices.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(devices.platform, "machine", lambda: "arm64")
    profile = _partition_candidate()
    profile["max_score_drift"] = 0.1
    profile["routes"][0].update(changes)
    assert not Devices("auto", ["text", "vision"], profile=profile)._profile


def test_partition_shapes_are_exact_and_fail_closed(fake_ort, monkeypatch):
    monkeypatch.setattr(devices.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(devices.platform, "machine", lambda: "arm64")
    profile = _partition_candidate()
    assert not Devices("auto", ["text"], profile={**profile, "version": 1})._profile
    assert not Devices("auto", ["text"], profile=profile, sizes=resolve_sizes("large"))._profile
    instances = []

    class Split:
        def __init__(self, name, path, shape, threads):
            assert name == "text-small-mlp-int8-v1"
            assert shape == (1, 32)
            self.closed = self.fail = False
            instances.append(self)

        def run(self, names, feeds):
            assert feeds["input_ids"].shape == (1, 32)
            if self.fail:
                raise RuntimeError("failed")
            return ["hybrid"], 3

        def close(self):
            self.closed = True

    monkeypatch.setattr(devices, "Partition", Split)
    owner = Devices("auto", ["text"], profile=profile)
    assert owner._profile
    assert owner.precision("text", "int8", spec=MANIFEST["models"]["text-small"]) == "int8"
    session = owner.session("text", profile["routes"][0]["file"], 2, precision="int8")

    def run(n):
        owner.begin()
        return session.run(["probs"], {"input_ids": SimpleNamespace(shape=(1, n))})

    assert run(31) == [PROVIDERS["cpu"]]
    assert not instances
    assert run(32) == run(32) == ["hybrid"]
    placement = owner.report()["text"]
    assert placement["coreml_partition"] == "text-small-mlp-int8-v1"
    assert placement["prefix_provider"] == PROVIDERS["cpu"] and placement["assigned_compute_nodes"] == 3
    assert run(33) == [PROVIDERS["cpu"]]
    assert "coreml_partition" not in owner.report()["text"]
    instances[0].fail = True
    assert run(32) == [PROVIDERS["cpu"]]
    assert instances[0].closed and owner.report()["text"]["fallback_reason"] == "gpu_execution_failed"
    assert run(32) == [PROVIDERS["cpu"]]
    assert len(instances) == 1


def test_warmup_prepares_only_reviewed_partitions_and_isolates_cache_failure(fake_ort, monkeypatch, tmp_path):
    from notsosafety.omni.coreml_cache import CacheUnavailable

    monkeypatch.setattr(devices.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(devices.platform, "machine", lambda: "arm64")
    file = "notsosafety-vision-small.int8.onnx"
    candidate = _partition_candidate()
    first = candidate["routes"][0]
    first.update(
        stage="vision",
        file=file,
        sha256=_VISION["files"]["onnx/" + file]["sha256"],
        shape=[1, 3, 256, 256],
        coreml_partition="vision-small-int8-v3",
    )
    candidate["routes"].append({**first, "shape": [2, 3, 256, 256]})
    candidate["routes"].append({**first, "shape": [4, 3, 256, 256], "qualified": False})
    builds = []

    class Split:
        def __init__(self, name, path, shape, threads, *, cache_dir, shared):
            assert cache_dir == tmp_path
            builds.append(shape[0])
            if shape[0] == 2:
                raise CacheUnavailable()
            self.count = 7
            self.cache_status = "reused"

        def run(self, names, feeds):
            return ["assigned"], self.count

        def close(self):
            pass

    monkeypatch.setattr(devices, "Partition", Split)
    owner = Devices("auto", ["vision"], profile=candidate, coreml_cache_dir=tmp_path)
    session = owner.session("vision", file, 2, precision="int8")
    assert not builds
    session.warmup_partitions()
    plan = owner.plan(["vision"])["vision"]["prepared_partitions"]
    assert plan[0]["coreml_cache"] == "reused" and plan[1]["fallback_reason"] == "coreml_cache_unavailable"
    assert session.run(None, _inputs(2)) == [PROVIDERS["cpu"]]
    assert owner.report()["vision"]["fallback_reason"] == "coreml_cache_unavailable"
    owner.begin()
    assert session.run(None, _inputs()) == ["assigned"]
    assert owner.report()["vision"]["coreml_cache"] == "reused"
    assert builds == [1, 2]


def _request_candidate():
    profile = _partition_candidate()
    row = profile["routes"][0]
    row["request_measurement"] = {
        "calibration_sha256": devices._calibration_digest(row),
        "pairs": 21,
        "cpu_ms": 8.0,
        "gpu_ms": 7.8,
        "cpu_p95_ms": 10.4,
        "gpu_p95_ms": 10.0,
        "max_abs_diff": 0.004,
        "incomplete": 0,
        "placement_changes": 0,
        "decision_changes": 0,
        "finding_changes": 0,
        "coverage_changes": 0,
        "source_changes": 0,
        "label_changes": 0,
    }
    return profile


@pytest.mark.parametrize(
    "change",
    [
        {"pairs": 20},
        {"pairs": True},
        {"gpu_ms": 8},
        {"cpu_ms": float("inf")},
        {"gpu_p95_ms": 11},
        {"max_abs_diff": float("nan")},
        {"max_abs_diff": 0.01001},
        {"decision_changes": 1},
        {"coverage_changes": 1},
        {"finding_changes": 1},
        {"source_changes": 1},
        {"placement_changes": 1},
        {"label_changes": 1},
        {"incomplete": False},
        {"calibration_sha256": "0" * 64},
    ],
)
def test_full_request_gate_rejects_failed_or_stale_profile(fake_ort, monkeypatch, change):
    monkeypatch.setattr(devices.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(devices.platform, "machine", lambda: "arm64")
    profile = _request_candidate()
    assert Devices("auto", ["text"], profile=profile)._profile
    profile["routes"][0]["request_measurement"].update(change)
    assert not Devices("auto", ["text"], profile=profile)._profile


def test_automatic_routes_reject_conflicts_and_failed_measurements(fake_ort, monkeypatch):
    monkeypatch.setattr(devices.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(devices.platform, "machine", lambda: "arm64")
    profile = _request_candidate()
    row = profile["routes"][0]
    row["checks"] = {"faster_median": False}
    assert not Devices("auto", ["text"], profile=profile)._profile
    row["checks"] = {"faster_median": True}
    profile["routes"].append({**row, "gpu_ms": 10.1})
    assert not Devices("auto", ["text"], profile=profile)._profile
    profile["routes"][-1]["qualified"] = False
    assert len(Devices("auto", ["text"], profile=profile)._profile) == 1


def test_auto_queue_wait_uses_smaller_request_saving(fake_ort, monkeypatch):
    monkeypatch.setattr(devices.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(devices.platform, "machine", lambda: "arm64")
    profile = _request_candidate()
    owner = Devices("auto", ["text"], profile=profile)
    session = owner.session("text", profile["routes"][0]["file"], 2, precision="int8")
    attempts = []
    owner._gpu = SimpleNamespace(acquire=lambda timeout: attempts.append(timeout))
    owner.begin()
    session.run(["probs"], {"input_ids": SimpleNamespace(shape=(1, 32))})
    assert attempts == pytest.approx([0.0002])
    assert owner.report()["text"]["fallback_reason"] == "gpu_queue_busy"
