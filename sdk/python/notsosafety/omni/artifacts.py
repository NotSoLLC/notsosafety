"""Pinned model revisions and policy calibration for each local bundle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.request import urlopen

MANIFEST = json.loads(Path(__file__).with_name("bundles.json").read_text(encoding="utf-8"))
_TABLES = json.loads(Path(__file__).with_name("thresholds.json").read_text(encoding="utf-8"))


def resolve_sizes(bundle="small", *, vision=None, text=None, audio_events=None):
    """Canonicalize a bundle and overrides before selecting files or thresholds."""
    if not isinstance(bundle, str) or bundle not in MANIFEST["bundles"]:
        raise ValueError(f"Unsupported bundle {bundle!r}. Choose nano, small or large.")
    sizes = MANIFEST["bundles"][bundle].copy()
    for family, requested in (("vision", vision), ("text", text), ("audio", audio_events)):
        if requested is None:
            continue
        aliases = MANIFEST["aliases"].get(family, {})
        size = aliases.get(requested, requested) if isinstance(requested, str) else None
        if not size or f"{family}-{size}" not in MANIFEST["models"]:
            option = "audio_events" if family == "audio" else family
            raise ValueError(f"Unsupported {option} size {requested!r}")
        sizes[family] = size
    return sizes


def threshold_table(sizes=None):
    """Combine only the calibration tables for the three selected checkpoints."""
    if sizes is None:
        sizes = resolve_sizes()
    return {
        label: rule for family, size in sizes.items() for label, rule in _TABLES[f"{family}-{size}"].items()
    }


def model_specs(sizes=None, devices=None):
    """Select one graph per family. No runtime initialization or I/O here."""
    if sizes is None:
        sizes = resolve_sizes()
    models = {}
    for family, size in sizes.items():
        spec = MANIFEST["models"][f"{family}-{size}"]
        precision = spec["precision"]
        if devices is not None:
            precision = devices.precision(family, precision, spec=spec)
        files = {
            name: file
            for name, file in spec["files"].items()
            if not name.endswith(".onnx") or name.endswith(f".{precision}.onnx")
        }
        if sum(name.endswith(".onnx") for name in files) != 1:
            raise ValueError(f"No unique {precision} graph for {family}-{size}")
        models[family] = {**spec, "size": size, "precision": precision, "files": files}
    return models


MODELS = model_specs()


def _copy_verified(source, spec, destination=None):
    digest = hashlib.sha256()
    size = 0
    while chunk := source.read(1024 * 1024):
        size += len(chunk)
        if size > spec["size"]:
            return False
        digest.update(chunk)
        if destination is not None:
            destination.write(chunk)
    return size == spec["size"] and digest.hexdigest() == spec["sha256"]


def _ensure(path: Path, url: str, spec: dict, offline: bool) -> None:
    if path.is_file() and path.stat().st_size == spec["size"]:
        with path.open("rb") as stream:
            if _copy_verified(stream, spec):
                return
    if offline:
        raise FileNotFoundError(f"Missing or corrupt {path.name}. Run prefetch() online first.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        pending = Path(temp.name)
    try:
        with urlopen(url, timeout=90) as source, pending.open("wb") as stream:
            if not _copy_verified(source, spec, stream):
                raise OSError(f"Unexpected size or checksum for {path.name}")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


class Artifacts:
    def __init__(self, cache_dir: str | Path | None, local_files_only: bool, *, sizes=None, devices=None):
        self.root = (
            Path(cache_dir).expanduser() if cache_dir is not None else Path.home() / ".cache" / "notsosafety"
        )
        self.offline = local_files_only
        self.models = MODELS if sizes is None and devices is None else model_specs(sizes, devices)
        self._devices = devices
        self._ready = {}
        self._lock = Lock()

    def resolve(self, family: str) -> Path:
        with self._lock:
            if family not in self._ready:
                model = self.models[family]
                revision = model["revision"]
                root = self.root / family / revision
                base = f"https://huggingface.co/{model['repo']}/resolve"
                for name, spec in model["files"].items():
                    # Auto must be able to use the ordinary CPU export for unqualified
                    # shapes and failed placements, even if the accelerator file is absent.
                    fallback = getattr(self._devices, "cpu_fallback", None)
                    sibling = fallback(family, root / name) if fallback else None
                    if sibling:
                        path, _, cpu_spec = sibling
                        _ensure(path, f"{base}/{revision}/onnx/{path.name}", cpu_spec, self.offline)
                    # Text publishes the same descriptor at config.json in a later
                    # revision. Keep the original cache path and checksum for offline use.
                    source = spec.get("source", f"{revision}/{name}")
                    try:
                        _ensure(root / name, f"{base}/{source}", spec, self.offline)
                    except OSError:
                        if not sibling:
                            raise
                        self._devices.unavailable(family)
                self._ready[family] = root
            return self._ready[family]
