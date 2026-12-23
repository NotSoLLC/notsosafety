"""Offline cache and warmup contracts."""

from __future__ import annotations

import json
import os

import pytest

from notsosafety.omni.coreml_cache import CacheUnavailable, _key, open_cached

pytestmark = pytest.mark.skipif(os.name != "posix", reason="The Core ML cache uses POSIX directory locks")


def test_cache_key_pins_model_version_host_and_shape():
    parts = [b"model", "partition", {"batch": 1}, 2, {"runtime": "a", "machine": "b"}]
    key = _key(*parts)
    assert key == _key(*parts[:4], {"machine": "b", "runtime": "a"})
    for i, value in enumerate([b"changed", "version2", {"batch": 4}, 4, {"runtime": "c", "machine": "b"}]):
        other = parts.copy()
        other[i] = value
        assert key != _key(*other)


def _build(folder):
    path = folder / "model"
    if path.exists():
        return path.read_bytes()
    path.write_bytes(b"original")
    # Model a private compiler output even when the runner uses umask 0002.
    path.chmod(0o600)
    return b"original"


def test_compilation_published_only_once(tmp_path):
    assert open_cached(tmp_path, "key", _build) == (b"original", "created")
    assert open_cached(tmp_path, "key", _build) == (b"original", "reused")
    assert open_cached(tmp_path, "other", _build) == (b"original", "created")
    root = tmp_path / "notsosafety-coreml-v1"
    assert root.stat().st_mode & 0o077 == 0
    assert sorted(p.name for p in root.iterdir()) == ["key", "other"]


@pytest.mark.parametrize("corruption", ["change", "remove", "link", "marker", "program", "writable", "permissions"])
def test_corrupt_or_unsafe_program_is_never_loaded(tmp_path, corruption):
    open_cached(tmp_path, "key", _build)
    entry = tmp_path / "notsosafety-coreml-v1" / "key"
    target = entry / "program" / "model"
    if corruption == "change":
        target.write_bytes(b"modified")
    elif corruption == "remove":
        target.unlink()
    elif corruption == "link":
        target.rename(entry / "other")
        target.symlink_to(entry / "other")
    elif corruption == "marker":
        (entry / "sha256").unlink()
    elif corruption == "program":
        target.parent.rename(entry / "elsewhere")
        target.parent.symlink_to(entry / "elsewhere", target_is_directory=True)
    elif corruption == "writable":
        target.chmod(0o660)
    else:
        entry.chmod(0o755)
    with pytest.raises(CacheUnavailable):
        open_cached(tmp_path, "key", lambda _: pytest.fail("Unverified cache loaded"))


def test_failed_and_concurrent_cache_writes_do_not_leave_partial_program(tmp_path):
    def fail(path):
        _build(path)
        with pytest.raises(CacheUnavailable):
            open_cached(tmp_path, "key", _build)
        raise RuntimeError("provider failed")

    with pytest.raises(RuntimeError, match="provider failed"):
        open_cached(tmp_path, "key", fail)
    assert not list((tmp_path / "notsosafety-coreml-v1").iterdir())
    assert open_cached(tmp_path, "key", _build) == (b"original", "created")


def test_cache_not_used_by_cpu_or_unprofiled_plan(tmp_path, capsys):
    from notsosafety.omni.cli import main

    directory = tmp_path / "private"
    for command in ("plan", "warmup"):
        assert (
            main([command, "--only", "file_safety", "--coreml-cache-dir", str(directory), "--offline"]) == 0
        )
        data = capsys.readouterr().out
        assert json.loads(data)["devices"] == {}
        assert str(directory) not in data
    assert not directory.exists()
