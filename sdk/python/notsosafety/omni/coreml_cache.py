"""Opt-in local storage for compiled Core ML programs on Apple silicon."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from tempfile import TemporaryDirectory


class CacheUnavailable(RuntimeError):
    """Compilation cache is busy, untrusted or incomplete."""


def _key(graph, name, dimensions, threads, host):
    # ORT's in-memory model key can omit weights. Keep each program in its
    # own directory, even when the graph input and output names are identical.
    digest = hashlib.sha256(graph)
    digest.update(
        json.dumps([name, dimensions, threads, host, "MLProgram", "CPUAndGPU"], sort_keys=True).encode()
    )
    return digest.hexdigest()


def _checksum(folder):
    digest = hashlib.sha256()
    files = 0
    for path in sorted(folder.rglob("*")):
        info = path.lstat()
        if info.st_uid != os.getuid() or info.st_mode & 0o022:
            raise CacheUnavailable()
        if stat.S_ISDIR(info.st_mode):
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise CacheUnavailable()
        files += 1
        digest.update(path.relative_to(folder).as_posix().encode() + b"\0")
        digest.update(info.st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest() if files else None


def _private(folder):
    info = folder.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise CacheUnavailable()


def open_cached(root, key, build):
    """Publish only complete programs. Concurrent scanners can keep using CPU."""
    import fcntl

    folder = Path(root).expanduser().absolute() / "notsosafety-coreml-v1"
    try:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        _private(folder)
        lock = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            entry = folder / key
            if entry.exists() or entry.is_symlink():
                _private(entry)
                marker = entry / "sha256"
                if not stat.S_ISREG(marker.lstat().st_mode) or marker.stat().st_size != 64:
                    raise CacheUnavailable()
                program = entry / "program"
                _private(program)
                if marker.read_text(encoding="ascii") != _checksum(program):
                    raise CacheUnavailable()
                return build(program), "reused"
            # Never block a request behind another process's initial compilation.
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if entry.exists() or entry.is_symlink():
                raise CacheUnavailable()
            with TemporaryDirectory(prefix=".prepare-", dir=folder) as tmp:
                stage = Path(tmp)
                program = stage / "program"
                program.mkdir(mode=0o700)
                session = build(program)
                digest = _checksum(program)
                if digest is None:
                    raise CacheUnavailable()
                (stage / "sha256").write_text(digest, encoding="ascii")
                stage.rename(entry)
                return session, "created"
        finally:
            os.close(lock)
    except (OSError, UnicodeError) as exc:
        raise CacheUnavailable() from exc
