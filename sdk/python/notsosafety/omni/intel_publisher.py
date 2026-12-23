"""Build a public signed catalog from the primary feed and an operator-reviewed list."""

from __future__ import annotations

import os
import re
import stat
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from .intelligence import (
    CURATED_LIMIT,
    FOREVER,
    FORMAT,
    LIFETIME,
    MANIFEST_LIMIT,
    MAX_HOSTS,
    checksum,
    decode,
    encode,
    partition,
    read_limited,
    verify_manifest,
)
from .reputation import MAX_FEED_BYTES, _indicator, download

PRIMARY = "https://raw.githubusercontent.com/phishdestroy/destroylist/main/list.txt"
MIN_HOSTS = 100_000
LICENSE = """MIT License

Copyright (c) 2019 PhishDestroy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def generate_key(path):
    """Create a fresh private key exclusively, returning only its public pin."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = Ed25519PrivateKey.generate()
    with os.fdopen(
        os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
    ) as out:
        out.write(key.private_bytes_raw())
    return key.public_key().public_bytes_raw().hex()


def _primary(payload):
    hosts = set()
    rejected = 0
    for number, line in enumerate(payload.decode("utf-8-sig").splitlines(), 1):
        if number > MAX_HOSTS:
            raise ValueError("Feed too large")
        host = line.strip()
        if not host or host.startswith("#"):
            continue
        try:
            if "." not in host or ":" in host or len(host) > 253:
                raise ValueError("Invalid domain")
            _, key = _indicator({"host": host, "verdict": "scam"})
            hosts.add(key)
        except ValueError:
            rejected += 1
    if len(hosts) < MIN_HOSTS or rejected * 1000 > len(hosts):
        raise ValueError("Too few valid hosts or excessive rejected rows")
    return hosts, rejected


def _reviewed(path, now):
    data = decode(read_limited(path, CURATED_LIMIT))
    if (
        set(data) != {"indicators", "remove_hosts"}
        or not isinstance(data["indicators"], list)
        or not isinstance(data["remove_hosts"], list)
        or len(data["indicators"]) > 25000
    ):
        raise ValueError("Invalid curated feed")
    removed = set()
    for host in data["remove_hosts"]:
        if not isinstance(host, str) or "." not in host or ":" in host:
            raise ValueError("Expected a single host")
        removed.add(_indicator({"host": host, "verdict": "scam"})[1])
    rows = {}
    for record in data["indicators"]:
        kind, key = _indicator(record)
        identifier = kind, key.hex()
        expires = record.get("expires_at", FOREVER)
        if (
            record["verdict"] == "clean"
            or identifier in rows
            or type(expires) is not int
            or not 0 < expires <= FOREVER
            or (kind == "host" and key in removed)
        ):
            raise ValueError("Invalid or conflicting curated entry")
        if expires > now:
            rows[identifier] = [kind, key.hex(), record["verdict"], expires]
    encoded = encode(sorted(rows.values()))
    if len(encoded) > CURATED_LIMIT:
        raise ValueError("Curated feed too large")
    return removed, encoded, len(rows)


def _write(path, data):
    # Finish the file before making it visible to readers.
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.chmod(name, 0o644)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


@contextmanager
def _writer(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".publish.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def publish(
    *,
    output,
    private_key,
    curated,
    phishdestroy_file=None,
    network="offline",
    approve_change=False,
):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    output = Path(output).resolve()
    private_key = Path(private_key)
    if network not in ("connected", "local", "offline") or (
        phishdestroy_file is None and network != "connected"
    ):
        raise ValueError("Downloading PhishDestroy requires connected mode")
    for path in (private_key, curated, phishdestroy_file):
        if path is not None and Path(path).resolve().is_relative_to(output):
            raise ValueError("Keep inputs and keys outside the published directory")
    if os.name != "nt" and stat.S_IMODE(private_key.stat().st_mode) & 0o077:
        raise ValueError("Make the private key owner-only")
    key = Ed25519PrivateKey.from_private_bytes(read_limited(private_key, 32))
    public_key = key.public_key().public_bytes_raw().hex()
    with _writer(output):
        manifest = output / "manifest.json"
        previous = None
        if manifest.exists():
            previous = verify_manifest(
                read_limited(manifest, MANIFEST_LIMIT), public_key, current=False
            )
        now = int(time.time())
        if previous and previous["issued"] >= now:
            raise ValueError("Wait for the clock to advance")
        removed, reviewed, count = _reviewed(curated, now)
        if phishdestroy_file is None:
            payload = download(PRIMARY)
            expires = now + LIFETIME
        else:
            expires = min(now, int(Path(phishdestroy_file).stat().st_mtime)) + LIFETIME
            if expires <= now:
                raise ValueError("Stale input file")
            payload = read_limited(phishdestroy_file, MAX_FEED_BYTES)
        hosts, rejected = _primary(payload)
        removed_count = len(hosts.intersection(removed))
        hosts.difference_update(removed)
        if len(hosts) < MIN_HOSTS or (
            previous
            and not approve_change
            and not previous["hosts"] * 0.8 <= len(hosts) <= previous["hosts"] * 1.5
        ):
            raise ValueError("Unexpected change in host count")
        if previous and not approve_change:
            missing = 0
            for digest, size in previous["parts"]:
                data = read_limited(output / (digest + ".bin"), 32 * size)
                if checksum(data) != digest:
                    raise ValueError("Previous release needs repair")
                missing += sum(
                    data[i : i + 32] not in hosts for i in range(0, len(data), 32)
                )
            if missing > max(10, previous["hosts"] // 5):
                raise ValueError("Unexpected turnover in primary feed")
        parts = partition(sorted(hosts))
        doc = {
            "format": FORMAT,
            "issued": now,
            "expires": expires,
            "license": LICENSE,
            "source_sha256": checksum(payload),
            "hosts": len(hosts),
            "rejected": rejected,
            "removed": removed_count,
            "entries": count,
            "curated": checksum(reviewed),
            "parts": [[checksum(chunk), len(chunk) // 32] for chunk in parts],
        }
        envelope = encode({"signed": doc, "signature": key.sign(encode(doc)).hex()})
        verify_manifest(envelope, public_key)
        active = set()
        for chunk in [*parts, reviewed]:
            name = checksum(chunk) + ".bin"
            active.add(name)
            path = output / name
            if (
                not path.is_file()
                or path.stat().st_size != len(chunk)
                or read_limited(path, len(chunk)) != chunk
            ):
                _write(path, chunk)
        _write(output / "LICENSE", LICENSE.encode())
        _write(manifest, envelope)
        # Keep the previous release and allow in-flight clients to finish.
        if previous:
            active.update(digest + ".bin" for digest, _ in previous["parts"])
            active.add(previous["curated"] + ".bin")
        for path in output.glob("*.bin"):
            if (
                re.fullmatch(r"[0-9a-f]{64}\.bin", path.name)
                and path.name not in active
                and path.stat().st_mtime < now - 2 * LIFETIME
            ):
                path.unlink(missing_ok=True)
        return {
            k: doc[k]
            for k in ("issued", "expires", "hosts", "rejected", "removed", "entries")
        }
