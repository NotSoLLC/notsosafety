"""Signed, incremental reputation updates. This module never receives scan inputs."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path

from .reputation import ACTIONS, MANAGED, _digest, _schema

FORMAT = "notsosafety/intelligence/1"
OFFICIAL_FEED_URL = "https://feeds.notsosafety.com"
OFFICIAL_PUBLIC_KEY = "33275495148b87dd43207efacbc281672d4c05a036a17a99030d4617f62d6788"
PARTS = 32
LIFETIME = 86400
MANIFEST_LIMIT = 32768
CURATED_LIMIT = 4 * 1024 * 1024
MAX_HOSTS = 1_000_000
FOREVER = 2**63 - 1  # The feed-level expiration still applies.
PHISH, CURATED = MANAGED


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def _hex(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)


def _unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("Duplicate field")
    return dict(items)


def decode(data):
    return json.loads(data.decode("utf-8"), object_pairs_hook=_unique)


def verify_manifest(data, public_key, *, current=True):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    if len(data) > MANIFEST_LIMIT or not _hex(public_key):
        raise ValueError("Invalid manifest or public key")
    envelope = decode(data)
    doc = envelope["signed"]
    key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key))
    key.verify(bytes.fromhex(envelope["signature"]), encode(doc))
    issued, expires = doc["issued"], doc["expires"]
    now = time.time()
    if (
        doc["format"] != FORMAT
        or type(issued) is not int
        or type(expires) is not int
        or not 0 < issued < expires <= issued + LIFETIME
        or issued > now + 300
        or (current and expires <= now)
        or not doc["license"].startswith("MIT License")
        or not _hex(doc["curated"])
        or type(doc["entries"]) is not int
        or not 0 <= doc["entries"] <= 25000
        or type(doc["hosts"]) is not int
        or not 0 < doc["hosts"] <= MAX_HOSTS
        or len(doc["parts"]) != PARTS
    ):
        raise ValueError("Invalid or expired intelligence manifest")
    total = 0
    for digest, count in doc["parts"]:
        if not _hex(digest) or type(count) is not int or count < 0:
            raise ValueError("Invalid chunk descriptor")
        total += count
    if total != doc["hosts"]:
        raise ValueError("Invalid host count")
    return doc


def partition(keys):
    """Split sorted SHA-256 keys by their high bits to keep unrelated chunks stable."""
    parts = [bytearray() for _ in range(PARTS)]
    for key in keys:
        parts[key[0] * PARTS // 256].extend(key)
    return parts


def read_limited(path, limit):
    with Path(path).open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Size limit exceeded")
    return data


@contextmanager
def _transport(network, directory, url):
    if network not in ("offline", "local", "connected") or (directory is None) == (
        url is None
    ):
        raise ValueError("Select exactly one directory or signed update service")
    if directory is not None:
        yield lambda name, limit: read_limited(Path(directory) / name, limit)
        return
    if network == "offline":
        raise ValueError("Offline mode requires a snapshot directory")
    import httpx

    base = httpx.URL(url)
    if (
        base.scheme != "https"
        or not base.host
        or base.userinfo
        or base.query
        or base.fragment
    ):
        raise ValueError("Expected an HTTPS service URL")
    deadline = time.monotonic() + 180
    with httpx.Client(
        base_url=base,
        follow_redirects=False,
        trust_env=False,
        timeout=20,
        headers={"Accept-Encoding": "identity", "User-Agent": "NotSoSafety-updater/1"},
    ) as client:

        def fetch(name, limit):
            # Names are fixed here or derived only from a verified lowercase digest.
            client.cookies.clear()
            with client.stream("GET", name) as response:
                if (
                    response.status_code != 200
                    or response.headers.get("content-encoding", "identity")
                    != "identity"
                ):
                    raise ValueError("Snapshot unavailable")
                data = bytearray()
                for block in response.iter_raw(65536):
                    if len(data) + len(block) > limit or time.monotonic() > deadline:
                        raise ValueError("Update limit exceeded")
                    data.extend(block)
                return bytes(data)

        yield fetch


def _curated(data, doc):
    if checksum(data) != doc["curated"]:
        raise ValueError("Curated checksum mismatch")
    rows = decode(data)
    if not isinstance(rows, list) or len(rows) != doc["entries"]:
        raise ValueError("Invalid curated count")
    for kind, key, verdict, expiry in rows:
        if (
            kind not in ("host", "subdomains", "url", "prefix")
            or not _hex(key)
            or verdict not in ACTIONS
            or verdict == "clean"
            or type(expiry) is not int
            or not 0 < expiry <= FOREVER
        ):
            raise ValueError("Invalid curated entry")
        yield kind, bytes.fromhex(key), verdict, expiry


def _active_keys(db):
    return [
        row[0]
        for row in db.execute(
            "SELECT key FROM indicators WHERE source=? AND generation=0 AND kind='host' ORDER BY key",
            (PHISH,),
        )
    ]


def _local_curated(db):
    return encode(
        [
            [kind, key.hex(), verdict, expires]
            for kind, key, verdict, expires in db.execute(
                "SELECT kind,key,verdict,expires FROM indicators WHERE source=? AND generation=0 ORDER BY kind,key,verdict",
                (CURATED,),
            )
        ]
    )


def _installed(db):
    return db.execute("SELECT issued, manifest FROM nss_catalog WHERE id=1").fetchone()


def _check_version(old, doc):
    if old:
        issued, manifest = old
        if issued > doc["issued"] or (
            issued == doc["issued"] and decode(manifest)["signed"] != doc
        ):
            raise ValueError("Refused replay or conflicting release")


def _prepare(db):
    _schema(db)
    db.execute(
        "CREATE TABLE IF NOT EXISTS nss_catalog(id INTEGER PRIMARY KEY,issued INTEGER,manifest BLOB)"
    )
    if (
        not _installed(db)
        and db.execute("SELECT 1 FROM feeds WHERE source IN (?,?)", MANAGED).fetchone()
    ):
        raise ValueError("Reserved feed name in use")


def _install(db, raw, doc, keys, rows, old):
    # Hold the write lock only for the local transaction. Existing read-only scans
    # see the previous release until both sources and the sequence commit together.
    db.execute("PRAGMA cache_spill=OFF")
    db.execute("BEGIN IMMEDIATE")
    if _installed(db) != old:
        raise ValueError("Concurrent update, retry")
    db.execute(
        "DELETE FROM indicators WHERE source=? AND generation=0 "
        "AND (kind != 'host' OR verdict != 'scam' OR expires != ?)",
        (PHISH, FOREVER),
    )
    before = set(_active_keys(db))
    after = set(keys)
    db.executemany(
        "DELETE FROM indicators WHERE source=? AND generation=0 AND kind='host' AND key=?",
        ((PHISH, key) for key in before - after),
    )
    db.executemany(
        "INSERT INTO indicators VALUES(?,0,'host',?,'scam',?)",
        ((PHISH, key, FOREVER) for key in sorted(after - before)),
    )
    db.execute("DELETE FROM indicators WHERE source=? AND generation=0", (CURATED,))
    db.executemany(
        "INSERT INTO indicators VALUES(?,0,?,?,?,?)", ((CURATED, *row) for row in rows)
    )
    for source, count, digest in (
        (PHISH, len(keys), checksum(encode(doc["parts"]))),
        (CURATED, len(rows), doc["curated"]),
    ):
        db.execute(
            "INSERT OR REPLACE INTO feeds VALUES(?,0,?,?,?,?,?)",
            (
                source,
                doc["issued"],
                doc["expires"],
                count,
                digest,
                _digest(db, source, 0),
            ),
        )
    if time.time() >= doc["expires"]:
        raise ValueError("Snapshot expired during update")
    db.execute("INSERT OR REPLACE INTO nss_catalog VALUES(1,?,?)", (doc["issued"], raw))


def _matches(db, doc):
    counts = {PHISH: doc["hosts"], CURATED: doc["entries"]}
    feeds = db.execute(
        "SELECT source,updated,expires,count FROM feeds WHERE source IN (?,?) AND generation=0",
        MANAGED,
    ).fetchall()
    if len(feeds) != 2 or any(
        issued != doc["issued"] or expires != doc["expires"] or count != counts[source]
        for source, issued, expires, count in feeds
    ):
        return False
    if db.execute(
        "SELECT 1 FROM indicators WHERE source=? AND generation=0 "
        "AND (kind != 'host' OR verdict != 'scam' OR expires != ?) LIMIT 1",
        (PHISH, FOREVER),
    ).fetchone():
        return False
    parts = partition(_active_keys(db))
    return [[checksum(part), len(part) // 32] for part in parts] == doc[
        "parts"
    ] and checksum(_local_curated(db)) == doc["curated"]


def verify_database(database, public_key):
    """Recheck the installed rules against their signed release, entirely offline."""
    with database.reader() as db:
        old = _installed(db)
        if not old:
            raise ValueError("No signed release installed")
        doc = verify_manifest(old[1], public_key)
        if doc["issued"] != old[0] or not _matches(db, doc):
            raise ValueError("Installed release differs from its signature")
        return {
            "verified": True,
            "issued": doc["issued"],
            "expires": doc["expires"],
            "hosts": doc["hosts"],
            "curated": doc["entries"],
        }


def synchronize(database, *, public_key, directory=None, url=None, network="offline"):
    """Update from a local release or an explicitly selected, operator-trusted HTTPS origin."""
    with _transport(network, directory, url) as fetch:
        raw = fetch("manifest.json", MANIFEST_LIMIT)
        doc = verify_manifest(raw, public_key)
        database.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(database.path, timeout=10)) as db, db:
            _prepare(db)
            old = _installed(db)
            _check_version(old, doc)
            report = {
                "issued": doc["issued"],
                "expires": doc["expires"],
                "hosts": doc["hosts"],
                "curated": doc["entries"],
                "downloaded": 0,
                "changed": False,
            }
            if old and old[0] == doc["issued"] and _matches(db, doc):
                return report
            parts = partition(_active_keys(db))
            keys = []
            for i, (digest, count) in enumerate(doc["parts"]):
                part = bytes(parts[i])
                if checksum(part) != digest:
                    part = fetch(digest + ".bin", count * 32)
                    report["downloaded"] += 1
                if len(part) != count * 32 or checksum(part) != digest:
                    raise ValueError("Chunk checksum mismatch")
                for start in range(0, len(part), 32):
                    key = part[start : start + 32]
                    if key[0] * PARTS // 256 != i or (keys and key <= keys[-1]):
                        raise ValueError("Invalid sorted chunk")
                    keys.append(key)
            data = _local_curated(db)
            if checksum(data) != doc["curated"]:
                data = fetch(doc["curated"] + ".bin", CURATED_LIMIT)
                report["downloaded"] += 1
            rows = list(_curated(data, doc))
            _install(db, raw, doc, keys, rows, old)
            report["changed"] = True
            return report
