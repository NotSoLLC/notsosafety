"""Operator-managed local reputation snapshots. Scans only open read-only SQLite connections."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sqlite3
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from .destinations import parse_url

MAX_FEED_BYTES = 64 * 1024 * 1024
FORMATS = ("json", "domains", "openphish", "phishtank", "urlhaus")
ACTIONS = {
    "malicious": "block",
    "malware": "block",
    "credential_theft": "block",
    "phishing": "block",
    "scam": "review",
    "unwanted_software": "review",
    "clean": None,
}


@dataclass(frozen=True)
class WebRisk:
    """Opt-in Google Web Risk lookup of the host's HTTPS root. Never send a submitted URL."""

    api_key: str = field(repr=False)

    def __post_init__(self):
        if not isinstance(self.api_key, str) or not self.api_key.strip():
            raise ValueError("Missing Web Risk key")

    def lookup(self, host):
        # Send only the normalized hostname. Exclude single-label and private network addresses.
        import ipaddress

        import httpx

        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            if "." not in host or host.endswith((".local", ".internal", ".localhost")):
                return "unknown"
            dest = parse_url(host)
            if host != dest.host:
                raise ValueError("Invalid hostname")
        else:
            if not address.is_global:
                return "unknown"
            if address.version == 6:
                host = "[" + host + "]"
        types = ("MALWARE", "SOCIAL_ENGINEERING", "UNWANTED_SOFTWARE")
        response = httpx.get(
            "https://webrisk.googleapis.com/v1/uris:search",
            params={"uri": "https://" + host + "/", "threatTypes": types},
            headers={"X-Goog-Api-Key": self.api_key},
            follow_redirects=False,
            trust_env=False,
            timeout=1.5,
        )
        response.raise_for_status()
        data = response.json()
        if data == {}:
            return "unknown"
        matches = data["threat"]["threatTypes"]
        if (
            not isinstance(matches, list)
            or not matches
            or not set(matches).issubset(types)
        ):
            raise ValueError("Invalid threat response")
        if "MALWARE" in matches:
            return "malware"
        if "SOCIAL_ENGINEERING" in matches:
            return "phishing"
        return "unwanted_software"


def database_path(cache_dir=None):
    root = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "notsosafety"
    return root / "reputation.sqlite3"


def _key(value):
    return hashlib.sha256(value.encode()).digest()


def _records(payload, fmt):
    text = payload.decode("utf-8-sig")
    if fmt == "json":
        data = json.loads(text)
        if isinstance(data, dict):
            for host, verdict in data.items():
                yield {"host": host, "verdict": verdict}
        elif isinstance(data, list):
            yield from data
        else:
            raise ValueError("Expected an array or hostname mapping")
    elif fmt in ("domains", "openphish"):
        for row in text.splitlines():
            row = row.strip()
            if row and not row.startswith("#"):
                yield (
                    {"host": row, "verdict": "scam"}
                    if fmt == "domains"
                    else {"url": row, "verdict": "phishing"}
                )
    elif fmt == "phishtank":
        for row in csv.DictReader(io.StringIO(text)):
            if row["verified"].lower() == "yes" and row["online"].lower() == "yes":
                yield {"url": row["url"], "verdict": "phishing"}
    elif fmt == "urlhaus":
        for row in csv.reader(
            line for line in io.StringIO(text) if not line.startswith("#")
        ):
            if row and row[3] == "online":
                yield {"url": row[2], "verdict": "malware"}
    else:
        raise ValueError("Unknown feed format")


def _indicator(record):
    keys = set(record) - {"verdict", "expires_at"}
    if len(keys) != 1 or record.get("verdict") not in ACTIONS:
        raise ValueError("Invalid reputation record")
    (kind,) = keys
    value = record[kind]
    if kind == "sha256":
        if not re.fullmatch("[0-9a-fA-F]{64}", value):
            raise ValueError("Invalid URL digest")
        return "url", bytes.fromhex(value)
    if kind not in {"url", "prefix", "host", "subdomains"}:
        raise ValueError("Unknown reputation indicator")
    if kind in {"host", "subdomains"} and any(ch in value for ch in "/?#@"):
        raise ValueError("Expected a hostname")
    dest = parse_url(value)
    if kind == "subdomains" and ("." not in dest.host or ":" in dest.host):
        raise ValueError("Invalid subdomain scope")
    if kind == "prefix" and (dest.query or not dest.path.endswith("/")):
        raise ValueError("A path prefix must end in a slash")
    if kind in {"host", "subdomains"} and dest.port:
        raise ValueError("Unexpected port")
    return kind, _key(dest.host if kind in {"host", "subdomains"} else dest.address)


def _digest(db, source, generation):
    digest = hashlib.sha256()
    rows = db.execute(
        "SELECT kind,key,verdict,expires FROM indicators WHERE source=? AND generation=? "
        "ORDER BY kind,key,verdict",
        (source, generation),
    )
    for kind, key, verdict, expires in rows:
        digest.update(f"{kind}/{key.hex()}/{verdict}/{expires}\n".encode())
    return digest.hexdigest()


MANAGED = ("nss-phishdestroy", "nss-curated")


def _schema(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS feeds(
            source TEXT, generation INTEGER, updated INTEGER, expires INTEGER, count INTEGER,
            sha256 TEXT, digest TEXT, PRIMARY KEY(source,generation));
        CREATE TABLE IF NOT EXISTS indicators(
            source TEXT, generation INTEGER, kind TEXT, key BLOB, verdict TEXT, expires INTEGER,
            PRIMARY KEY(source,generation,kind,key,verdict)) WITHOUT ROWID;
        CREATE INDEX IF NOT EXISTS match ON indicators(generation,kind,key);
    """)


class ReputationDatabase:
    """Keep one previous version per source. Updates commit atomically. No raw URLs are stored."""

    def __init__(self, path=None):
        self.path = Path(path) if path else database_path()

    def update(
        self, payload: bytes, *, source="local", fmt="json", ttl=86400, sha256=None
    ):
        if (
            not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", source)
            or source in MANAGED
            or type(ttl) is not int
            or ttl <= 0
        ):
            raise ValueError("Invalid feed name or lifetime")
        if not payload or len(payload) > MAX_FEED_BYTES:
            raise ValueError("Invalid feed size")
        checksum = hashlib.sha256(payload).hexdigest()
        if sha256 is not None and sha256.lower() != checksum:
            raise ValueError("Feed checksum mismatch")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        now = int(time.time())
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            _schema(db)
            db.execute("BEGIN IMMEDIATE")
            for table in ("feeds", "indicators"):
                db.execute(
                    f"DELETE FROM {table} WHERE source=? AND generation=1", (source,)
                )
                db.execute(f"UPDATE {table} SET generation=1 WHERE source=?", (source,))
            try:
                for i, record in enumerate(_records(payload, fmt)):
                    if i >= 1_000_000:
                        raise ValueError("Too many entries")
                    kind, key = _indicator(record)
                    expires = record.get("expires_at", now + ttl)
                    if type(expires) is not int:
                        raise ValueError("Invalid expiration")
                    if expires > now:
                        db.execute(
                            "INSERT OR REPLACE INTO indicators VALUES(?,0,?,?,?,?)",
                            (
                                source,
                                kind,
                                key,
                                record["verdict"],
                                min(expires, now + ttl),
                            ),
                        )
            except (
                AttributeError,
                TypeError,
                ValueError,
                KeyError,
                IndexError,
                csv.Error,
                RecursionError,
            ):
                raise ValueError("Invalid reputation feed") from None
            (count,) = db.execute(
                "SELECT count(*) FROM indicators WHERE source=? AND generation=0",
                (source,),
            ).fetchone()
            if not count:
                raise ValueError("Refusing to replace a feed with zero active entries")
            db.execute(
                "INSERT INTO feeds VALUES(?,0,?,?,?,?,?)",
                (source, now, now + ttl, count, checksum, _digest(db, source, 0)),
            )
        return self.status()

    def sync_signed(self, *, public_key, directory=None, url=None, network="offline"):
        """Opt into a signed catalog. Never called by a scan."""
        from .intelligence import synchronize

        return synchronize(
            self, public_key=public_key, directory=directory, url=url, network=network
        )

    def verify_signed(self, public_key):
        """Verify both managed feeds with an independently provisioned public key."""
        from .intelligence import verify_database

        return verify_database(self, public_key)

    def rollback(self, source):
        if source in MANAGED:
            raise ValueError("Publish a signed correction to change a managed feed")
        if not self.path.is_file():
            raise ValueError("No local database")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute(
                "SELECT digest FROM feeds WHERE source=? AND generation=1", (source,)
            ).fetchone()
            if not previous or previous[0] != _digest(db, source, 1):
                raise ValueError("No verified previous snapshot")
            for table in ("feeds", "indicators"):
                db.execute(
                    f"DELETE FROM {table} WHERE source=? AND generation=0", (source,)
                )
                db.execute(f"UPDATE {table} SET generation=0 WHERE source=?", (source,))
        return self.status()

    @contextmanager
    def reader(self):
        # One consistent snapshot per scan, including concurrent updates.
        with closing(
            sqlite3.connect(
                self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.5
            )
        ) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("BEGIN")
            yield db

    def status(self, verify=False):
        with self.reader() as db:
            if verify and db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise ValueError("Database integrity check failed")
            feeds = []
            for name, updated, expires, count, sha, digest in db.execute(
                "SELECT source,updated,expires,count,sha256,digest FROM feeds WHERE generation=0 ORDER BY source"
            ):
                if verify and digest != _digest(db, name, 0):
                    raise ValueError("Snapshot contents changed")
                feeds.append(
                    {
                        "source": name,
                        "updated": updated,
                        "expires": expires,
                        "entries": count,
                        "sha256": sha,
                    }
                )
            return {
                "ready": bool(feeds)
                and all(row["expires"] > time.time() for row in feeds),
                "feeds": feeds,
            }

    @staticmethod
    def lookup(db, dest, now):
        labels = dest.host.split(".")
        keys = [("host", dest.host), ("url", dest.address)]
        keys.extend(
            ("subdomains", ".".join(labels[i:])) for i in range(1, len(labels) - 1)
        )
        if dest.path.count("/") > 128:
            raise ValueError("Path depth limit")
        keys.extend(
            ("prefix", dest.authority + dest.path[: i + 1])
            for i, char in enumerate(dest.path)
            if char == "/"
        )
        found = []
        for kind, value in keys:
            found.extend(
                db.execute(
                    "SELECT verdict,kind FROM indicators AS i JOIN feeds AS f USING(source,generation) "
                    "WHERE i.generation=0 AND kind=? AND key=? AND i.expires>? AND f.expires>?",
                    (kind, _key(value), now, now),
                )
            )
        # A host-wide clean entry must never suppress a more specific threat.
        return max(
            found,
            key=lambda row: (
                ACTIONS[row[0]] == "block",
                bool(ACTIONS[row[0]]),
                row[1] == "url",
                row[0],
            ),
            default=(None, None),
        )


def download(url):
    """Explicit operator update only. Never called by a scan. No proxies, redirects or cookies."""
    import httpx

    target = httpx.URL(url)
    if (
        target.scheme != "https"
        or not target.host
        or target.userinfo
        or target.fragment
    ):
        raise ValueError("Expected an HTTPS feed URL")
    deadline = time.monotonic() + 120
    with httpx.stream(
        "GET",
        target,
        follow_redirects=False,
        trust_env=False,
        headers={"Accept-Encoding": "identity"},
        timeout=20,
    ) as response:
        response.raise_for_status()
        if response.headers.get("content-encoding", "identity") != "identity":
            raise ValueError("Expected an uncompressed feed")
        data = bytearray()
        for chunk in response.iter_raw(65536):
            if time.monotonic() > deadline:
                raise TimeoutError("Feed request deadline")
            if len(data) + len(chunk) > MAX_FEED_BYTES:
                raise ValueError("Feed size limit")
            data.extend(chunk)
        return bytes(data)


def update_feed(
    database,
    *,
    network,
    path=None,
    url=None,
    public_key=None,
    signature=None,
    **options,
):
    """Verify optional detached Ed25519 signatures against an operator-pinned public key."""
    if network not in {"local", "offline", "connected"} or (path is None) == (
        url is None
    ):
        raise ValueError("Select one feed source")
    if bool(public_key) != bool(signature):
        raise ValueError("Supply both signature and public key")
    if url is not None and network != "connected":
        raise ValueError("Remote feeds require connected mode")
    if (
        url is not None
        and options.get("fmt", "json") == "json"
        and not (public_key or options.get("sha256"))
    ):
        raise ValueError("Pin a checksum or signature for remote JSON")
    if path is not None:
        with Path(path).open("rb") as stream:
            payload = stream.read(MAX_FEED_BYTES + 1)
    else:
        payload = download(url)
    if public_key:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key))
        key.verify(bytes.fromhex(signature), payload)
    return database.update(payload, **options)
