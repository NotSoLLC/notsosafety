"""End-to-end signed intelligence checks with synthetic domains and no external requests."""

import json
import os
import socket
import sqlite3
import time
from types import SimpleNamespace

import httpx
import pytest

from notsosafety import Checks, ReputationDatabase, Scanner
from notsosafety.omni import intel_cli
from notsosafety.omni import intel_publisher as publisher
from notsosafety.omni import intelligence as intel
from notsosafety.omni.cli import main

pytest.importorskip("cryptography")
from cryptography.exceptions import InvalidSignature


@pytest.fixture
def service(tmp_path, monkeypatch):
    key = tmp_path / "signing.key"
    pin = publisher.generate_key(key)
    primary = tmp_path / "primary.txt"
    primary.write_text("bad.test\nBAD.test\nexample.test\n", encoding="utf-8")
    curated = tmp_path / "curated.json"
    curated.write_text(
        json.dumps(
            {
                "indicators": [
                    {"url": "https://shared.test/item", "verdict": "phishing"}
                ],
                "remove_hosts": [],
            }
        )
    )
    folder = tmp_path / "releases"
    now = [int(time.time())]
    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(publisher, "MIN_HOSTS", 1)
    db = ReputationDatabase(tmp_path / "reputation.db")

    def publish(**options):
        now[0] += 1
        return publisher.publish(
            output=folder,
            private_key=key,
            curated=curated,
            phishdestroy_file=primary,
            **options,
        )

    def sync():
        return intel.synchronize(db, public_key=pin, directory=folder)

    return SimpleNamespace(
        key=key,
        pin=pin,
        primary=primary,
        curated=curated,
        folder=folder,
        manifest=folder / "manifest.json",
        now=now,
        db=db,
        publish=publish,
        sync=sync,
    )


def test_offline_publish_and_live_refresh_without_external_requests(
    service, monkeypatch
):
    s = service

    def forbidden(*args, **kwargs):
        pytest.fail("No requests or DNS allowed")

    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    s.db.update(b'{"own.test":"malware"}', source="independent")
    assert s.publish()["hosts"] == 2
    assert s.sync()["changed"]
    assert not s.db.sync_signed(public_key=s.pin, directory=s.folder)["changed"]
    assert s.db.verify_signed(s.pin)["hosts"] == 2
    with Scanner(
        checks=Checks.only("links"), link_provider=s.db, network="offline"
    ) as scanner:
        assert scanner.scan(text="bad.test").decision == "review"
        assert scanner.scan(text="shared.test/item").decision == "block"
        assert scanner.scan(text="shared.test/other").coverage.links.unknown == 1
        assert scanner.scan(text="own.test").decision == "block"
        s.publish()
        assert s.sync()["downloaded"] == 0
        s.primary.write_text("bad.test\nexample.test\nnew.test")
        s.publish()
        assert s.sync()["downloaded"] == 1
        assert scanner.scan(text="new.test").decision == "review"
        s.curated.write_text(
            json.dumps(
                {
                    "indicators": [
                        {
                            "host": "flag.test",
                            "verdict": "malware",
                            "expires_at": s.now[0] + 5,
                        }
                    ],
                    "remove_hosts": ["BAD.test"],
                }
            )
        )
        s.publish(approve_change=True)
        assert s.sync()["changed"]
        assert scanner.scan(text="bad.test").coverage.links.unknown == 1
        assert scanner.scan(text="shared.test/item").coverage.links.unknown == 1
        assert scanner.scan(text="flag.test").decision == "block"
        s.now[0] += 6
        assert scanner.scan(text="flag.test").coverage.links.unknown == 1
        assert s.db.status(verify=True)["ready"]
        s.now[0] += intel.LIFETIME
        assert not scanner.readiness()["ready"]
        assert scanner.scan(text="example.test").decision == "incomplete"
        with pytest.raises(ValueError):
            s.sync()
    for path in [s.db.path, *s.folder.glob("*")]:
        assert b"shared.test" not in path.read_bytes()
        assert s.key.read_bytes() not in path.read_bytes()
    assert "Copyright (c) 2019 PhishDestroy" in (s.folder / "LICENSE").read_text()


def test_manifest_replay_equivocation_and_corruption(service, tmp_path):
    s = service
    s.publish()
    original = s.manifest.read_bytes()
    wrong = publisher.generate_key(tmp_path / "other")
    with pytest.raises(InvalidSignature):
        intel.synchronize(s.db, public_key=wrong, directory=s.folder)
    assert not s.db.path.exists()
    s.sync()
    s.primary.write_text("bad.test\nnew.test")
    s.publish()
    current = s.manifest.read_bytes()
    doc = json.loads(current)["signed"]
    changed = next(
        h
        for h, n in doc["parts"]
        if n and [h, n] not in json.loads(original)["signed"]["parts"]
    )
    chunk = s.folder / (changed + ".bin")
    correct = chunk.read_bytes()
    chunk.write_bytes(bytes(len(correct)))
    with pytest.raises(ValueError, match="checksum"):
        s.sync()
    assert (
        intel.verify_database(s.db, s.pin)["issued"]
        == json.loads(original)["signed"]["issued"]
    )
    chunk.write_bytes(correct)
    s.sync()
    s.manifest.write_bytes(original)
    with pytest.raises(ValueError, match="replay"):
        s.sync()
    bad = json.loads(current)
    bad["signed"]["expires"] += 1
    s.manifest.write_bytes(intel.encode(bad))
    with pytest.raises(InvalidSignature):
        s.sync()
    s.manifest.unlink()
    s.now[0] -= 1
    s.primary.write_text("replacement.test\nnew.test")
    s.publish()
    with pytest.raises(ValueError, match="conflicting"):
        s.sync()
    s.now[0] -= 600
    with pytest.raises(ValueError):
        s.sync()


def test_local_tamper_repair_and_atomic_failure(service):
    s = service
    s.publish()
    s.sync()
    with sqlite3.connect(s.db.path) as conn:
        conn.execute(
            "UPDATE indicators SET verdict='malicious' WHERE source=?", (intel.PHISH,)
        )
    with pytest.raises(ValueError):
        intel.verify_database(s.db, s.pin)
    assert s.sync()["changed"]
    assert intel.verify_database(s.db, s.pin)["verified"]
    for name in intel.MANAGED:
        with pytest.raises(ValueError):
            s.db.update(b'{"unexpected.test":"malicious"}', source=name)
        with pytest.raises(ValueError):
            s.db.rollback(name)
    previous = intel.verify_database(s.db, s.pin)
    s.primary.write_text("bad.test\nanother.test\n")
    s.publish()
    with sqlite3.connect(s.db.path) as conn:
        conn.execute(
            "CREATE TRIGGER reject_commit BEFORE INSERT ON nss_catalog BEGIN SELECT RAISE(ABORT,'stop'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        s.sync()
    assert intel.verify_database(s.db, s.pin) == previous


def test_quality_gate_and_key_protection(service):
    s = service
    s.publish()
    old = s.manifest.read_bytes()
    with pytest.raises(FileExistsError):
        publisher.generate_key(s.key)
    if os.name != "nt":
        assert not s.key.stat().st_mode & 0o077
    for bad in ("", "one.test", "not a valid domain", "malformed\nbad.test"):
        s.primary.write_text(bad)
        with pytest.raises(ValueError):
            s.publish()
        assert s.manifest.read_bytes() == old
    s.primary.write_text("one.test\ntwo.test")
    s.curated.write_text(
        '{"indicators":[{"host":"bad.test","verdict":"clean"}],"remove_hosts":[]}'
    )
    with pytest.raises(ValueError):
        s.publish()
    assert s.manifest.read_bytes() == old
    with pytest.raises(ValueError):
        publisher.publish(
            output=s.key.parent,
            private_key=s.key,
            curated=s.curated,
            phishdestroy_file=s.primary,
        )


def test_connected_publisher_and_scheduled_retry(service, monkeypatch, capsys):
    s = service
    calls = []

    def get(url):
        calls.append(url)
        if len(calls) == 1:
            raise ValueError("sensitive example")
        return b"bad.test\n"

    def wait(seconds):
        assert seconds == 900
        if len(calls) == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(publisher, "download", get)
    monkeypatch.setattr(time, "sleep", wait)
    opts = [
        "intelligence",
        "publish",
        "--private-key",
        str(s.key),
        "--output",
        str(s.folder),
        "--curated",
        str(s.curated),
        "--phishdestroy",
        "--interval",
        "900",
    ]
    assert main(opts) == 2
    assert not calls
    assert main(opts + ["--network", "connected", "--approve-change"]) == 2
    assert main(opts + ["--network", "connected"]) == 0
    assert calls == [publisher.PRIMARY] * 2 and s.manifest.exists()
    assert "sensitive example" not in capsys.readouterr().err


def test_distribution_and_no_untrusted_endpoints(service, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    s = service
    s.publish()
    app = intel_cli.create_distribution(s.folder, s.pin)
    with TestClient(app) as http:
        assert http.get("/ready").status_code == 200
        assert http.get("/LICENSE").text == publisher.LICENSE
        assert http.get("/.publish.lock").status_code == 404
        assert http.get("/signing.key").status_code == 404
        assert http.post("/lookup", json={"host": "bad.test"}).status_code == 405
        calls = []

        def handle(request):
            calls.append(request.url.path)
            assert request.method == "GET" and request.url.host == "updates.test"
            assert (
                not request.url.query
                and not request.content
                and "cookie" not in request.headers
            )
            response = http.get(request.url.path)
            return httpx.Response(
                response.status_code,
                stream=httpx.ByteStream(response.content),
                headers={"Set-Cookie": "ignored=1"},
            )

        original = httpx.Client

        def client(**opts):
            assert not opts["trust_env"] and not opts["follow_redirects"]
            return original(transport=httpx.MockTransport(handle), **opts)

        monkeypatch.setattr(httpx, "Client", client)
        for mode, url in (
            ("offline", "https://updates.test"),
            ("local", "http://updates.test"),
            ("connected", "https://user:pass@updates.test"),
        ):
            with pytest.raises(ValueError):
                intel.synchronize(s.db, public_key=s.pin, url=url, network=mode)
        assert not calls
        args = [
            "intelligence",
            "sync",
            "--url",
            "https://updates.test",
            "--public-key",
            s.pin,
            "--reputation-db",
            str(s.db.path),
            "--interval",
            "300",
        ]
        attempts = []

        def wait(seconds):
            attempts.append(seconds)
            assert len(attempts) <= 2
            assert seconds == 300
            if calls.count("/manifest.json") == 2:
                raise KeyboardInterrupt

        monkeypatch.setattr(time, "sleep", wait)
        assert main(args) == 0
        assert (
            calls[0] == calls[-1] == "/manifest.json"
            and calls.count("/manifest.json") == 2
        )
        count = len(calls)
        assert (
            main(
                [
                    "intelligence",
                    "verify",
                    "--public-key",
                    s.pin,
                    "--reputation-db",
                    str(s.db.path),
                ]
            )
            == 0
        )
        assert len(calls) == count
        chunk_file = next(s.folder.glob("*.bin"))
        previous = chunk_file.read_bytes()
        chunk_file.write_bytes(b"bad")
        assert http.get("/ready").status_code == 503
        assert http.get("/" + chunk_file.name).status_code == 503
        chunk_file.write_bytes(previous)
        s.now[0] += intel.LIFETIME
        assert http.get("/ready").status_code == 503


def test_turnover_gate_and_curation_only_update(service):
    s = service
    s.primary.write_text("\n".join(f"d{i}.test" for i in range(50)))
    s.publish()
    s.sync()
    s.primary.write_text("\n".join(f"e{i}.test" for i in range(50)))
    with pytest.raises(ValueError, match="turnover"):
        s.publish()
    s.publish(approve_change=True)
    assert s.sync()["changed"]
    s.curated.write_text('{"indicators":[],"remove_hosts":[]}')
    s.publish()
    assert s.sync()["downloaded"] == 1
    assert s.db.verify_signed(s.pin)["curated"] == 0


def test_bounded_import_and_non_redirecting_client(service, monkeypatch):
    s = service
    s.publish()
    original = httpx.Client
    for status, payload in (
        (302, b""),
        (200, b"a" * (intel.MANIFEST_LIMIT + 1)),
        (500, b""),
    ):
        calls = []

        def handler(request, calls=calls, status=status, payload=payload):
            calls.append(request.url.path)
            return httpx.Response(
                status,
                headers={"Location": "https://another.test/"},
                stream=httpx.ByteStream(payload),
            )

        monkeypatch.setattr(
            httpx,
            "Client",
            lambda **opts: original(transport=httpx.MockTransport(handler), **opts),
        )
        with pytest.raises(ValueError):
            s.db.sync_signed(
                public_key=s.pin, network="local", url="https://updates.test/feeds/"
            )
        assert calls == ["/feeds/manifest.json"]
        assert not s.db.path.exists()
