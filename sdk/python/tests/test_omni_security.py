"""Offline security and privacy contracts using synthetic, nonfunctional fixtures."""

import asyncio
import hashlib
import io
import json
import socket
import sqlite3
import zipfile

import pytest

from notsosafety import (
    Checks,
    ClamAV,
    FileLimits,
    ReputationDatabase,
    ScanInput,
    Scanner,
)
from notsosafety.omni import artifacts, reputation
from notsosafety.omni.cli import main
from notsosafety.omni.rules import TABLE


def archive(*pairs):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as out:
        for name, value in pairs:
            out.writestr(name, value)
    return data.getvalue()


def check_no_network(*args, **kwargs):
    pytest.fail("unexpected network access")


def test_modes_default_and_aliases(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "urlopen", check_no_network)
    monkeypatch.setattr(socket, "getaddrinfo", check_no_network)
    monkeypatch.setattr(socket.socket, "connect", check_no_network)
    with Scanner() as scanner:
        assert scanner.plan()["network"] == "local"
        assert {"documents", "secrets", "impersonation"} <= scanner.checks.enabled
        assert not {"links", "malware", "whisper"} & scanner.checks.enabled
    for opts in ({"network": "offline"}, {"local_files_only": True}):
        with Scanner(cache_dir=tmp_path, checks=Checks.only("text"), **opts) as scanner:
            assert scanner.plan()["network"] == "offline"
            with pytest.raises(FileNotFoundError):
                scanner.prefetch()
    with pytest.raises(ValueError):
        Scanner(local_files_only=True, network="connected")
    with pytest.raises(ValueError):
        Scanner(network="anything")
    for mode in ("offline", "local"):
        for key, check in (
            ("transcriber", "whisper"),
            ("link_provider", "links"),
            ("malware_provider", "malware"),
        ):
            with pytest.raises(ValueError, match="connected"):
                Scanner(
                    network=mode, checks=Checks.only(check), **{key: check_no_network}
                )
        with Scanner(
            network=mode,
            checks=Checks.only("links", "documents", "impersonation", "secrets"),
            link_provider={"bad.test": "malicious"},
        ) as scanner:
            assert scanner.scan(b"bad.test/path").decision == "block"
            assert (
                scanner.scan(text="3.95 for my_file.txt and 1.23").decision == "clear"
            )
            assert scanner.scan(text="user@bad.test").coverage.links.lookups == 0
            assert (
                scanner.scan(text="bad.test", disable={"links"}).coverage.links.status
                == "disabled"
            )
            assert (
                scanner.scan(text="https://elsewhere.test/").coverage.links.unknown == 1
            )


def test_connected_separate_opt_ins():
    seen = []
    options = {
        "network": "connected",
        "checks": Checks.only("links", "malware"),
        "malware_provider": lambda data: seen.append(data) or {"verdict": "clean"},
        "link_provider": lambda host: seen.append(host) or "phishing",
    }
    with Scanner(**options) as scanner:
        results = scanner.scan_policies(
            b"example",
            text="https://BAD.test/secret?token=1 bad.test/",
            policies=["strict", "relaxed"],
        )
        assert all(r.decision == "review" for r in results.values())
        assert seen == [b"example", "bad.test"]
        assert (
            scanner.scan(
                b"test", text="bad.test", disable={"malware", "links"}
            ).decision
            == "incomplete"
        )
        assert len(seen) == 2


def test_database_scope_expiry_rollback_and_tampering(tmp_path, monkeypatch):
    db = ReputationDatabase(tmp_path / "reputation.db")
    clock = [2_000_000_000]
    monkeypatch.setattr(reputation.time, "time", lambda: clock[0])
    with Scanner(
        checks=Checks.only("links"), network="offline", link_provider=db
    ) as scanner:
        assert not scanner.readiness()["ready"]
        assert scanner.scan(text="example.test").decision == "incomplete"
        assert not db.path.exists()
        snap = json.dumps(
            [
                {"host": "shared.test", "verdict": "clean"},
                {"url": "https://shared.test/Bad", "verdict": "phishing"},
                {
                    "url": "https://shared.test/?to=https://example.test",
                    "verdict": "phishing",
                },
                {"prefix": "shared.test/user/", "verdict": "scam"},
                {"host": "bad.test", "verdict": "malware"},
                {"host": "127.0.0.1", "verdict": "malicious"},
                {"subdomains": "parent.test", "verdict": "malicious"},
                {
                    "host": "short.test",
                    "verdict": "malware",
                    "expires_at": clock[0] + 1,
                },
                {
                    "sha256": hashlib.sha256(b"hash.test/exact").hexdigest(),
                    "verdict": "malicious",
                },
            ]
        ).encode()
        db.update(snap, ttl=60)
        assert scanner.readiness()["ready"] and db.status(verify=True)["ready"]
        assert b"shared.test" not in db.path.read_bytes()
        for text in (
            "SHARED.test/Bad#fragment",
            "shared.test/?to=https://example.test",
            "a.b.parent.test",
            "127.0.0.1",
            "hash.test/exact",
            "bad.test",
        ):
            assert scanner.scan(text=text).decision == "block"
        for text in (
            "shared.test/bad",
            "shared.test/user123/",
            "parent.test",
            "sub.bad.test",
        ):
            assert scanner.scan(text=text).decision == "clear"
        assert scanner.scan(text="shared.test/user/file").decision == "review"
        clock[0] += 2
        assert scanner.scan(text="short.test").coverage.links.unknown == 1
        for bad in (b"[]", b"invalid", b'{"bad.test":"typo"}'):
            with pytest.raises(ValueError):
                db.update(bad)
        assert scanner.scan(text="bad.test").decision == "block"
        db.update(b'{"new.test":"malicious"}')
        assert scanner.scan(text="bad.test").decision == "clear"
        db.rollback("local")
        assert scanner.scan(text="bad.test").decision == "block"
        clock[0] += 60
        assert not scanner.readiness()["ready"]
        assert scanner.scan(text="bad.test").decision == "incomplete"
        with sqlite3.connect(db.path) as conn:
            conn.execute("DELETE FROM indicators")
        with pytest.raises(ValueError):
            db.status(verify=True)


@pytest.mark.parametrize(
    "fmt,payload",
    [
        ("domains", b"bad.test\n"),
        ("openphish", b"https://bad.test/path\n"),
        ("urlhaus", b'# header\n"1","date","https://bad.test/path","online"\n'),
        ("phishtank", b"url,verified,online\nhttps://bad.test/path,yes,yes\n"),
    ],
)
def test_feed_import_modes(fmt, payload, tmp_path, monkeypatch):
    db = ReputationDatabase(tmp_path / "rep")
    calls = []
    monkeypatch.setattr(
        reputation, "download", lambda url: calls.append(url) or payload
    )
    for mode in ("local", "offline"):
        with pytest.raises(ValueError):
            reputation.update_feed(
                db, network=mode, url="https://example.test", fmt=fmt
            )
    assert not calls and not db.path.exists()
    reputation.update_feed(db, network="connected", url="https://example.test", fmt=fmt)
    assert len(calls) == 1
    with Scanner(checks=Checks.only("links"), link_provider=db) as scanner:
        assert scanner.scan(text="bad.test/path").decision == (
            "review" if fmt == "domains" else "block"
        )
    assert len(calls) == 1


def test_signature_pin(tmp_path):
    ed = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")
    key = ed.Ed25519PrivateKey.generate()
    path = tmp_path / "data"
    data = b'{"bad.test":"malicious"}'
    path.write_bytes(data)
    db = ReputationDatabase(tmp_path / "db")
    options = {
        "path": path,
        "network": "offline",
        "public_key": key.public_key().public_bytes_raw().hex(),
        "signature": key.sign(data).hex(),
    }
    assert reputation.update_feed(db, **options)["ready"]
    path.write_bytes(data + b" ")
    from cryptography.exceptions import InvalidSignature

    with pytest.raises(InvalidSignature):
        reputation.update_feed(db, **options)


def test_reputation_cli(tmp_path, capsys):
    db = str(tmp_path / "db")
    payload = tmp_path / "feed"
    payload.write_text('{"bad.test":"malicious"}')
    args = ["--reputation-db", db]
    assert (
        main(
            [
                "reputation",
                "update",
                "--file",
                str(payload),
                "--network",
                "offline",
                *args,
            ]
        )
        == 0
    )
    assert (
        main(["reputation", "update", "--file", str(payload), "--sha256", "bad", *args])
        == 1
    )
    assert main(["reputation", "verify", *args]) == 0
    assert main(["ready", *args]) == 0
    capsys.readouterr()
    assert (
        main(
            [
                "scan",
                "--only",
                "links",
                *args,
                "--offline",
                "--text",
                "bad.test",
                "--json",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert json.loads(out)["decision"] == "block" and "bad.test" not in out


@pytest.mark.parametrize(
    "text",
    [
        "discord-login.test",
        "dіscord.test",
        "xn--dscord-pvf.test",
        "micros0ft.test",
        "paypaI.test",
        "discrod.test",
        "[discord.com](https://example.test)",
        "discord.com.example.test",
    ],
)
def test_impersonation_is_local_review(text):
    with Scanner(checks=Checks.only("impersonation")) as scanner:
        r = scanner.scan(text=text)
        assert r.decision == "review" and r.flagged[0].source == "prompt"
        assert text not in json.dumps(r.to_dict())
        assert (
            scanner.scan(
                text="https://support.discord.com/ https://steamcommunity.com/"
            ).decision
            == "clear"
        )


@pytest.mark.parametrize(
    "secret,label",
    [
        ("-----BEGIN RSA PRIVATE KEY-----", "private_key"),
        ("ghp_" + "x" * 36, "api_key"),
        ("api_key=" + "z" * 24, "assignment"),
        ("ASIA" + "X" * 16, "access_key_id"),
        ("M" + "x" * 23 + "." + "x" * 6 + "." + "x" * 32, "discord_token"),
        (
            "https://discord.com/api/webhooks/" + "1" * 18 + "/" + "x" * 64,
            "discord_webhook",
        ),
        ("Bearer " + "Q" * 24, "bearer"),
        ("seed phrase: " + "word " * 12, "recovery_phrase"),
        ("postgres://user:fakepassword@host.test", "credentials"),
    ],
)
def test_private_evidence(secret, label):
    with Scanner(checks=Checks.only("secrets")) as scanner:
        result = scanner.scan(text=secret)
        assert result.decision in ("review", "block")
        assert any(hit.label == "secrets/" + label for hit in result.flagged)
        assert secret not in repr(result) and secret not in json.dumps(result.to_dict())


def test_document_utf8_at_detection_boundary():
    with Scanner(checks=Checks.only("documents", "secrets")) as scanner:
        text = "a" * 8191 + "【 " + "ghp_" + "x" * 36
        result = scanner.scan(text.encode(), filename="private.txt")
        assert result.decision == "block"
        assert result.coverage.secrets.matches == 1


def test_documents_links_and_secrets_no_leakage(tmp_path):
    token = "ghp_" + "x" * 36
    xml = b"<r><p><t>bad.</t><t>test/path</t></p></r>"
    docs = archive(
        ("[Content_Types].xml", b"<Types/>"),
        ("word/document.xml", xml),
        (
            "word/_rels/document.xml.rels",
            b'<r><Relationship TargetMode="External" Target="https://bad.test/secret"/></r>',
        ),
        ("word/extra.txt", token.encode()),
    )
    with Scanner(
        checks=Checks.only("file_safety", "links", "secrets", "documents"),
        link_provider={"bad.test": "malicious"},
    ) as scanner:
        results = scanner.scan_batch(
            [
                ScanInput(value=b"bad.test"),
                ScanInput(value=archive(("private.docx", docs))),
            ]
        )
        assert all(r.decision == "block" for r in results)
        assert {h.source for h in results[1].flagged} == {
            "document_link",
            "document_text",
        }
        assert results[1].coverage.secrets.matches == 1
        assert not any(
            x in json.dumps(results[1].to_dict())
            for x in ("bad.test", token, "private.docx")
        )
        assert (
            scanner.scan(docs, disable={"documents"}).coverage.links.status
            == "not_applicable"
        )
    with Scanner(
        checks=Checks.only("documents"), file_limits=FileLimits(max_document_chars=2)
    ) as scanner:
        assert scanner.scan(b"more").decision == "incomplete"
        assert scanner.scan(b"7z\xbc\xaf\x27\x1c").decision == "incomplete"


def test_pdf_contents_and_uri():
    pdf = pytest.importorskip("pypdf")
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    doc = pdf.PdfWriter()
    page = doc.add_blank_page(100, 100)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {NameObject("/F1"): doc._add_object(font)}
            )
        }
    )
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf (bad.test) Tj ET")
    page[NameObject("/Contents")] = doc._add_object(stream)
    doc.add_uri(0, "https://bad.test/link", [0, 0, 20, 20])
    buf = io.BytesIO()
    doc.write(buf)
    with Scanner(
        checks=Checks.only("documents", "links"),
        link_provider={"bad.test": "malicious"},
    ) as scanner:
        r = scanner.scan(buf.getvalue())
        assert r.decision == "block"
        assert {h.source for h in r.flagged} == {"document_link", "document_text"}
        assert "bad.test" not in json.dumps(r.to_dict())


def test_embedded_image_and_text_moderation(monkeypatch):
    image = pytest.importorskip("PIL.Image")
    pytest.importorskip("numpy")
    buf = io.BytesIO()
    image.new("RGB", (48, 48)).save(buf, "PNG")
    data = archive(("a.png", buf.getvalue()), ("b.txt", b"hello"))
    with Scanner(
        checks=Checks.only("documents", "vision", "text"), network="offline"
    ) as scanner:
        monkeypatch.setattr(
            scanner.models,
            "vision",
            lambda _: {"vision/medium/photo": 1.0, "vision/violence/gore": 1.0},
        )
        monkeypatch.setattr(
            scanner.models,
            "text",
            lambda _: {
                **{k: 0.0 for k in TABLE if k.startswith("text/")},
                "text/scam/phishing": 1.0,
            },
        )
        result = scanner.scan(data)
        assert {h.source for h in result.flagged} == {"document_image", "document_text"}
        assert (
            result.coverage.vision.scored
            == result.coverage.documents.images_checked
            == 1
        )
        assert not result.errors


def test_antivirus_availability_and_early_block(tmp_path, monkeypatch):
    with Scanner(
        checks=Checks.only("malware"),
        malware_provider=ClamAV(socket_path=str(tmp_path / "missing")),
    ) as scanner:
        assert not scanner.readiness()["ready"]
        assert scanner.scan(b"benign").decision == "incomplete"
        assert scanner.malware_provider.max_bytes == scanner.file_limits.max_input_bytes
    with Scanner(
        checks=Checks.only("malware", "file_safety", "documents"),
        network="connected",
        malware_provider=lambda data: {"verdict": "malicious"},
    ) as scanner:
        monkeypatch.setattr(
            "notsosafety.omni.files.inspect_file",
            lambda *a, **kw: pytest.fail("parsed"),
        )
        r = scanner.scan(b"benign")
        assert r.decision == "block" and r.coverage.documents.status == "stopped"


def test_server_policy_is_operator_only(tmp_path):
    pytest.importorskip("fastapi")
    import httpx

    from notsosafety.omni.server import create_app

    async def run():
        with Scanner(
            checks=Checks.only("documents", "links", "secrets"),
            network="offline",
            link_provider={"bad.test": "malicious"},
        ) as scanner:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=create_app(scanner)),
                base_url="http://local.test",
            ) as client:
                assert (await client.get("/ready")).status_code == 200
                assert (
                    await client.post(
                        "/v1/scan", json={"text": "hello", "network": "connected"}
                    )
                ).status_code == 422
                result = await client.post(
                    "/v1/scan", files={"file": ("text.txt", b"bad.test")}
                )
                assert result.json()["decision"] == "block"
                assert "bad.test" not in result.text

    asyncio.run(run())


def test_web_risk_is_double_opt_in_and_host_only(monkeypatch):
    import httpx

    from notsosafety import WebRisk

    calls = []

    def lookup(url, **opts):
        calls.append((url, opts))
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            json={"threat": {"threatTypes": ["SOCIAL_ENGINEERING"]}},
        )

    monkeypatch.setattr(httpx, "get", lookup)
    key = "test-credential"
    provider = WebRisk(key)
    assert key not in repr(provider)
    with pytest.raises(ValueError, match="connected"):
        Scanner(checks=Checks.only("links"), link_provider=provider)
    with Scanner(
        network="connected",
        checks=Checks.only("links", "secrets"),
        link_provider=provider,
    ) as s:
        result = s.scan(text="https://Bad.test/a?token=hello#fragment")
        assert result.decision == "review" and len(calls) == 1
        assert calls[0][1]["params"]["uri"] == "https://bad.test/"
        assert (
            calls[0][1]["follow_redirects"] is False
            and calls[0][1]["trust_env"] is False
        )
        assert key not in json.dumps(result.to_dict())
        s.scan(text="https://127.0.0.1/private localhost.local")
        secret = "ghp_" + "t" * 40
        blocked = s.scan(text="bad.test " + secret)
        assert (
            blocked.decision == "block"
            and blocked.coverage.links.reason == "sensitive_input"
        )
        restricted = s.scan(text="https://user:secret@bad.test", disable={"secrets"})
        assert restricted.coverage.secrets.status == "disabled"
        assert restricted.coverage.links.reason == "sensitive_input"
        assert restricted.decision == "incomplete"
        assert len(calls) == 1


def test_updater_uses_its_own_explicit_schedule(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setenv("TEST_FEED", "https://feeds.test/example")
    monkeypatch.setattr(
        reputation, "download", lambda url: calls.append(url) or b"bad.test"
    )
    args = [
        "reputation",
        "update",
        "--format",
        "domains",
        "--url-env",
        "TEST_FEED",
        "--reputation-db",
        str(tmp_path / "db"),
        "--interval",
        "3600",
    ]
    assert main(args) == 2 and not calls

    def finish(seconds):
        assert seconds == 3600
        raise KeyboardInterrupt

    monkeypatch.setattr("notsosafety.omni.cli.time.sleep", finish)
    assert main([*args, "--network", "connected"]) == 0
    assert calls == ["https://feeds.test/example"]


def test_no_mask_or_preview_echo_on_secret(monkeypatch):
    with Scanner(
        network="offline", checks=Checks.only("text", "secrets"), censor={"ip_address"}
    ) as s:
        monkeypatch.setattr(
            s.models, "text", lambda _: {k: 0 for k in TABLE if k.startswith("text/")}
        )
        token = "ghp_" + "t" * 40
        result = s.scan(text="hello " + token)
        assert result.censored_text is None and result.coverage.censor.status == "error"
        assert token not in repr(result)


def test_archive_image_ocr_qr_and_size_budget(monkeypatch):
    image = pytest.importorskip("PIL.Image")
    from notsosafety.omni.media import Frame, MediaResult

    buf = io.BytesIO()
    pixels = image.new("RGB", (20, 20))
    pixels.save(buf, "PNG")
    data = archive(("private.png", buf.getvalue()))
    checks = Checks.only("documents", "links", "secrets", "ocr", "qr_code")
    with Scanner(
        network="offline", checks=checks, link_provider={"bad.test": "malicious"}
    ) as s:
        frame = Frame(0, 0, pixels, "ghp_" + "z" * 36, ("https://bad.test",))
        monkeypatch.setattr(
            s.media,
            "read",
            lambda *a, **kw: MediaResult(
                "image", frames=(frame,), coverage={"ocr": "ran", "qr_code": "ran"}
            ),
        )
        monkeypatch.setattr(
            s.models, "text", lambda _: {k: 0 for k in TABLE if k.startswith("text/")}
        )
        result = s.scan(data)
        assert {hit.source for hit in result.flagged} == {"document_ocr", "document_qr"}
        assert all(hit.image == 1 for hit in result.flagged)
        assert "bad.test" not in str(result)
    with Scanner(
        network="offline",
        checks=checks,
        link_provider={},
        file_limits=FileLimits(max_document_pixels=399),
    ) as s:
        result = s.scan(data)
        assert (
            result.decision == "incomplete"
            and result.coverage.documents.reason == "max_document_pixels"
        )
