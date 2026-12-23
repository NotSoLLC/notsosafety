"""Attachment and hostname checks without a model cache or network access."""

import io
import json
import socket
import stat
import time
from unittest.mock import Mock

import pytest

from notsosafety.omni.files import (
    ClamAV,
    FileLimits,
    check_links,
    detect_type,
    inspect_file,
    scan_malware,
)


@pytest.mark.parametrize(
    ("header", "mime"),
    [
        (b"\x89PNG\r\n\x1a\n", "image/png"),
        (b"GIF89a", "image/gif"),
        (b"\xff\xd8\xff", "image/jpeg"),
        (b"RIFF1234WEBP", "image/webp"),
        (b"RIFF1234WAVE", "audio/wav"),
        (b"OggS\x01OpusHead", "audio/ogg"),
        (b"\0\0\0\x18ftypM4A ", "audio/mp4"),
        (b"\0\0\0\x18ftypisom", "video/mp4"),
        (b"\x1aE\xdf\xa3webm", "video/webm"),
        (b"\0\0\0\x18ftypqt  ", "video/quicktime"),
        (b"\0\xff", "application/octet-stream"),
    ],
)
def test_detect_type_without_decoders(header, mime):
    assert detect_type(header) == mime


def test_identity_uses_bytes_and_handles_aliases_without_file_access():
    jpeg = b"\xff\xd8\xff"
    coverage, findings = inspect_file(jpeg, "/fake/a.JPEG", "image/jpg; charset=binary")
    assert not findings and coverage["hints"] == {"extension": "match", "mime": "match"}
    assert inspect_file(jpeg)[0]["hints"] == {"extension": "unavailable", "mime": "unavailable"}
    coverage, findings = inspect_file(jpeg, "fake.pdf")
    assert coverage["verdict"] == "suspicious" and findings[0]["action"] == "review"
    coverage, findings = inspect_file(b"MZ", "private.jpg", "image/jpeg")
    assert findings[0]["action"] == "block" and "private" not in json.dumps([coverage, findings])
    assert inspect_file(b"MZ", "a.exe")[1][0]["action"] == "review"
    assert inspect_file(b"\x00")[0]["verdict"] == "incomplete"


def archive(*entries):
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for name, data in entries:
            output.writestr(name, data)
    return buf.getvalue()


def test_archive_traversal_links_and_executables_no_names_in_result():
    import zipfile

    link = zipfile.ZipInfo("private-link")
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    data = archive(
        ("../private", "name"), ("C:\\private", "name"), (link, "../../private"), ("private.png", b"MZ")
    )
    coverage, findings = inspect_file(data)
    assert coverage["verdict"] == "suspicious"
    assert [f["label"] for f in findings] == [
        "file_safety/unsafe_path",
        "file_safety/unsafe_path",
        "file_safety/unsafe_link",
        "file_safety/disguised_executable",
    ]
    assert all(f["action"] == "block" for f in findings)
    assert "private" not in json.dumps([coverage, findings])


def test_document_aliases_macro_and_ordinary_archive():
    doc = archive(("[Content_Types].xml", b""), ("word/vbaProject.bin", b"example"))
    mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    coverage, findings = inspect_file(doc, "a.docx", mime)
    assert coverage["hints"] == {"extension": "match", "mime": "match"}
    assert findings[0]["label"] == "file_safety/office_macro"
    coverage, findings = inspect_file(archive(("hello.txt", b"hello")), "a.docx", mime)
    assert coverage["hints"] == {"extension": "mismatch", "mime": "mismatch"}


def test_nested_zip_budgets_and_ratio():
    inner = archive(("inside.txt", b"hello!"))
    outer = archive(("inside.zip", inner), ("z.txt", "ok"))
    coverage, findings = inspect_file(outer)
    assert not findings and coverage["entries_seen"] == coverage["entries_inspected"] == 3
    assert coverage["expanded_bytes"] == len(inner) + 8
    for field, limit in [
        ("max_entries", 2),
        ("max_member_bytes", 10),
        ("max_depth", 0),
        ("max_expanded_bytes", len(inner) + 7),
        ("max_input_bytes", 5),
    ]:
        coverage, _ = inspect_file(outer, limits=FileLimits(**{field: limit}))
        assert coverage["reason"] == field
        assert coverage["observed"] > coverage["limit"] == limit
        assert coverage["status"] == "error" and coverage["verdict"] == "incomplete"
    data = archive(("repeat", b"a" * 1000))
    coverage, findings = inspect_file(data, limits=FileLimits(max_ratio=2))
    assert coverage["status"] == "ran" and coverage["verdict"] == "suspicious"
    assert findings[0]["label"] == "file_safety/compression_ratio"


def test_archive_failures_preserve_other_findings_and_count_entries():
    data = bytearray(archive(("../a", "hello"), ("hidden", "hidden"), ("z", b"ok")))
    # Mark only the second entry as encrypted in its central directory.
    index = data.index(b"PK\x01\x02", data.index(b"PK\x01\x02") + 1)
    data[index + 8] |= 1
    coverage, findings = inspect_file(bytes(data))
    assert coverage["status"] == "error" and coverage["reason"] == "encrypted_member"
    assert coverage["entries_seen"] == 3 and coverage["entries_inspected"] == 2
    assert findings[0]["action"] == "block"
    assert inspect_file(b"PK\x03\x04")[0]["reason"] == "unreadable_archive"
    assert inspect_file(b"7z\xbc\xaf'\x1c")[0]["reason"] == "unsupported_format"
    coverage, _ = inspect_file(bytes(data), limits=FileLimits(timeout_s=0.000001))
    assert coverage["reason"] == "timeout_s"


def test_pdf_features_and_encryption_are_independent():
    pypdf = pytest.importorskip("pypdf")
    from pypdf.generic import DictionaryObject, NameObject

    writer = pypdf.PdfWriter()
    writer.add_blank_page(100, 100)
    writer.add_attachment("private", b"")
    for key in ("Launch", "JavaScript"):
        writer.root_object[NameObject("/Fake" + key)] = DictionaryObject(
            {NameObject("/S"): NameObject("/" + key)}
        )
    buf = io.BytesIO()
    writer.write(buf)
    coverage, findings = inspect_file(buf.getvalue())
    assert coverage["verdict"] == "suspicious"
    assert {f["label"] for f in findings} == {
        "file_safety/pdf_script",
        "file_safety/pdf_launch",
        "file_safety/pdf_embedded_file",
    }
    assert "private" not in json.dumps([coverage, findings])
    writer.encrypt("test")
    buf = io.BytesIO()
    writer.write(buf)
    assert inspect_file(buf.getvalue())[0]["reason"] == "encrypted_pdf"
    assert inspect_file(b"%PDF-1.7\n")[0]["status"] == "error"


def test_clamav_without_unix_sockets(monkeypatch):
    monkeypatch.delattr(socket, "AF_UNIX", raising=False)
    monkeypatch.setattr(socket, "socket", lambda *args: pytest.fail("unexpected socket"))
    provider = ClamAV()
    assert provider.readiness() == {"ready": False, "reason": "daemon_unavailable"}
    coverage, findings = scan_malware(b"example", provider)
    assert coverage["verdict"] == "incomplete" and not findings


def _fake_clamd(monkeypatch, result, age=0):
    from unittest.mock import MagicMock

    if not hasattr(socket, "AF_UNIX"):
        pytest.skip("The local ClamAV adapter requires Unix domain sockets")
    timestamp = time.strftime("%a %b %d %H:%M:%S %Y", time.localtime(time.time() - age))
    version, stream = MagicMock(), MagicMock()
    version.__enter__.return_value = version
    stream.__enter__.return_value = stream
    version.recv.return_value = f"ClamAV 1.0.0/123/{timestamp}\0".encode()
    stream.recv.return_value = result
    fake = Mock(side_effect=[version, stream])
    monkeypatch.setattr(socket, "socket", fake)
    return fake, version, stream


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (b"stream: OK\0", "clean"),
        (b"stream: Example.Signature FOUND\0", "malicious"),
        (b"stream: Heuristics.Limits.Exceeded.MaxFileSize FOUND\0", "incomplete"),
        (b"stream: Heuristics.Encrypted.Zip FOUND\0", "incomplete"),
        (b"stream: error ERROR\0", "incomplete"),
    ],
)
def test_clamav_local_protocol(monkeypatch, result, expected):
    fake, version, stream = _fake_clamd(monkeypatch, result)
    data = b"x" * 65537
    coverage, findings = scan_malware(data, ClamAV(socket_path="/local.sock"))
    assert coverage["verdict"] == expected
    assert coverage["signatures"] == "123"
    assert bool(findings) == (expected == "malicious")
    assert all(c.args[0] == socket.AF_UNIX for c in fake.call_args_list)
    version.sendall.assert_called_once_with(b"zVERSION\0")
    stream.connect.assert_called_once_with("/local.sock")
    assert b"".join(c.args[0] for c in stream.sendall.call_args_list) == (
        b"zINSTREAM\0"
        + (65536).to_bytes(4, "big")
        + data[:65536]
        + (1).to_bytes(4, "big")
        + data[65536:]
        + bytes(4)
    )


def test_clamav_stale_limits_and_injected_provider(monkeypatch):
    fake, _, _ = _fake_clamd(monkeypatch, b"stream: OK\0", age=3600)
    assert scan_malware(b"ok", ClamAV(max_bytes=1))[0]["reason"] == "input_size"
    assert scan_malware(b"ok", ClamAV(max_age_s=120))[0]["reason"] == "stale_signatures"
    assert fake.call_count == 1
    assert scan_malware(b"ok", lambda data: {"verdict": "malicious"})[1][0]["action"] == "block"
    assert scan_malware(b"ok", lambda data: {"status": "error", "verdict": "clean"})[0]["status"] == "error"
    assert scan_malware(b"ok", lambda data: None)[0]["verdict"] == "incomplete"
    provider = Mock()
    provider.scan.side_effect = TimeoutError("private")
    coverage, findings = scan_malware(b"ok", provider)
    assert coverage["reason"] == "timeout" and not findings
    assert "private" not in json.dumps(coverage)
    provider.scan.assert_called_once_with(b"ok")
    assert fake.call_count == 1


def test_links_deduplicate_and_never_visit_or_share_input(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args: pytest.fail("unexpected DNS"))
    seen = []

    def lookup(host):
        seen.append(host)
        return {"bad.test": "malicious", "scam.test": "scam"}.get(host)

    sources = [
        {"source": "prompt", "text": "https://user:secret@Bad.test/path?private#secret https://scam.test"},
        {
            "source": "video_ocr",
            "frame": 7,
            "timestamp_s": 1.2,
            "text": "https://bad.test/other https://unknown.test",
        },
    ]
    coverage, findings = check_links(sources, lookup)
    assert seen == ["bad.test", "scam.test", "unknown.test"]
    assert coverage["matches"] == 2 and coverage["unknown"] == 1
    assert [item["action"] for item in findings] == ["block", "review", "block"]
    assert findings[-1]["timestamp_s"] == 1.2 and findings[-1]["frame"] == 7
    assert not any(value in json.dumps([coverage, findings]) for value in ("secret", "private", ".test"))


def test_link_lookup_limits_and_provider_errors():
    sources = [{"source": "prompt", "text": "https://a.test https://b.test"}]
    coverage, findings = check_links(sources, {"a.test": "phishing"}, max_urls=1)
    assert coverage["status"] == "error" and coverage["skipped"] == 1
    assert findings[0]["action"] == "review"
    coverage, findings = check_links(sources, lambda host: 1 / 0)
    assert coverage["status"] == "error" and coverage["errors"] == 2
    assert not findings
    with pytest.raises(ValueError):
        check_links(sources, None)
