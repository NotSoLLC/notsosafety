"""Vendor-neutral provider checks with harmless, synthetic inputs."""

import argparse
import asyncio
import json
import os
import socket
import tempfile
from concurrent.futures import ThreadPoolExecutor

import pytest

from notsosafety import AntivirusSocket, AsyncScanner, Checks, ClamAV, FileLimits, Scanner
from notsosafety.omni import files
from notsosafety.omni.cli import security_arguments, security_options


def av(provider, **opts):
    return Scanner(checks=Checks.only("malware"), malware_provider=provider, **opts)


def test_explicit_choice_and_compatibility(monkeypatch):
    with Scanner() as scanner:
        assert scanner.malware_provider is None
        assert "malware" not in scanner.plan()["checks"]
    with pytest.warns(DeprecationWarning), Scanner(checks=Checks.only("malware")) as scanner:
        assert isinstance(scanner.malware_provider, ClamAV)
    with pytest.raises(ValueError, match="malware_provider"):
        av(None)
    assert files.scan_malware(b"test")[0]["reason"] == "provider_missing"
    for mode in ("local", "offline"):
        with pytest.raises(ValueError, match="connected"):
            av(lambda data: {}, network=mode)

    def deny(*args, **kwargs):
        pytest.fail("unexpected ClamAV selection")

    monkeypatch.setattr(ClamAV, "scan_stream", deny)
    with av(lambda data: {"verdict": "clean"}, network="connected") as scanner:
        assert scanner.scan(b"test").decision == "clear"
    with av(lambda data: {"verdict": "clean", "matches": ["contradiction"]}, network="connected") as scanner:
        assert scanner.scan(b"test").decision == "incomplete"


def test_local_adapter_selection():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    security_arguments(parser)
    path = "/tmp/notsosafety-missing-av.sock"
    opts = security_options(parser.parse_args(["--antivirus-socket", path, "--offline"]))
    assert type(opts["malware_provider"]) is AntivirusSocket
    with Scanner(**opts) as scanner:
        assert scanner.network == "offline"
        assert not scanner.readiness()["ready"]
    assert type(security_options(parser.parse_args(["--clamav"]))["malware_provider"]) is ClamAV
    legacy = security_options(parser.parse_args(["--malware", "--clamav-socket", path]))
    assert legacy["malware_provider"] == ClamAV(socket_path=path)
    alternative = security_options(parser.parse_args(["--malware", "--antivirus-socket", path]))
    assert alternative["malware_provider"] == AntivirusSocket(path)
    with pytest.raises(SystemExit):
        parser.parse_args(["--antivirus-socket", path, "--clamav"])


def test_failed_scan_stops_processing(monkeypatch):
    def never(*args, **kwargs):
        pytest.fail("An unchecked file reached a downstream provider")

    class Matcher:
        match = staticmethod(never)

    monkeypatch.setattr(files, "inspect_file", never)
    with Scanner(checks=Checks.only("malware", "file_safety", "documents", "image_matching"),
                 malware_provider=lambda data: {"verdict": "incomplete"},
                 image_matchers={"test": Matcher()}, network="connected") as scanner:
        for data in (b"plain", b"\x89PNG\r\n\x1a\n" + bytes(32)):
            result = scanner.scan(data)
            assert result.decision == "incomplete"
            assert result.coverage.file_safety.status == "stopped"
            assert result.coverage.image_matching.status == "stopped"


def test_stream_provider_and_errors(tmp_path):
    content = b"A" * 200_000 + b"test end"
    path = tmp_path / "confidential"
    path.write_bytes(content)
    spool = files._Spool(path, content[:8192])

    class Adapter:
        def readiness(self):
            return {"ready": True, "private": "not public"}

        def scan_stream(self, chunks, *, size):
            assert size == len(content)
            parts = list(chunks)
            assert max(map(len, parts)) <= 65536 and b"".join(parts) == content
            return {"verdict": "malicious", "matches": ["Synthetic.Test"]}

    for source in (content, spool):
        with av(Adapter(), network="connected") as scanner:
            assert scanner.readiness()["checks"]["malware"] == {"ready": True}
            result = scanner.scan(source)
            assert result.decision == "block"
            assert result.coverage.malware.matches == ["Synthetic.Test"]
            assert result.flagged[0].label == "malware/detected"
            assert "confidential" not in json.dumps(result.to_dict())

    class Partial:
        def scan_stream(self, chunks, *, size):
            next(iter(chunks))
            return {"verdict": "clean"}

    for source in (content, spool):
        result, _ = files.scan_malware(source, Partial())
        assert result["reason"] == "partial_scan" and result["status"] == "error"

    class Down:
        def readiness(self):
            raise ValueError("sensitive message")

        def scan_stream(self, chunks, *, size):
            raise TimeoutError("sensitive message")

    with av(Down(), network="connected") as scanner:
        assert not scanner.readiness()["ready"]
        result = scanner.scan(spool)
        assert result.decision == "incomplete" and result.coverage.malware.reason == "timeout"
        assert "sensitive" not in json.dumps(result.to_dict())
    assert files.scan_malware(spool, lambda data: pytest.fail("partial bytes"))[0]["status"] == "error"


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="Needs Unix sockets")
def test_offline_antivirus_socket():
    # Keep the Unix socket path under macOS's 104-byte sun_path limit.
    base = "/tmp" if os.path.isdir("/tmp") else None
    with tempfile.TemporaryDirectory(dir=base, prefix="nss-") as folder:
        path = os.path.join(folder, "av.sock")
        data = b"test" * 20_000
        replies = [{"ready": True}, {"verdict": "clean", "scanned": len(data)},
                   {"verdict": "clean", "scanned": 1}, {"verdict": "malicious"}, {"verdict": "unknown"}]

        def serve(listener):
            for reply in replies:
                conn, _ = listener.accept()
                with conn, conn.makefile("rb") as stream:
                    header = json.loads(stream.readline())
                    if "ready" in reply:
                        assert header == {"operation": "ready"}
                    else:
                        assert header == {"operation": "scan", "size": len(data)}
                        assert stream.read(header["size"]) == data
                    conn.sendall(json.dumps(reply).encode() + b"\n")

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener, ThreadPoolExecutor(1) as pool:
            listener.settimeout(4)
            listener.bind(path)
            listener.listen()
            future = pool.submit(serve, listener)
            with av(AntivirusSocket(path, timeout_s=2), network="offline") as scanner:
                assert scanner.readiness()["ready"]
                assert scanner.scan(data).decision == "clear"
                assert scanner.scan(data).decision == "incomplete"
                assert scanner.scan(data).decision == "block"
                assert scanner.scan(data).decision == "incomplete"
            future.result()


def test_stream_upload_uses_configured_provider(tmp_path):
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("fastapi")
    from notsosafety.omni.server import create_app

    path = tmp_path / "example"
    spool = tmp_path / "spool"
    spool.mkdir()
    content = b"hello" * 50_000
    path.write_bytes(content)
    seen = []

    class Vendor:
        def scan_stream(self, chunks, *, size):
            seen.append((size, b"".join(chunks)))
            return {"verdict": "clean"}

    async def run():
        with av(Vendor(), network="connected", file_limits=FileLimits(max_input_bytes=1024)) as scanner:
            app = create_app(scanner, api_key="test", spool_dir=spool, max_stream_bytes=len(content))
            async with AsyncScanner.remote(base_url="http://test", api_key="test",
                                           transport=httpx.ASGITransport(app=app)) as client:
                result = await client.scan_file(path)
                assert result.coverage.malware.verdict == "clean"
                assert result.decision == "clear"
        assert seen == [(len(content), content)] and not list(spool.iterdir())

    asyncio.run(run())
