"""Offline tests for extended notsosafety-server and CLI provider flags."""

import argparse
import asyncio
import sys
import types

import httpx
import pytest

from notsosafety import AntivirusSocket, ClamAV, PDQ, PhotoDNA
from notsosafety.omni.cli import security_arguments, security_options


def _parse_security(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    security_arguments(parser)
    return security_options(parser.parse_args(argv))


def test_security_provider_tuning_and_matchers(tmp_path, monkeypatch):
    sock = "/run/notsosafety/clamd.ctl"
    opts = _parse_security(
        ["--clamav-socket", sock, "--clamav-max-bytes", "2000000000", "--clamav-timeout", "450", "--offline"]
    )
    assert opts["malware_provider"] == ClamAV(socket_path=sock, max_bytes=2_000_000_000, timeout_s=450.0)
    assert "malware" in opts["checks"].enabled

    av_sock = "/run/notsosafety/av.sock"
    av_opts = _parse_security(["--antivirus-socket", av_sock, "--antivirus-timeout", "180", "--offline"])
    assert av_opts["malware_provider"] == AntivirusSocket(av_sock, timeout_s=180.0)

    pdq_file = tmp_path / "pdq.txt"
    pdq_file.write_text("0" * 64 + "\n")
    pdq_opts = _parse_security(
        ["--pdq-list", str(pdq_file), "--pdq-distance", "16", "--pdq-quality", "50", "--offline"]
    )
    assert list(pdq_opts["image_matchers"]) == ["pdq"]
    assert isinstance(pdq_opts["image_matchers"]["pdq"], PDQ)
    assert pdq_opts["image_matchers"]["pdq"].max_distance == 16
    assert pdq_opts["image_matchers"]["pdq"].min_quality == 50
    assert "image_matching" in pdq_opts["checks"].enabled

    monkeypatch.setenv("NOTSOSAFETY_PHOTODNA_KEY", "test-subscription-key")
    dna_opts = _parse_security(
        ["--network", "connected", "--photodna-endpoint", "https://example.invalid/match"]
    )
    assert isinstance(dna_opts["image_matchers"]["photodna"], PhotoDNA)
    assert "image_matching" in dna_opts["checks"].enabled

    for bad in (
        ["--clamav-max-bytes", "1024"],
        ["--clamav-timeout", "10", "--antivirus-socket", av_sock],
        ["--antivirus-timeout", "10", "--clamav"],
        ["--pdq-distance", "16"],
        ["--pdq-list", str(pdq_file), "--pdq-distance", "16"],
        ["--pdq-list", str(pdq_file), "--pdq-distance", "16", "--pdq-quality", "50", "--only", "file_safety"],
    ):
        with pytest.raises(ValueError):
            _parse_security(bad)


def test_server_cli_streaming_and_policy_lock(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("python_multipart")
    uvicorn = pytest.importorskip("uvicorn")
    from notsosafety.omni.server import main

    spool = tmp_path / "spool"
    spool.mkdir()
    monkeypatch.setenv("NOTSOSAFETY_API_KEY", "file-token")
    monkeypatch.delenv("NOTSOSAFETY_VISION_API_KEY", raising=False)
    monkeypatch.delenv("NOTSOSAFETY_DEVICE", raising=False)

    captured = {}

    def fake_run(app, **kwargs):
        captured["kwargs"] = kwargs

        async def check():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://service"
            ) as client:
                res = await client.post(
                    "/v1/plan",
                    headers={"Authorization": "Bearer file-token"},
                    json={},
                )
                assert res.status_code == 200
                captured["plan"] = res.json()

        asyncio.run(check())

    monkeypatch.setattr(uvicorn, "run", fake_run)
    main(
        [
            "--host",
            "127.0.0.1",
            "--port",
            "2845",
            "--offline",
            "--only",
            "file_safety",
            "--no-allow-policies",
            "--spool-dir",
            str(spool),
            "--max-stream-bytes",
            "1048576",
            "--stream-timeout",
            "900",
        ]
    )
    assert captured["kwargs"] == {
        "host": "127.0.0.1",
        "port": 2845,
        "access_log": False,
        "proxy_headers": False,
    }
    caps = captured["plan"]["capabilities"]
    assert caps["policies"] == []
    assert caps["max_stream_bytes"] == 1048576
    assert caps["stream_timeout_s"] == 900.0

    # Mutual exclusion and missing API key for streaming
    with pytest.raises(SystemExit) as conflict:
        main(["--allow-policy", "standard", "--no-allow-policies"])
    assert conflict.value.code == 2

    monkeypatch.delenv("NOTSOSAFETY_API_KEY", raising=False)
    with pytest.raises(SystemExit) as no_key:
        main(["--offline", "--only", "file_safety", "--spool-dir", str(spool)])
    assert no_key.value.code == 2


def test_server_cli_native_vision_and_dual_key(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("python_multipart")
    uvicorn = pytest.importorskip("uvicorn")
    from notsosafety.omni.server import main

    model_dir = tmp_path / "vision"
    temporal_dir = tmp_path / "video"
    model_dir.mkdir()
    temporal_dir.mkdir()

    created = []
    wrapped = []

    class FakeNativeVision:
        size = "large"
        provider = "pytorch"

        def __init__(self, path, **kwargs):
            self.device = kwargs["device"]
            self.precision = "bfloat16"
            self.revision = "test-large"
            self.closed = False
            created.append((path, kwargs, self))

        def ready(self):
            return True

        def vision_batch(self, images):
            return []

        def close(self):
            self.closed = True

    def fake_native_app(scanner, *, vision_api_key, **options):
        wrapped.append((scanner, vision_api_key, options))
        return "native-asgi-app"

    fake_gpu = types.ModuleType("notsosafety.gpu")
    fake_gpu.NativeVision = FakeNativeVision
    fake_gpu_server = types.ModuleType("notsosafety.gpu.server")
    fake_gpu_server.create_app = fake_native_app
    monkeypatch.setitem(sys.modules, "notsosafety.gpu", fake_gpu)
    monkeypatch.setitem(sys.modules, "notsosafety.gpu.server", fake_gpu_server)
    monkeypatch.delenv("NOTSOSAFETY_DEVICE", raising=False)

    # Native-only options rejected without --native-vision-dir
    monkeypatch.setenv("NOTSOSAFETY_VISION_API_KEY", "vision-secret")
    with pytest.raises(SystemExit) as missing_dir:
        main(["--offline", "--only", "file_safety"])
    assert missing_dir.value.code == 2

    monkeypatch.delenv("NOTSOSAFETY_VISION_API_KEY", raising=False)
    with pytest.raises(SystemExit) as missing_dir_req:
        main(["--offline", "--require-acceleration"])
    assert missing_dir_req.value.code == 2

    # Single-key standard /v1/* mode with NativeVision (vision defaults to large)
    seen_apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: seen_apps.append(app))
    monkeypatch.setenv("NOTSOSAFETY_API_KEY", "api-secret")
    main(
        [
            "--offline",
            "--model",
            "small",
            "--native-vision-dir",
            str(model_dir),
            "--temporal-model-dir",
            str(temporal_dir),
            "--require-acceleration",
            "--vision-batch-size",
            "4",
            "--no-cuda-graphs",
        ]
    )
    assert len(created) == 1
    assert created[0][0] == model_dir
    assert created[0][1] == {
        "temporal_dir": temporal_dir,
        "device": "cuda",
        "batch_size": 4,
        "graphs": False,
        "video_decode": "auto",
        "require_acceleration": True,
    }
    assert created[0][2].closed is True
    assert wrapped == []
    assert len(seen_apps) == 1

    # Dual-key mode when NOTSOSAFETY_VISION_API_KEY is also set
    monkeypatch.setenv("NOTSOSAFETY_VISION_API_KEY", "vision-secret")
    main(["--offline", "--model", "small", "--native-vision-dir", str(model_dir)])
    assert len(wrapped) == 1
    assert wrapped[0][1] == "vision-secret"
    assert wrapped[0][2]["api_key"] == "api-secret"
    assert seen_apps[-1] == "native-asgi-app"
    assert created[1][2].closed is True


def test_intelligence_cli_official_defaults(tmp_path, monkeypatch, capsys):
    from notsosafety.omni import cli, intel_cli, intelligence

    seen = []

    def fake_sync(database, *, public_key, network, directory, url):
        seen.append((public_key, network, directory, url))
        return {"ready": True}

    monkeypatch.setattr(intelligence, "synchronize", fake_sync)
    monkeypatch.delenv("NOTSOSAFETY_INTEL_PUBLIC_KEY", raising=False)
    monkeypatch.setattr(intel_cli, "OFFICIAL_PUBLIC_KEY", "")

    # Without any pin configured, sync fails cleanly with exit code 2
    assert cli.main(["intelligence", "sync", "--reputation-db", str(tmp_path / "rep.sqlite3")]) == 2

    # With env pin and no --url / --directory, defaults to OFFICIAL_FEED_URL
    pin = "a" * 64
    monkeypatch.setenv("NOTSOSAFETY_INTEL_PUBLIC_KEY", pin)
    assert cli.main(["intelligence", "sync", "--reputation-db", str(tmp_path / "rep.sqlite3")]) == 0
    assert seen == [(pin, "local", None, intelligence.OFFICIAL_FEED_URL)]
    assert '"ready": true' in capsys.readouterr().out

    # Default official URL refuses --network offline
    assert cli.main(["intelligence", "sync", "--network", "offline", "--reputation-db", str(tmp_path / "rep.sqlite3")]) == 2

    # Built-in OFFICIAL_PUBLIC_KEY works without env or CLI flag
    monkeypatch.delenv("NOTSOSAFETY_INTEL_PUBLIC_KEY", raising=False)
    monkeypatch.setattr(intel_cli, "OFFICIAL_PUBLIC_KEY", "b" * 64)
    assert cli.main(["intelligence", "sync", "--reputation-db", str(tmp_path / "rep.sqlite3")]) == 0
    assert seen[-1] == ("b" * 64, "local", None, intelligence.OFFICIAL_FEED_URL)
