"""Client/server contract using ASGI and temporary loopback sockets without model downloads."""

from __future__ import annotations

import asyncio
import io

import httpx
import pytest

from notsosafety import AsyncScanner, Checks, Policy, RemoteError, ScanInput, Scanner

pytest.importorskip("fastapi")
pytest.importorskip("python_multipart")
from notsosafety.omni.server import create_app


def _client(scanner, *, api_key="test", overrides=False):
    app = create_app(scanner, api_key="test", allow_overrides=overrides, allow_frames=overrides)
    return AsyncScanner.remote(
        base_url="http://service",
        api_key=api_key,
        transport=httpx.ASGITransport(app=app),
    )


def _normalized(response):
    result = response.to_dict()
    result.pop("timings")
    return result


@pytest.mark.parametrize("overrides,expected", [(False, (200, 403, 403)), (True, (200, 200, 422))])
def test_comparison_early_exit_contract(overrides, expected):
    async def exercise():
        with Scanner(checks=Checks.only("secrets")) as scanner:
            app = create_app(scanner, api_key="test", allow_overrides=overrides)
            async with httpx.AsyncClient(
                base_url="http://service", headers={"Authorization": "Bearer test"},
                transport=httpx.ASGITransport(app=app),
            ) as client:
                body = {"text": "Hello", "policies": ["standard", "strict"]}
                options = [{}, {"stop_on_flag": False}, {"stop_on_flag": True}]
                for extra, status in zip(options, expected, strict=True):
                    response = await client.post("/v1/scan/policies", json={**body, **extra})
                    assert response.status_code == status

    asyncio.run(exercise())


def test_remote_oversized_image_is_distinct_from_client_crasher(monkeypatch):
    pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    from notsosafety import video

    monkeypatch.setattr(video, "MAX_DELIVERY_PIXELS", 10_000)
    monkeypatch.setattr(video, "OVERSIZED_IMAGE_MAX_SIDE", 60)
    payload = io.BytesIO()
    image.new("RGB", (120, 100)).save(payload, "JPEG")

    async def run():
        checks = Checks.only("oversized_image", "client_crasher")
        with Scanner(checks=checks, local_files_only=True, device="cpu") as service:
            async with _client(service, overrides=True) as client:
                result = await client.scan(payload.getvalue())
                assert result.hazards == ["hazard/oversized_image"]
                assert result.coverage.oversized_image.pixels == 12_000
                assert result.coverage.client_crasher.detected is False
                assert result.downscaled_image is None
                assert (await client.plan())["capabilities"]["return_downscaled_image"]
                assert (await client.plan()).capabilities.return_downscaled_media
                options = {"return_downscaled_media": True, "return_flagged_frames": True}
                returned = await client.scan(payload.getvalue(), **options)
                expected = service.scan(payload.getvalue(), **options)
                assert _normalized(returned) == _normalized(expected)
                assert returned.downscaled_image == expected.downscaled_image
                assert returned.downscaled_media is returned.downscaled_image
                assert returned.flagged_frames == []
                with image.open(io.BytesIO(returned.downscaled_image.buffer)) as resized:
                    assert resized.format == "JPEG" and resized.size == (60, 50)
                compared = await client.scan_policies(
                    payload.getvalue(), policies=["relaxed", "strict"], return_downscaled_image=True
                )
                assert all(r.downscaled_image == expected.downscaled_image for r in compared.values())
                without = await client.scan(payload.getvalue(), disable={"oversized_image"}, **options)
                assert without.decision == "clear"
                assert without.downscaled_image is None
            async with _client(service) as client:
                with pytest.raises(RemoteError) as denied:
                    await client.scan(payload.getvalue(), mime_type="video/mp4", return_downscaled_media=True)
                assert denied.value.status_code == 403
                result = await client.scan(payload.getvalue(), return_downscaled_media=True, return_downscaled_image=False)
                assert result.downscaled_media is None

    asyncio.run(run())


def test_remote_downscale_limits_only_tighten_and_require_client_opt_in():
    pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    data = io.BytesIO()
    image.new("RGBA", (480, 320), "#12345680").save(data, "PNG")

    async def run():
        with Scanner(checks=Checks.only("oversized_image"), return_downscaled_media=True,
                     downscale={"max_image_side": 192, "image_format": "webp", "image_quality": 70},
                     device="cpu") as service:
            app = create_app(service, allow_frames=True)
            config = {"base_url": "http://service", "transport": httpx.ASGITransport(app=app)}
            async with AsyncScanner.remote(**config) as client:
                assert (await client.plan()).capabilities.downscale.max_image_side == 192
                assert (await client.scan(data)).downscaled_media is None
            async with AsyncScanner.remote(**config, return_downscaled_media=True,
                                           downscale={"max_image_side": 120}) as client:
                first = await client.scan(data)
                assert first.downscaled_media.width == 120 and first.downscaled_media.mime_type == "image/webp"
                assert first.settings.downscale.image_quality == 70 and b"ALPH" in first.downscaled_media.buffer
                for fmt in ("jpeg", "webp", "png", "passthrough"):
                    options = {"image_format": fmt, "image_quality": "passthrough"}
                    out = await client.scan(data, downscale=options)
                    expected = "png" if fmt == "passthrough" else fmt
                    assert out.downscaled_media.mime_type == f"image/{expected}"
                    assert out.settings.downscale.image_quality == "passthrough"
                    with image.open(io.BytesIO(out.downscaled_media.buffer)) as copy:
                        assert copy.format == expected.upper() and copy.size == (120, 80)
                request = await client.scan(data, downscale={"max_image_side": 400})
                assert request.downscaled_media.width == 192 and request.decision == "clear"
                assert (await client.scan(data, return_downscaled_media=False)).downscaled_media is None

    asyncio.run(run())


def test_remote_animations_use_image_permissions_and_preserve_playback():
    pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    frames = [image.new("RGB", (120, 80), color) for color in ("red", "green", "blue")]
    stream = io.BytesIO()
    frames[0].save(stream, "GIF", save_all=True, append_images=frames[1:], duration=[80, 120, 170], loop=0)

    async def run():
        with Scanner(checks=Checks.only("client_crasher"), downscale={"max_image_side": 60}, device="cpu") as service:
            async with _client(service) as client:
                with pytest.raises(RemoteError) as blocked:
                    await client.scan(stream, return_downscaled_media=True)
                assert blocked.value.status_code == 403
            async with _client(service, overrides=True) as client:
                for fmt, expected in (("passthrough", "GIF"), ("jpeg", "GIF"), ("webp", "WEBP"), ("png", "PNG")):
                    scans = await client.scan_policies(
                        stream, policies=["standard", "relaxed"], return_downscaled_media=True,
                        downscale={"image_format": fmt, "max_image_side": 90},
                    )
                    result = scans["relaxed"]
                    copy = result.downscaled_media
                    assert result.media.kind == "animation" and result.media.frame_count == 3
                    assert copy == scans["standard"].downscaled_image and copy.mime_type == f"image/{expected.lower()}"
                    assert (copy.width, copy.height) == (60, 40)
                    with image.open(io.BytesIO(copy.buffer)) as resized:
                        assert resized.n_frames == 3 and resized.format == expected and resized.info["loop"] == 0
                        for i, duration in enumerate((80, 120, 170)):
                            resized.seek(i)
                            resized.load()
                            assert resized.info["duration"] == duration
                    assert (await client.scan(copy.buffer, return_downscaled_image=True)).downscaled_image is None

    asyncio.run(run())


def test_animation_and_flagged_frames_belong_to_separate_policies(monkeypatch):
    pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    from notsosafety.omni.artifacts import threshold_table

    frames = [image.new("RGB", (80, 50), color) for color in ("blue", "orange", "teal")]
    stream = io.BytesIO()
    frames[0].save(stream, "GIF", save_all=True, append_images=frames[1:], duration=120, loop=0)
    label = "vision/violence/gore"
    scores = {name: 0.7 if name == label else 0.01 for name in threshold_table() if name.startswith("vision/")}
    policies = [Policy("blocked", thresholds={label: 0.4}), Policy("allowed", thresholds={label: 0.99})]

    async def run():
        with Scanner(checks=Checks.only("client_crasher", "vision"), local_files_only=True, device="cpu") as service:
            monkeypatch.setattr(service.models, "vision", lambda _: scores)
            monkeypatch.setattr(service.models, "vision_batch", lambda images: [scores for _ in images])
            async with _client(service, overrides=True) as client:
                for order in (policies, policies[::-1]):
                    results = await client.scan_policies(
                        stream, policies=order, return_downscaled_media=True, return_flagged_frames=True,
                        downscale={"max_image_side": 40}, min_frames=2, max_frames=2,
                    )
                    assert results["blocked"].flagged_frames and results["blocked"].downscaled_media is None
                    assert not results["allowed"].flagged_frames
                    assert results["allowed"].downscaled_media.mime_type == "image/gif"

    asyncio.run(run())


def test_remote_downscaled_video_is_separately_permissioned(tmp_path):
    import shutil
    import subprocess

    pytest.importorskip("numpy")
    pytest.importorskip("PIL.Image")

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("requires ffmpeg and ffprobe")
    if "libx264" not in subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True):
        pytest.skip("requires libx264")
    path = tmp_path / "video.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=128x72:duration=1:rate=10",
                    "-c:v", "mpeg4", str(path)], check=True, timeout=10)
    async def run():
        with Scanner(checks=Checks.only("client_crasher"), device="cpu",
                     downscale={"max_video_long_side": 96, "max_video_short_side": 54}) as service:
            async with _client(service, overrides=True) as client:
                with pytest.raises(RemoteError) as denied:
                    await client.scan(path, return_downscaled_video=True)
                assert denied.value.status_code == 403
                with pytest.raises(RemoteError) as denied:
                    await client.scan(path, filename="photo.jpg", mime_type="image/jpeg", return_downscaled_media=True)
                assert denied.value.status_code == 403
                without = await client.scan(path, return_downscaled_media=True, return_downscaled_video=False)
                assert without.downscaled_media is None
            app = create_app(service, allow_video=True)
            async with AsyncScanner.remote(base_url="http://service", transport=httpx.ASGITransport(app=app)) as client:
                assert (await client.plan()).capabilities.return_downscaled_video
                results = await client.scan_policies(path, policies=["strict", "standard"], return_downscaled_media=True)
                video = results["strict"].downscaled_video
                assert video is results["strict"].downscaled_media
                assert video.buffer[4:8] == b"ftyp" and video.width == 96 and not video.has_audio
                assert results["standard"].downscaled_video == video
                assert (await client.scan(video.buffer, return_downscaled_video=True)).downscaled_video is None
                for fmt, mime in (("mov", "video/quicktime"), ("mkv", "video/x-matroska")):
                    returned = await client.scan(path, return_downscaled_media=True,
                                                 downscale={"video_format": fmt, "video_quality": 70})
                    assert returned.downscaled_media.mime_type == mime
                    assert returned.settings.downscale.video_quality == 70
                    restored = await client.scan(returned.downscaled_media.buffer, return_downscaled_media=True,
                                                 downscale={"max_video_long_side": 64})
                    assert restored.downscaled_video.mime_type == mime and restored.downscaled_video.width == 64

    asyncio.run(run())


def test_server_and_async_http_contract(tmp_path):
    async def run():
        service = Scanner(
            checks=Checks.only("file_safety", "links"),
            link_provider={"bad.test": "malicious"},
        )
        with service:
            async with _client(service, overrides=True) as client:
                plan = await client.plan()
                assert plan["capabilities"]["allow_overrides"]
                assert plan["checks"] == service.plan()["checks"]
                path = tmp_path / "file.txt"
                path.write_text("hello")
                text = "https://bad.test/example"
                single = await client.scan(path, text=text)
                assert _normalized(single) == _normalized(service.scan(path, text=text))
                assert single.decision == "block"
                stream = io.BytesIO(b"MZ")
                stream.seek(2)
                inputs = [
                    ScanInput(text=text),
                    path,
                    ScanInput(stream, filename="test.jpg"),
                ]
                batch = await client.scan_batch(inputs)
                assert [_normalized(item) for item in batch] == [
                    _normalized(item) for item in service.scan_batch(inputs)
                ]
                assert stream.tell() == 2
                policies = ["strict", Policy("company", preset="relaxed")]
                results = await client.scan_policies(path, policies=policies)
                assert list(results) == ["strict", "company"]
                local = service.scan_policies(path, policies=policies)
                for key in local:
                    assert _normalized(results[key]) == _normalized(local[key])

    asyncio.run(run())


def test_server_permissions_and_invalid_inputs():
    async def run():
        with Scanner(checks=Checks.only("file_safety")) as service:
            async with _client(service, api_key="invalid") as client:
                with pytest.raises(RemoteError) as auth:
                    await client.plan()
                assert auth.value.status_code == 401
            async with _client(service) as client:
                for options in (
                    {"return_flagged_frames": True},
                    {"return_downscaled_image": True},
                    {"policy": Policy("private")},
                    {"disable": ["file_safety"]},
                ):
                    with pytest.raises(RemoteError) as denied:
                        await client.scan(b"test", **options)
                    assert denied.value.status_code == 403
                with pytest.raises(RemoteError) as bad:
                    await client.scan(b"test", policy="unknown")
                assert bad.value.status_code == 422
                assert (await client.scan(b"test")).decision == "clear"

    asyncio.run(run())


def test_operator_limits_cover_every_entry_and_no_client_paths():
    async def run():
        with Scanner(checks=Checks.only("file_safety"), policy="strict") as service:
            app = create_app(service, max_request_bytes=1024)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://service"
            ) as client:
                for path, body, status in (
                    ("plan", {"policy": "relaxed"}, 403),
                    ("scan", {"value": "somewhere", "text": "ok"}, 422),
                    ("scan", {"device": "cpu", "text": "ok"}, 422),
                    ("scan", {"text": "ok", "scene_threshold": 0}, 403),
                    ("scan", {"text": "ok", "scene_threshold": None}, 403),
                    ("scan", {"text": "x" * 1025}, 413),
                    (
                        "scan/batch",
                        {
                            "items": [
                                {"text": "ok"},
                                {"text": "ok", "disable": ["file_safety"]},
                            ]
                        },
                        403,
                    ),
                    (
                        "scan/batch",
                        {"items": [{"text": "ok"}], "policy": "standard"},
                        403,
                    ),
                    ("scan/batch", {"items": [{"text": "ok"}] * 33}, 422),
                    ("scan/policies", {"policies": ["standard"], "text": "ok"}, 403),
                ):
                    response = await client.post(f"/v1/{path}", json=body)
                    assert response.status_code == status
                oversized = await client.post("/v1/scan", files={"file": ("upload", b"x" * 1024)})
                assert oversized.status_code == 413
                valid = await client.post("/v1/scan", files={"file": ("upload", b"hi")})
                assert valid.status_code == 200
                assert valid.json()["settings"]["policy"] == "strict"
                assert valid.headers["cache-control"] == "no-store"

    asyncio.run(run())


def test_custom_policy_respects_preset_allowlist_and_full_collector_returns_retry():
    from notsosafety import Batching

    async def run():
        with Scanner(checks=Checks.only("file_safety"), batching=Batching(max_pending_bytes=1)) as scanner:
            app = create_app(scanner, allow_overrides=True, allowed_policies=["strict"])
            async with httpx.AsyncClient(
                base_url="http://service", transport=httpx.ASGITransport(app=app)
            ) as transport:
                bad = {"name": "team", "preset": "relaxed"}
                assert (
                    await transport.post("/v1/scan", json={"text": "a", "policy": bad})
                ).status_code == 403
                response = await transport.post("/v1/scan", json={"text": "a", "policy": "strict"})
                assert response.status_code == 503
                assert response.headers["retry-after"] == "1"
                assert (
                    await transport.post("/v1/scan", json={"text": "a", "censor_dir": "no"})
                ).status_code == 422

    asyncio.run(run())


@pytest.fixture
def serve_on_loopback():
    """Run real HTTP/1.1 sockets on a kernel-selected port, even on Windows."""
    import socket
    import threading
    import time
    from contextlib import contextmanager

    uvicorn = pytest.importorskip("uvicorn")

    @contextmanager
    def serve(scanner, **options):
        app = create_app(scanner, **options)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            config = uvicorn.Config(
                app,
                log_level="critical",
                access_log=False,
                lifespan="on",
                http="h11",
                ws="none",
                timeout_graceful_shutdown=3,
            )
            server = uvicorn.Server(config)
            thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
            thread.start()
            try:
                deadline = time.monotonic() + 5
                while not server.started:
                    assert thread.is_alive() and time.monotonic() < deadline
                    time.sleep(0.01)
                yield f"http://127.0.0.1:{port}"
            finally:
                server.should_exit = True
                thread.join(6)
                assert not thread.is_alive()

    return serve


@pytest.mark.parametrize("method", ["scan", "scan_batch", "scan_policies"])
def test_real_disconnect_and_deadline_cancel_scan_and_preserve_slots(serve_on_loopback, method):
    from concurrent.futures import CancelledError
    from threading import Event

    scanner = Scanner(checks=Checks.only("file_safety"))
    entered, cancelled, release, finished = (Event() for _ in range(4))

    def slow(*args, _cancelled, **kwargs):
        entered.set()
        try:
            assert _cancelled.wait(3)
            cancelled.set()
            assert release.wait(3)
            raise CancelledError()
        finally:
            finished.set()

    setattr(scanner, method, slow)

    async def run(url):
        async with AsyncScanner.remote(base_url=url, max_connections=1) as client:
            if method == "scan":
                operation = client.scan(b"test")
            elif method == "scan_batch":
                operation = client.scan_batch([b"test"])
            else:
                operation = client.scan_policies(b"test", policies=["strict"])
            pending = asyncio.create_task(operation)
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                if method == "scan":
                    pending.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await pending
                elif method == "scan_batch":
                    await client.close()
                    with pytest.raises(asyncio.CancelledError):
                        await pending
                else:
                    with pytest.raises(RemoteError) as timeout:
                        await pending
                    assert timeout.value.status_code == 504
                assert await asyncio.to_thread(cancelled.wait, 2)
                async with AsyncScanner.remote(base_url=url) as probe:
                    with pytest.raises(RemoteError) as full:
                        await probe.plan()
                    assert full.value.status_code == 503
                    release.set()
                    assert await asyncio.to_thread(finished.wait, 2)
                    for attempt in range(100):
                        try:
                            plan = await probe.plan()
                            break
                        except RemoteError as exc:
                            assert exc.status_code == 503 and attempt < 99
                            await asyncio.sleep(0.01)
                    assert plan["capabilities"]["max_pending"] == 1
            finally:
                release.set()

    with serve_on_loopback(
        scanner, max_pending=1, scan_timeout=0.25 if method == "scan_policies" else 5
    ) as url:
        asyncio.run(run(url))


@pytest.mark.parametrize("action", ["event", "timeout", "close"])
def test_sync_client_cancellation_deadline_and_close_on_real_socket(serve_on_loopback, action):
    from concurrent.futures import CancelledError, ThreadPoolExecutor
    from threading import Event

    scanner = Scanner(checks=Checks.only("file_safety"))
    entered, stopped = Event(), Event()

    def slow(value, *, _cancelled, **kwargs):
        entered.set()
        assert _cancelled.wait(8)
        stopped.set()
        raise CancelledError()

    # The client deadline includes connection setup and the upload. Only the
    # timeout case should race that clock. Keep the server deadline beyond the
    # worker's wait so it cannot be mistaken for a client disconnect.
    timeout = 2 if action == "timeout" else 10
    scanner.scan = slow
    with (
        serve_on_loopback(scanner, scan_timeout=15) as url,
        ThreadPoolExecutor(1) as pool,
    ):
        with Scanner.remote(base_url=url, max_connections=1, timeout=timeout) as client:
            cancel = Event()
            pending = pool.submit(client.scan, b"test", cancel_event=cancel)
            assert entered.wait(4)
            if action == "event":
                cancel.set()
            elif action == "close":
                client.close()
            if action == "timeout":
                with pytest.raises(RemoteError, match="timed out"):
                    pending.result(4)
            else:
                with pytest.raises(CancelledError):
                    pending.result(2)
            assert stopped.wait(2)
            if action != "close":
                assert client.plan()["capabilities"]["schema_version"] == 1
        client.close()
        with pytest.raises(RemoteError, match="closed"):
            client.plan()


def test_slow_and_dropped_uploads_close_spooled_files(serve_on_loopback, monkeypatch):
    import socket
    import time
    from threading import Event
    from urllib.parse import urlsplit

    from starlette import formparsers

    original = formparsers.SpooledTemporaryFile
    spools = []
    opened = Event()

    def capture(*args, **kwargs):
        stream = original(*args, **kwargs)
        spools.append(stream)
        opened.set()
        return stream

    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", capture)
    monkeypatch.setattr(formparsers.MultiPartParser, "spool_max_size", 8)
    scanner = Scanner(checks=Checks.only("file_safety"))
    with serve_on_loopback(scanner, max_pending=1, upload_timeout=0.25) as url:
        for dropped in (False, True):
            opened.clear()
            with socket.create_connection(("127.0.0.1", urlsplit(url).port), timeout=3) as connection:
                connection.sendall(
                    b"POST /v1/scan HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1024\r\n"
                    b"Content-Type: multipart/form-data; boundary=example\r\n\r\n"
                    b'--example\r\nContent-Disposition: form-data; name="file"; filename="x"\r\n\r\n'
                    b"An interrupted example file."
                )
                # If the socket closes before the parser starts, no file has to be cleaned up.
                assert opened.wait(timeout=2)
                if not dropped:
                    assert connection.recv(100).startswith(b"HTTP/1.1 408")
            for _ in range(200):
                if spools and spools[-1].closed:
                    break
                time.sleep(0.01)
            assert len(spools) == 1 and spools.pop().closed
            with Scanner.remote(base_url=url) as client:
                assert client.scan(b"hello").decision == "clear"
            # The successful upload also opened a spool. Check it separately.
            assert len(spools) == 1 and spools.pop().closed


def test_truncated_uploads_and_request_limits():
    async def run():
        with Scanner(checks=Checks.only("file_safety")) as scanner:
            for opts in (
                {"upload_timeout": 0},
                {"scan_timeout": float("nan")},
                {"max_pending": 1.2},
            ):
                with pytest.raises(ValueError):
                    create_app(scanner, **opts)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=create_app(scanner)),
                base_url="http://service",
            ) as client:
                raw = httpx.Request(
                    "POST",
                    "http://service",
                    files={
                        "options": (None, '{"text":"hello"}'),
                        "file": ("x", b"test"),
                    },
                )
                response = await client.post(
                    "/v1/scan",
                    content=raw.read()[:-12],
                    headers={"content-type": raw.headers["content-type"]},
                )
                assert response.status_code == 422
                oversized = await client.post("/v1/scan", files={"options": (None, b"x" * (1024**2 + 1))})
                assert oversized.status_code == 413
                assert (
                    await client.post("/v1/scan", json={"text": "x", "filename": "nofile"})
                ).status_code == 422

    asyncio.run(run())


def test_unclosed_sync_client_does_not_block_process_exit(serve_on_loopback):
    import os
    import subprocess
    import sys

    scanner = Scanner(checks=Checks.only("file_safety"))
    with serve_on_loopback(scanner) as url:
        code = (
            "from notsosafety import Scanner\n"
            f"client = Scanner.remote(base_url={url!r})\n"
            "assert client.scan(b'hello').decision == 'clear'\n"
        )
        child = subprocess.run(
            [sys.executable, "-B", "-c", code],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        assert not child.stderr


def test_equal_pixel_frames_keep_distinct_parts_and_share_across_policies(serve_on_loopback):
    from notsosafety.omni.result import FlaggedFrame, Record

    # Two samples can have exactly the same PNG bytes even when far apart in time.
    png = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 512
    scanner = Scanner(checks=Checks.only("file_safety"))

    def compare(value, *, policies, return_flagged_frames, _cancelled):
        assert return_flagged_frames
        results = {}
        for name in policies:
            item = scanner.scan(value, policy=name)
            item.decision = "block"
            for index in [0, 1]:
                hit = Record(
                    source="video_frame",
                    frame=index,
                    timestamp_s=float(index),
                    label="example",
                    action="block",
                )
                item.flagged.append(hit)
                item.flagged_frames.append(FlaggedFrame(index, float(index), {}, {}, [index], [hit], png))
            item.frame_summary = Record(matched=2, returned=2, truncated=False)
            results[name] = item
        return results

    scanner.scan_policies = compare
    with serve_on_loopback(scanner, allow_frames=True) as url:
        with Scanner.remote(base_url=url) as client:
            results = client.scan_policies(
                b"video", policies=["strict", "standard"], return_flagged_frames=True
            )
        assert all([f.frame for f in r.flagged_frames] == [0, 1] for r in results.values())
        assert all(f.buffer == png for r in results.values() for f in r.flagged_frames)
        assert all("part_id" not in str(r.to_dict()) for r in results.values())


def test_server_device_map_from_env_and_command_only(monkeypatch):
    import json

    from notsosafety.omni.server import main

    uvicorn = pytest.importorskip("uvicorn")
    env = {"vision": "auto", "ocr": {"orientation": "cpu"}}
    arg = {"vision": "cpu", "text": "auto", "audio_events": "cpu"}
    seen = []
    encoding = []
    monkeypatch.setenv("NOTSOSAFETY_DEVICE", json.dumps(env))
    monkeypatch.delenv("NOTSOSAFETY_API_KEY", raising=False)

    def run(app, **kwargs):
        async def test_client():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://service"
            ) as client:
                plan = await client.post("/v1/plan", json={})
                assert plan.status_code == 200
                seen.append(plan.json()["requested_device"])
                settings = plan.json()["capabilities"]["downscale"]
                encoding.append((settings["image_format"], settings["image_quality"],
                                 settings["video_format"], settings["video_quality"]))
                forbidden = await client.post("/v1/plan", json={"device": arg})
                assert forbidden.status_code == 422

        asyncio.run(test_client())

    monkeypatch.setattr(uvicorn, "run", run)
    main(["--offline", "--allow-overrides"])
    main(["--offline", "--device", json.dumps(arg), "--image-format", "webp", "--image-quality", "89",
          "--video-format", "mkv", "--video-quality", "84"])
    assert seen == [env, arg]
    assert encoding == [("passthrough",) * 4, ("webp", 89, "mkv", 84)]
    with pytest.raises(SystemExit):
        main(["--image-quality", "101"])
    with pytest.raises(SystemExit):
        main(["--video-quality", "0"])
    with pytest.raises(SystemExit) as invalid:
        main(["--device", '{"vision":"bad"}'])
    assert invalid.value.code == 2


def test_server_rejects_invalid_json_types_and_ambiguous_payloads():
    async def run():
        with Scanner(checks=Checks.only("file_safety")) as scanner:
            app = create_app(scanner, allow_overrides=True)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://service"
            ) as client:
                for route, body in (
                    ("plan", '{"has_audio": "false"}'),
                    ("scan", '{"text":"a","text":"b"}'),
                    ("scan", '{"text":"a","fps":true}'),
                    ("scan", '{"text":"a","scene_threshold":false}'),
                    ("scan", '{"text":"a","fps":NaN}'),
                    ("scan", '{"text":"a","sampling":null}'),
                    ("scan", '{"text":"a","downscale":{"image_quality":false}}'),
                    ("scan", '{"text":"a","downscale":{"image_format":"gif"}}'),
                    ("scan", '{"text":"a","downscale":{"video_quality":101}}'),
                    ("scan", '{"text":"a","downscale":{"video_format":"avi"}}'),
                    ("scan/batch", '{"items":[{"text":"a","text":"b"}]}'),
                ):
                    response = await client.post(
                        "/v1/" + route, content=body, headers={"Content-Type": "application/json"}
                    )
                    assert response.status_code == 422
                upload = await client.post(
                    "/v1/scan",
                    files={
                        "file": ("x", b"text"),
                        "options": (None, '{"policy":"strict","policy":"relaxed"}'),
                    },
                )
                assert upload.status_code == 422

    asyncio.run(run())


def test_executor_queue_timeout_releases_permit_before_a_worker_is_free(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    async def run():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(1))
        busy, release, called = Event(), Event(), Event()

        def block():
            busy.set()
            assert release.wait(4)

        blocker = loop.run_in_executor(None, block)
        assert busy.wait(1)
        with Scanner(checks=Checks.only("file_safety")) as scanner:
            monkeypatch.setattr(scanner, "scan", lambda *a, **kw: called.set())
            app = create_app(scanner, max_pending=1, scan_timeout=0.05)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://service"
            ) as client:
                try:
                    for _ in range(3):
                        response = await client.post("/v1/scan", files={"file": ("blob", b"x" * 1024)})
                        assert response.status_code == 504
                finally:
                    release.set()
                    await blocker
                assert (await client.post("/v1/plan", json={})).status_code == 200
                assert not called.is_set()

    asyncio.run(run())


def test_lifespan_stops_partial_uploads_before_scanner_shutdown(monkeypatch):
    from starlette import formparsers

    opened = []
    original = formparsers.SpooledTemporaryFile

    def capture(*args, **kwargs):
        stream = original(*args, **kwargs)
        opened.append(stream)
        return stream

    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", capture)

    async def run():
        scanner = Scanner(checks=Checks.only("file_safety"))
        app = create_app(scanner, upload_timeout=5)
        waiting = asyncio.Event()

        async def stream():
            yield b'--test\r\nContent-Disposition: form-data; name="file"; filename="blob"\r\n\r\ndata'
            waiting.set()
            await asyncio.Event().wait()

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://service"
        ) as client:
            async with app.router.lifespan_context(app):
                pending = asyncio.create_task(
                    client.post(
                        "/v1/scan",
                        content=stream(),
                        headers={"content-type": "multipart/form-data; boundary=test"},
                    )
                )
                await asyncio.wait_for(waiting.wait(), 1)
                assert opened and not opened[0].closed
            assert scanner._closed and opened[0].closed
            assert (await asyncio.wait_for(pending, 1)).status_code == 503
            assert (await client.post("/v1/plan", json={})).status_code == 503

    asyncio.run(run())


def test_lifespan_waits_for_active_worker_and_refuses_new_work(monkeypatch):
    from concurrent.futures import CancelledError
    from threading import Event

    async def run():
        entered, cancelled, release = Event(), Event(), Event()

        def slow(*args, _cancelled, **kwargs):
            entered.set()
            assert _cancelled.wait(4)
            cancelled.set()
            assert release.wait(4)
            raise CancelledError

        scanner = Scanner(checks=Checks.only("file_safety"))
        monkeypatch.setattr(scanner, "scan", slow)
        app = create_app(scanner)
        shutdown = asyncio.Event()
        started = asyncio.Event()

        async def lifespan():
            async with app.router.lifespan_context(app):
                started.set()
                await shutdown.wait()

        service = asyncio.create_task(lifespan())
        await asyncio.wait_for(started.wait(), 2)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://service"
        ) as client:
            pending = asyncio.create_task(client.post("/v1/scan", json={"text": "waiting"}))
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                shutdown.set()
                assert await asyncio.to_thread(cancelled.wait, 2)
                assert not service.done() and not scanner._closed
                assert (await client.post("/v1/plan", json={})).status_code == 503
            finally:
                shutdown.set()
                release.set()
            assert (await asyncio.wait_for(pending, 2)).status_code == 503
            await asyncio.wait_for(service, 2)
            assert scanner._closed

    asyncio.run(run())
