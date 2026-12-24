"""Disk-backed transfer and external vision regressions. Uses no model downloads."""
import asyncio
import io

import httpx
import pytest

from notsosafety import AsyncScanner, Checks, FileLimits, RemoteError, Scanner

pytest.importorskip("fastapi")
pytest.importorskip("python_multipart")
from notsosafety.omni.artifacts import threshold_table
from notsosafety.omni.server import create_app


def test_stream(tmp_path):
    spool = tmp_path / "private"
    spool.mkdir()
    fixture = tmp_path / "image.png"
    image = pytest.importorskip("PIL.Image")
    buf = io.BytesIO()
    image.new("RGB", (128, 128), "green").save(buf, "PNG", compress_level=0)
    data = buf.getvalue()
    fixture.write_bytes(data)

    class GPU:
        size, revision, precision, device = "large", "test", "bfloat16", "cuda"
        valid = True

        def vision_batch(self, images):
            return [dict.fromkeys(threshold_table({"vision": "large"}), 0.0) if self.valid else {} for _ in images]

        def ready(self):
            return True

        def close(self):
            pass

    async def run():
        gpu = GPU()
        with Scanner(vision="large", vision_backend=gpu, checks=Checks(text=False, qr_code=False),
                     file_limits=FileLimits(max_input_bytes=8192), network="offline") as scanner:
            with pytest.raises(ValueError):
                create_app(scanner, spool_dir=spool)
            app = create_app(scanner, spool_dir=spool, max_stream_bytes=len(data), api_key="test")
            async with AsyncScanner.remote(base_url="http://sdk", api_key="test",
                                           transport=httpx.ASGITransport(app=app)) as client:
                assert (await client.plan())["capabilities"]["max_stream_bytes"] == len(data)
                result = await client.scan_file(fixture)
                assert result.settings.devices.vision.device == "cuda"
                assert result.coverage.vision.scored == 1
                assert not result.errors
                gpu.valid = False
                assert (await client.scan_file(fixture)).coverage.vision.status == "error"
                fixture.write_bytes(b"\x00" * len(data))
                assert (await client.scan_file(fixture)).decision == "incomplete"
                fixture.write_bytes(data + b"!")
                with pytest.raises(RemoteError) as error:
                    await client.scan_file(fixture)
                assert error.value.status_code == 413
            async with httpx.AsyncClient(base_url="http://sdk", transport=httpx.ASGITransport(app=app)) as http:
                path = "/v1/scan/file"
                assert (await http.post(path, content=data)).status_code == 401
                headers = {"Authorization": "Bearer test", "Content-Type": "application/octet-stream",
                           "Content-Length": str(len(data))}
                assert (await http.post(path, headers=headers, content=data[:-1])).status_code == 422
            assert not list(spool.iterdir())

    asyncio.run(run())
