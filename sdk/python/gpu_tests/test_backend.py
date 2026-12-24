"""Backend lifetime, admission, authentication and local frame parity."""
import io
import os
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from PIL import Image

from notsosafety.gpu import NativeVision, GpuMemoryGuard, ScorerLost
from notsosafety.gpu.scorer import _rgb_tiles, _decode_tile_pixels
from notsosafety.gpu.server import create_app


class BackendTest(unittest.TestCase):
    def test_guard_and_shutdown(self):
        model = Mock(model_name="test", device="cuda:bfloat16", lost=False, refusing=False)
        with patch.dict(os.environ, NOTSOSAFETY_GPU_FREE_MIB="1792"), \
                patch("notsosafety.gpu.NotSoSafetyScorer", return_value=model), \
                patch.object(GpuMemoryGuard, "start") as start, patch.object(GpuMemoryGuard, "stop") as stop:
            backend = NativeVision("test")
            self.assertEqual(model.memory_guard.device_name, "cuda:0")
            self.assertIs(model.memory_guard, backend.metrics.memory_guard)
            self.assertTrue(backend.ready())
            model.lost = model.refusing = True
            self.assertFalse(backend.ready())
            with self.assertRaises(ScorerLost):
                backend.vision_batch([])
            backend.close()
            backend.close()
            start.assert_called_once()
            stop.assert_called_once()
            model.close.assert_called_once()
            self.assertIsNone(model.memory_guard)

    def test_no_device_downgrade(self):
        model = Mock(model_name="test", device="cpu:float32", lost=False)
        with patch("notsosafety.gpu.NotSoSafetyScorer", return_value=model):
            with self.assertRaises(RuntimeError):
                NativeVision("test", device="cuda")
            model.close.assert_called_once()

    def test_rgb_tiles_match_encoded_path(self):
        for size in [(50, 100), (768, 128), (384, 384), (140, 800)]:
            image = Image.effect_noise(size, 10).convert("RGB")
            encoded = io.BytesIO()
            image.save(encoded, "PNG")
            a, b = _rgb_tiles(image, 384), _decode_tile_pixels(encoded.getvalue(), 384)
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assertTrue((x == y).all())

    def test_separate_keys_and_pre_body_auth(self):
        engine = Mock(spec=NativeVision)
        engine.scorer, engine.metrics, engine.video_head = Mock(), Mock(), None
        scanner = Mock(vision_backend=engine)
        with self.assertRaises(ValueError):
            create_app(scanner, api_key="same", vision_api_key="same")
        with patch("notsosafety.gpu.server.create_sdk_app"):
            client = TestClient(create_app(scanner, api_key="files", vision_api_key="vision"))
            for path in ("/score", "/score-animation", "/decode-video", "/metrics", "/diagnostics/timings"):
                for key in ("Bearer files", "", "Bearer invalid"):
                    self.assertEqual(client.post(path, headers={"Authorization":key}, content=b"!").status_code, 401)
            self.assertEqual(client.post("/score", headers={"Authorization":"Bearer vision"},
                                         json={"images":[]}).status_code, 422)
