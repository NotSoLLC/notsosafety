"""Exercise the HTTP routes during an inference failure without real model weights."""
from concurrent.futures import ThreadPoolExecutor
import threading
import unittest
from unittest.mock import patch, Mock

import numpy as np
from fastapi.testclient import TestClient
from notsosafety.gpu import NativeVision, scorer
from notsosafety.gpu.server import create_app


class WatchdogTest(unittest.TestCase):
    def setUp(self):
        self.forward = Mock(return_value=np.zeros((1, 2), dtype=np.float32))
        stub = dict(model_name="fixture", device="cpu:float32", labels=["photo", "test"],
                    block_rule=dict(labels=["test"], style_label="photo", style_cut=.5, photo=.5, drawn=.5),
                    image_size=4, forward=self.forward)
        with patch.object(scorer, "_load_network", return_value=stub):
            self.backend = NativeVision("fixture", device="cpu", video_decode="cpu")
        self.addCleanup(self.backend.close)
        with patch("notsosafety.gpu.server.create_sdk_app"):
            self.client = TestClient(create_app(Mock(vision_backend=self.backend),
                                                api_key="files", vision_api_key="vision"))
        self.addCleanup(self.client.close)
        self.model = self.backend.scorer
        self.input = np.zeros((1, 3, 4, 4), dtype=np.float32)
        self.forward.reset_mock()

    def assert_unavailable(self):
        health = self.client.get("/health")
        self.assertEqual((health.status_code, health.json()["status"]), (503, "lost"))
        self.assertFalse(self.backend.ready())
        response = self.client.post("/score", json={"images": ["aGk="]},
                                    headers={"Authorization": "Bearer vision"})
        self.assertEqual(response.status_code, 503)

    def test_stalled_inference_drops_queued_work_and_recovers(self):
        entered, release = threading.Event(), threading.Event()

        def stuck(data):
            entered.set()
            release.wait(5)
            return np.zeros((1, 2), dtype=np.float32)

        self.forward.side_effect = stuck
        with patch.multiple(scorer, LOST_AFTER_SECONDS=.2, LOST_POLL_SECONDS=.02), ThreadPoolExecutor(2) as pool:
            try:
                first = pool.submit(self.model.run, self.input)
                self.assertTrue(entered.wait(1))
                second = pool.submit(self.model.run, self.input)
                for job in (first, second):
                    with self.assertRaises(scorer.ScorerLost):
                        job.result(timeout=2)
                self.assert_unavailable()
            finally:
                release.set()
        self.model.executor.submit(lambda: None).result(timeout=2)
        self.forward.assert_called_once()
        self.assertTrue(self.backend.ready())

    def test_repeated_failures_block_until_retry(self):
        self.forward.side_effect = RuntimeError("Synthetic inference failure")
        with patch.multiple(scorer, LOST_AFTER_FAILURES=3, LOST_RETRY_SECONDS=60):
            for _ in range(3):
                with self.assertRaises(RuntimeError):
                    self.model.run(self.input)
            self.assert_unavailable()
            self.forward.side_effect = None
            with patch.object(scorer, "LOST_RETRY_SECONDS", 0):
                self.model.run(self.input)
            self.assertEqual(self.client.get("/health").status_code, 200)
            self.assertTrue(self.backend.ready())
