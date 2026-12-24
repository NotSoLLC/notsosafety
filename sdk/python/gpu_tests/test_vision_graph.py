import unittest
from unittest.mock import patch

from notsosafety.gpu.vision_graph import VisionGraph


class GraphTest(unittest.TestCase):
    def test_disabled(self):
        graph = VisionGraph(lambda x: x + 1)
        self.assertEqual(graph(7), 8)
        self.assertEqual(graph.stats(), {'state': 'disabled', 'replays': 0})

    def test_replay_and_fallback(self):
        try:
            import torch
        except ImportError:
            self.skipTest('requires torch')
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            self.skipTest('requires CUDA BF16')
        device = torch.device('cuda')
        graph = VisionGraph(lambda batch: torch.sigmoid(batch.float().mean((2, 3))))
        graph.capture(device, torch.bfloat16, 32)
        self.assertEqual(graph.state, 'ready')
        with torch.inference_mode():
            for _ in range(3):
                batch = torch.randn((8, 32, 32, 3), dtype=torch.bfloat16, device=device).permute(0, 3, 1, 2)
                for view in (batch, batch[:3], batch.contiguous(), batch.float()):
                    self.assertTrue(torch.equal(graph(view), graph.predict(view)))
        self.assertEqual(graph.replays, 3)
        failed = VisionGraph(lambda x: x)
        with patch.object(failed, '_capture', side_effect=RuntimeError('no memory')), self.assertLogs():
            failed.capture(device, torch.bfloat16, 32)
        self.assertEqual(failed.state, 'fallback')
        self.assertIs(failed(batch), batch)
