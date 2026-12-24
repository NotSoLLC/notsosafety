"""Verify telemetry without real media or CUDA hardware."""

import unittest
import time
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

import numpy as np

from notsosafety.gpu import scorer
from notsosafety.gpu.vision_metrics import VisionMetrics, StreamTimer

from notsosafety.gpu.gpu_memory import GpuMemoryGuard


class VisionMetricsTests(unittest.TestCase):
    def setUp(self):
        self.metrics = VisionMetrics()

    def test_guard_scrapes_read_only_cached_values(self):
        cuda = MagicMock()
        guard = GpuMemoryGuard(cuda, 'cuda', 4096)
        self.metrics.memory_guard = guard
        info = {'inference_waiting': {}, 'active_stages': {}, 'scan_counts': {}}
        guard.decoder_result(True)
        output = self.metrics.render(info)
        self.assertIn(
            b'nsb_gpu_memory_bytes{device="cuda:0",kind="target_free",service="notsosafety"} 4096.0', output
        )
        self.assertIn(
            b'nsb_gpu_memory_events_total{device="cuda:0",event="decoder_recovered",service="notsosafety"} 1.0',
            output,
        )
        self.assertIn(b'nsb_gpu_memory_reclaimed_bytes_total{device="cuda:0",service="notsosafety"} 0.0', output)
        self.assertEqual(self.metrics.render(info), output)
        self.assertFalse(cuda.mock_calls)
        self.metrics.memory_guard = None
        self.assertNotIn(b'nsb_gpu_memory_', self.metrics.render(info))

    def test_forward_wait_and_cache_are_separate(self):
        def predict(inputs):
            self.metrics.last_gpu_seconds = 0.007
            return np.zeros((len(inputs), 2), dtype=np.float32)

        network = {
            'model_name': 'test',
            'device': 'cpu',
            'image_size': 1,
            'forward': predict,
            'labels': ['photo', 'explicit'],
            'block_rule': {
                'labels': ['explicit'],
                'style_label': 'photo',
                'style_cut': 0.5,
                'photo': 0.5,
                'drawn': 0.5,
            },
        }
        with patch.object(scorer, '_load_network', return_value=network):
            model = scorer.NotSoSafetyScorer(metrics=self.metrics)
        for pool in (model.video_executor, model.video_score_executor, model.executor, model.png_executor):
            self.addCleanup(pool.shutdown)
        model.tile_batches = scorer.TileBatches(2, 16)
        inputs = np.zeros((8, 3, 1, 1), np.float32)
        keys = [(8, i, bytes([i])) for i in range(8)]
        for i in range(2):
            model.run(inputs, keys=keys, deadline=time.monotonic() + 3)
        events = self.metrics.recent(0)['events']
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['gpu'], 0.007)
        self.assertEqual(events[0]['lane'], 'video')
        self.assertGreaterEqual(events[0]['wait'], 0)
        self.assertFalse(self.metrics.recent(events[0]['seq'])['events'])
        output = self.metrics.render(model.video_decode_info())
        self.assertIn(b'notsosafety_model_gpu_seconds_count{lane="video",size="8"} 1.0', output)
        self.assertIn(b'notsosafety_queue_seconds_count{lane="video"} 2.0', output)
        self.assertIn(b'notsosafety_video_outcomes_total{reason="memory"} 0.0', output)

    def test_pending_events_never_block_or_count_twice(self):
        a, b = MagicMock(), MagicMock()
        a.elapsed_time.return_value = 5
        b.query.side_effect = [False, True]
        timer = StreamTimer(
            self.metrics, SimpleNamespace(cuda=SimpleNamespace(Event=MagicMock(side_effect=[a, b])))
        )
        timer.stop('thumbnail', timer.start('thumbnail', every=16))
        self.assertIsNone(timer.start('thumbnail', every=16))
        timer.collect()
        a.elapsed_time.assert_not_called()
        timer.collect()
        timer.collect()
        a.elapsed_time.assert_called_once_with(b)
        b.synchronize.assert_not_called()
        self.assertEqual(
            self.metrics.registry.get_sample_value(
                'notsosafety_video_gpu_seconds_sum', {'stage': 'thumbnail'}
            ),
            0.005,
        )

    def test_recent_history_is_bounded(self):
        for _ in range(4200):
            self.metrics.request('images', time.monotonic(), 'ok', 1, 1)
        result = self.metrics.recent(0)
        self.assertEqual(len(result['events']), 4096)
        self.assertEqual(result['seq'], 4200)
