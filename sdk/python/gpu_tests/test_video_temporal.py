"""Exercise the optional clip head without a GPU."""
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


@unittest.skipUnless(os.getenv('NOTSOSAFETY_TEMPORAL_MODEL'), 'requires the temporal worker')
class VideoEvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from notsosafety.gpu.video_temporal import load_head

        path = Path(os.environ['NOTSOSAFETY_TEMPORAL_MODEL'])
        labels = json.loads((path / 'config.json').read_text())['labels']
        cls.head = load_head(path, SimpleNamespace(labels=labels, feature_graph=object()))

    def setUp(self):
        from notsosafety.gpu.video_temporal import VideoEvidence

        self.ev = VideoEvidence(self.head)
        self.row = {
            'scores': dict.fromkeys(self.head.labels, 0.0),
            '_trial': (np.zeros(1152, np.float32), np.zeros(len(self.head.labels), np.float32)),
        }
        self.result = {'vision_results': [self.row, self.row.copy()], 'timestamps_s': [0.0, 0.1]}

    def test_clear(self):
        self.ev.finish(self.result, True, True)
        self.assertNotIn('_trial', self.row)
        self.assertEqual(list(self.ev.payload['scores']), list(self.head.labels))
        self.assertTrue(all(0 <= v <= 1 for v in self.ev.payload['scores'].values()))

    def test_strong(self):
        self.row['scores']['vision/medium/photo'] = 1.0
        self.row['scores']['vision/nudity/genitalia_male'] = 0.64
        self.result['vision_results'][1] = None
        self.ev.finish(self.result, True, True)
        self.assertIsNone(self.ev.payload['scores'])

    def test_missing_tail(self):
        self.result['vision_results'][1] = None
        with self.assertRaises(ValueError):
            self.ev.finish(self.result, True, True)

    def test_animation_matches_image_tiles_and_honors_weak_then_strong_stop(self):
        from concurrent.futures import ThreadPoolExecutor
        from io import BytesIO
        from unittest.mock import patch

        from PIL import Image
        from notsosafety.gpu import scorer
        from notsosafety.gpu.video_temporal import VideoEvidence

        labels = self.head.labels
        photo, act, animal = 'vision/medium/photo', 'vision/sexual/act', 'vision/animal/sex_act'
        rule = {'labels': [act, animal], 'style_label': photo, 'style_cut': .5, 'photo': .38, 'drawn': .95}
        calls = []

        def forward(batch, *, with_features=False):
            calls.append(with_features)
            values = np.zeros((len(batch), len(labels)), np.float32)
            values[:, labels.index(photo)] = .97
            values[:, labels.index(act)] = .446
            values[:, labels.index(animal)] = np.where(batch[:, 0, 2, 2] > 0, .9, .505)
            if with_features:
                return np.concatenate([values, values, np.zeros((len(batch), 1152), np.float32)], axis=1)
            return values

        fixture = {'model_name': 'fixture', 'device': 'cpu', 'image_size': 4, 'labels': labels,
                   'block_rule': rule, 'forward': forward, 'feature_graph': object()}
        with patch.object(scorer, '_load_network', return_value=fixture):
            model = scorer.NotSoSafetyScorer(batch_size=2)
        for pool in vars(model).values():
            if isinstance(pool, ThreadPoolExecutor):
                self.addCleanup(pool.shutdown)
        self.addCleanup(model.hybrid.pool.shutdown)

        def sample(size, red):
            buf = BytesIO()
            Image.new('RGB', size, (red, 0, 0)).save(buf, 'JPEG')
            return buf.getvalue()

        dark, strip, bright = sample((4, 4), 0), sample((20, 4), 0), sample((4, 4), 255)
        frames = [dark, strip, dark]
        expected = model.score(frames)
        calls.clear()
        with patch.object(self.head, 'calibrated_probs', wraps=self.head.calibrated_probs) as predict:
            rows = model.score_animation(frames, [0, .08, .2], self.ev, stop_on_flag=True)
            np.testing.assert_allclose(predict.call_args.args[2].numpy(), [[0, .08, .12]], atol=1e-6)
            evidence = rows[0].pop('video_evidence')
            self.assertEqual(list(evidence['scores']), labels)
            self.assertEqual(rows, expected)
            self.assertTrue(calls and all(calls))
            calls.clear()
            rows = model.score_animation([dark, bright, dark], [0, .1, .2], VideoEvidence(self.head), stop_on_flag=True)
            self.assertIsNone(rows[0]['video_evidence']['scores'])
            self.assertNotIn('_trial', rows[1])
            self.assertIsNone(rows[2])
            self.assertEqual(calls, [True])
            predict.assert_called_once()

    @unittest.skipUnless(os.getenv('NOTSOSAFETY_TEST_FLASH'), 'requires the 96-second late-flash fixture')
    def test_block_skips_classification_but_preserves_late_flash(self):
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import patch

        from notsosafety.gpu import scorer

        labels = list(self.head.labels)
        label = 'vision/nudity/genitalia_male'
        rule = {'labels': [label], 'style_label': 'vision/medium/photo', 'style_cut': .5, 'photo': .5, 'drawn': .5}
        fixture = {'model_name': 'fixture', 'device': 'cpu', 'image_size': 32, 'labels': labels, 'block_rule': rule, 'forward': None}
        with patch.object(scorer, '_load_network', return_value=fixture):
            model = scorer.NotSoSafetyScorer()
        for pool in vars(model).values():
            if isinstance(pool, ThreadPoolExecutor):
                self.addCleanup(pool.shutdown)
        self.addCleanup(model.hybrid.pool.shutdown)
        progress = scorer._VideoProgress('timeline')
        progress.trial = self.ev

        def strong(inputs, *, deadline, features):
            self.assertTrue(features)
            out = np.zeros((len(inputs), 2 * len(labels) + 1152), np.float32)
            out[0, labels.index(label)] = 0.99
            return out

        with patch.object(model, 'run', side_effect=strong) as predict:
            result = model.hybrid.scan(
                model, os.environ['NOTSOSAFETY_TEST_FLASH'], progress=progress, fps=30, count=2880,
                flash_step=1 / 24, scene_step=1 / 24, flash_limit=float('inf'), long_video=False,
                max_frames=120, stop=True, adult=True, deadline=None,
            )
        self.ev.finish(result, True, True)
        self.assertEqual(predict.call_count, 1)
        self.assertIsNone(self.ev.payload['scores'])
        self.assertEqual(sum(r is not None for r in result['vision_results']), 1)
        self.assertEqual(len(result['timestamps_s']), 88)
        self.assertTrue(result['flashing']['triggered'])
        self.assertGreater(result['flashing']['worst_window_start_s'], 90)


class TemporalReuseTest(unittest.TestCase):
    def test_exact_batch_only_scoped_to_one_request(self):
        from unittest.mock import Mock
        from notsosafety.gpu import scorer
        import threading
        import time
        from collections import Counter

        model = Mock(refusing=False, _video_stats_lock=threading.Lock(), _scan_counts=Counter())
        model.run.side_effect = lambda batch, **kw: batch[:, 0, 0, 0].copy()
        clip = scorer._VideoProgress()
        dark = np.zeros((3, 3, 3), dtype=np.uint8)
        bright = dark.copy()
        bright[0, 0, 0] = 255

        def predict(tiles, progress=clip, deadline=None):
            return scorer.NotSoSafetyScorer._temporal_features(model, tiles, progress, deadline)

        expected = predict([dark, bright])
        np.testing.assert_array_equal(expected, predict([dark.copy(), bright.copy()]))
        self.assertEqual(model.run.call_count, 1)
        with self.assertRaises(scorer.UnsupportedVideoDecode):
            predict([dark, bright], deadline=time.monotonic() - 1)
        model.refusing = True
        with self.assertRaises(scorer.ScorerLost):
            predict([dark, bright])
        model.refusing = False
        np.testing.assert_array_equal(expected[::-1], predict([bright, dark]))
        predict([bright])
        predict([bright], scorer._VideoProgress())
        self.assertEqual(model.run.call_count, 4)
        self.assertEqual(model._scan_counts["reused_temporal_batches"], 1)
