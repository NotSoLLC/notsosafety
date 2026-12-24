"""Eligibility, initial batch stopping and pixel parity for CPU video preparation."""

import os
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from notsosafety.gpu import scorer
from notsosafety.gpu.video_hybrid import HybridDecoder, Prepared, _cpu_capacity, _CutPrefetch, _CutPrefix


class HybridTest(unittest.TestCase):
    def settings(self, workers='1', native=None):
        with patch.dict(os.environ, NOTSOSAFETY_HYBRID_WORKERS=workers, NOTSOSAFETY_HYBRID_MIN_SECONDS='90'):
            decoder = HybridDecoder(native or SimpleNamespace(video_yuv420_720=True, VideoSafetyTracker=True))
        self.addCleanup(decoder.pool.shutdown)
        return decoder

    def test_guard_and_slot_limit(self):
        decoder = self.settings()
        args = (1280, 720, 2700, 30, 1024, True)
        self.assertTrue(decoder.eligible(*args))
        for i, other in enumerate((1920, 1080, 2699, 0, 512, False)):
            self.assertFalse(decoder.eligible(*args[:i], other, *args[i + 1 :]))
        self.assertFalse(self.settings('0').eligible(*args))
        self.assertFalse(self.settings(native=SimpleNamespace()).eligible(*args))
        self.assertTrue(decoder.slots.acquire(blocking=False))
        self.assertFalse(decoder.slots.acquire(blocking=False))
        decoder.slots.release()
        with self.assertRaises(ValueError):
            self.settings('3')

    def test_adaptive_threads(self):
        with patch.dict(os.environ, NOTSOSAFETY_HYBRID_THREADS='16', NOTSOSAFETY_HYBRID_BURST_THREADS='32'):
            decoder = self.settings()
            pair = self.settings('2')
        with patch('notsosafety.gpu.video_hybrid._cpu_capacity', return_value=80), patch('os.getloadavg') as load:
            load.return_value = (32, 30, 20)
            self.assertEqual(decoder.decoder_threads(), 32)
            self.assertEqual(pair.decoder_threads(), 16)
            load.return_value = (44, 20, 10)
            self.assertEqual(decoder.decoder_threads(), 16)
            load.side_effect = OSError
            self.assertEqual(decoder.decoder_threads(), 16)
        with patch('notsosafety.gpu.video_hybrid._cpu_capacity', return_value=None):
            self.assertEqual(decoder.decoder_threads(), 16)
        with patch('os.sched_getaffinity', return_value=set(range(80)), create=True):
            with patch('pathlib.Path.read_text', return_value='600000 100000'):
                self.assertEqual(decoder.decoder_threads(), 6)
            with patch('pathlib.Path.read_text', return_value='max 100000'):
                self.assertEqual(_cpu_capacity(), 80)
            with patch('pathlib.Path.read_text', side_effect=OSError):
                self.assertIsNone(_cpu_capacity())

    def test_cut_prefetch_is_bounded_and_stable(self):
        cuts = _CutPrefetch({0, 1600}, 4, 44)
        self.assertEqual(cuts.offer(5, 0.4), [])
        cuts.offer(7, 0.9)
        cuts.offer(20, 0.9)
        cuts.offer(48, 0.8)
        self.assertEqual(cuts.offer(100, 0.7), [7, 20, 48])
        picks = []
        for i in range(101, 1600):
            picks.extend(cuts.offer(i, i / 1600))
        self.assertLessEqual(len(picks) + 3, 42)
        self.assertEqual(len(picks), len(set(picks)))
        self.assertEqual(_CutPrefetch({0, 1}, 1, 2).offer(0, 0.8), [])

    def test_workload_does_not_bypass_cpu_limits(self):
        with patch.dict(os.environ, NOTSOSAFETY_HYBRID_WORKLOAD='1', NOTSOSAFETY_HYBRID_THREADS='16',
                        NOTSOSAFETY_HYBRID_BURST_THREADS='32'):
            decoder = self.settings()
        codec = SimpleNamespace(has_b_frames=False, bit_rate=1200000)
        with patch('notsosafety.gpu.video_hybrid._cpu_capacity', return_value=80) as capacity, \
                patch('os.getloadavg', return_value=(1, 1, 1)):
            self.assertEqual(decoder.decoder_threads(codec, 30), 16)
            self.assertEqual(decoder.decoder_threads(codec, 60), 32)
            codec.bit_rate = None
            self.assertEqual(decoder.decoder_threads(codec, 30), 32)
            codec.bit_rate, codec.has_b_frames = 1200000, True
            self.assertEqual(decoder.decoder_threads(codec, 30), 32)
            capacity.return_value = 6
            self.assertEqual(decoder.decoder_threads(codec, 30), 6)

    @unittest.skipUnless(hasattr(scorer._native, 'video_scene_spikes'), 'needs the production selector')
    def test_confirmed_prefix_survives_unknown_cuts(self):
        rng = np.random.default_rng(1847)
        threshold = scorer.VIDEO_SCENE_THRESHOLD * scorer.VIDEO_SCENE_SCALE
        confirmed = 0
        for n, budget in [(95, 24), (997, 40), (4500, 120), (6137, 119), (1001, 21)]:
            times = [i / 15 for i in range(n)]
            base = set(scorer._select_timeline_indices(times, [], max_frames=budget))
            gap = max(1, n // (budget * 4))
            for density in (0.004, 0.05, 0.5, 1.0):
                values = rng.choice([threshold, 0.4, 0.7], size=n)
                values[rng.random(n) > density] = 0
                scores = values.tolist()
                proof = _CutPrefix(scorer._native, base, gap, budget, threshold)
                saved = set()
                previous = []
                for i, score in enumerate(scores):
                    if score >= threshold and all(abs(j - i) >= gap for j in base):
                        saved.add(i)
                    if proof.bucket(max(0, i + 1 - gap)) <= proof.closed:
                        continue
                    proof.advance(scores[:i + 1], saved)
                    self.assertEqual(previous, proof.order[:len(previous)])
                    previous = proof.order
                    confirmed += len(previous) >= 8
                    for tail in (scores[i + 1:], [0.0] * (n - i - 1), [1.0] * (n - i - 1)):
                        final = scorer._select_timeline_indices(times, scores[:i + 1] + tail, max_frames=budget)
                        self.assertEqual(previous, final[:len(previous)])
        self.assertGreater(confirmed, 20)

    @unittest.skipUnless(hasattr(scorer._native, 'VIDEO_THUMBNAIL_AVX512'), 'needs updated native module')
    def test_fused_tracking_and_strided_pixel_parity(self):
        render = scorer._native.video_yuv420_720
        standard = scorer._ThumbnailAnalysis()
        fused = scorer._ThumbnailAnalysis()
        scalar = scorer._ThumbnailAnalysis()
        rng = np.random.default_rng(247)
        for i in range(64):
            layout = [1280 + i, 640 + i, 640 + 2 * i]
            y, u, v = [
                rng.integers(256, size=pitch * h, dtype=np.uint8)
                for pitch, h in zip(layout, [720, 360, 360])
            ]
            if i < 16:
                y.fill(235 if i % 2 else 16)
                u.fill(128)
                v.fill(128)
            args = y, u, v, layout
            expected = render(*args, True, False)
            np.testing.assert_array_equal(expected, render(*args, True))
            flash, scene = (True, True) if i < 16 else (i % 3 != 0, i % 4 != 0)
            diff = standard.tracker.push(expected.tobytes(), flash, scene)
            self.assertEqual(fused.tracker.push_yuv420_720(*args, flash, scene), diff)
            self.assertEqual(scalar.tracker.push_yuv420_720(*args, flash, scene, False), diff)
        self.assertTrue(standard.tracker.events()[0][0])
        self.assertEqual(fused.tracker.events(), standard.tracker.events())
        self.assertEqual(scalar.tracker.events(), standard.tracker.events())
        for planes, strides in [((y, u, v[:-1]), layout), ((y, u, v), [1280, 639, 640])]:
            with self.assertRaises(ValueError):
                fused.tracker.push_yuv420_720(*planes, strides, True, True)

    def test_prepared_batch_stops_before_next_forward(self):
        from notsosafety.gpu.vision_review import VisionFramePolicy as Policy

        labels = list((Policy.VISION_CATEGORIES | Policy.VISION_SCORE_ONLY).values())
        rule = {
            'labels': ['vision/nudity/genitalia_male'],
            'style_label': 'vision/medium/photo',
            'style_cut': 0.5,
            'photo': 0.5,
            'drawn': 0.5,
        }
        calls = []

        def predict(tiles, batch_size, deadline):
            calls.append([int(t[0, 0, 0]) for t in tiles])
            probs = np.zeros((len(tiles), len(labels)), np.float32)
            probs[:, labels.index(rule['style_label'])] = 1
            probs[2, labels.index(rule['labels'][0])] = 0.99
            return probs

        config = {
            'model_name': 'test',
            'device': 'cpu',
            'image_size': 4,
            'labels': labels,
            'block_rule': rule,
            'forward': None,
        }
        with patch.object(scorer, '_load_network', return_value=config):
            model = scorer.NotSoSafetyScorer()
        for pool in vars(model).values():
            if isinstance(pool, ThreadPoolExecutor):
                self.addCleanup(pool.shutdown)
        self.addCleanup(model.hybrid.pool.shutdown)
        model._predict_tiles = predict
        progress = scorer._VideoProgress('timeline')
        ready = {}
        prefix = scorer._PrefixScoring(model, progress, True, True, None)
        self.addCleanup(prefix.close)
        for i in range(16):
            ready[i] = Future()
            ready[i].set_result(Prepared(np.zeros((6, 10, 3), np.uint8), np.full((4, 4, 3), i, np.uint8)))
            prefix.offer_prepared(ready)
        results, blocked = prefix.finish(list(ready))
        self.assertTrue(blocked)
        self.assertEqual(len(results), 8)
        self.assertEqual(sum(row is not None for row in results), 3)
        self.assertEqual(calls, [list(range(8))])
        self.assertEqual(prefix.finish([0, 1, 10]), ([], False))

    @unittest.skipUnless(hasattr(scorer._native, 'video_yuv420_720'), 'needs the hybrid Rust extension')
    def test_strided_planes_and_invalid_layouts(self):
        render = scorer._native.video_yuv420_720
        y = np.full(1312 * 720, 16, np.uint8)
        uv = np.full(672 * 360, 128, np.uint8)
        layout = [1312, 672, 672]
        thumb = render(y, uv, uv, layout, True)
        self.assertEqual(thumb.size, 96 * 160 * 3)
        self.assertFalse(thumb.any())
        y[:] = 255
        full = render(y, uv, uv, layout, False)
        self.assertEqual(full.size, 576 * 1024 * 3)
        self.assertTrue((full == 255).all())
        for planes, strides in [((y[:-1], uv, uv), layout), ((y, uv, uv), [1280, 639, 640])]:
            with self.assertRaises(ValueError):
                render(*planes, strides, True)

    @unittest.skipUnless(hasattr(scorer._native, 'video_yuv420_720'), 'needs the hybrid Rust extension')
    def test_matches_cuda_random_yuv(self):
        import torch

        from notsosafety.gpu.video_cuda import Analyzer

        if not torch.cuda.is_available():
            self.skipTest('requires CUDA')
        cvt = Analyzer(scorer._get_srgb_lut())
        rng = np.random.default_rng(274)
        for _ in range(4):
            y = rng.integers(256, size=(720, 1280), dtype=np.uint8)
            u, v = rng.integers(256, size=(2, 360, 640), dtype=np.uint8)
            uv = np.stack([u, v], axis=2).reshape(360, 1280)
            frame = torch.as_tensor(np.concatenate([y, uv]), device='cuda')
            rgb = cvt.rgb(frame, 720, 1280)
            for thumb in (True, False):
                gold = (
                    scorer._gpu_thumb_chw_u8(rgb, 96, 160).permute(1, 2, 0)
                    if thumb
                    else scorer._fit_candidate(rgb, 1024)
                )
                got = scorer._native.video_yuv420_720(
                    y.ravel(), u.ravel(), v.ravel(), [1280, 640, 640], thumb
                )
                np.testing.assert_array_equal(got, gold.cpu().numpy().ravel())
