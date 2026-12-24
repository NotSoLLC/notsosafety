"""Check tile reuse against the original, uncompressed batches without CUDA or weights."""

import io
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
from PIL import Image

from notsosafety.gpu import scorer


SIZE = 4
WAIT = 5.0


def tile(value):
    return np.full((SIZE, SIZE, 3), value, dtype=np.uint8)


def png(pixels):
    output = io.BytesIO()
    Image.fromarray(pixels).save(output, format='PNG')
    return output.getvalue()


def original_batch(tiles):
    return np.stack([
        ((np.asarray(t, dtype=np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)
        for t in tiles
    ])


def probabilities(batch):
    # Make a change in either the batch length or the row visible in every prediction.
    length = len(batch)
    offset = (length * 8 + np.arange(length, dtype=np.float32)) / 128
    return np.column_stack((
        offset + (batch[:, 0, 0, 0] + 1) / 4,
        offset + (batch[:, 2, -1, -1] + 1) / 4,
    ))


def reference(tiles, size):
    return np.concatenate([
        probabilities(original_batch(tiles[i:i + size])) for i in range(0, len(tiles), size)
    ])


class TileBatchTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.owners = set()
        self.model = self.make_model(self.forward)

    def make_model(self, forward):
        network = {
            'model_name': 'test', 'device': 'cpu', 'image_size': SIZE, 'forward': forward,
            'labels': ['photo', 'explicit'],
            'block_rule': {
                'labels': ['explicit'], 'style_label': 'photo',
                'style_cut': 0.5, 'photo': 0.5, 'drawn': 0.4,
            },
        }
        with patch.object(scorer, '_load_network', return_value=network):
            model = scorer.NotSoSafetyScorer(batch_size=2)
        self.addCleanup(model.executor.shutdown)
        self.addCleanup(model.png_executor.shutdown)
        self.addCleanup(model.video_executor.shutdown)
        return model

    def forward(self, batch):
        self.owners.add(threading.get_ident())
        self.assertEqual(batch.dtype, np.float32)
        self.assertEqual(batch.shape[1:], (3, SIZE, SIZE))
        if np.any(batch):  # warmup uses contiguous NCHW zeros
            self.assertEqual(batch.strides, original_batch([tile(0)] * len(batch)).strides)
        self.calls.append(batch.copy())
        return probabilities(batch)

    def check_tiles(self, tiles, size=2, **kwargs):
        actual = self.model._predict_tiles(tiles, size, **kwargs)
        np.testing.assert_array_equal(actual, reference(tiles, size))

    def test_repeated_batches_and_later_requests(self):
        tiles = [tile(1), tile(2), tile(1), tile(2)]
        self.check_tiles(tiles)
        self.check_tiles([tile(1), tile(2)], deadline=time.monotonic() + WAIT)
        self.assertEqual(len(self.calls), 1)
        np.testing.assert_array_equal(self.calls[0], original_batch(tiles[:2]))

    def test_alternating_misses_share_one_forward_at_original_slots(self):
        self.check_tiles([tile(10), tile(20)])
        self.check_tiles([tile(10), tile(30), tile(40), tile(20)])
        self.assertEqual(len(self.calls), 2)
        np.testing.assert_array_equal(self.calls[1], original_batch([tile(40), tile(30)]))
        stats = self.model.tile_batches.stats()
        self.assertEqual((stats['saved_batches'], stats['saved_tiles']), (1, 2))
        self.assertEqual((stats['requested_tiles'], stats['forward_tiles']), (6, 4))

    def test_lru_is_bounded_and_a_zero_limit_disables_reuse(self):
        with patch.dict('os.environ', NOTSOSAFETY_TILE_CACHE_SIZE='2'):
            small = self.make_model(self.forward)
        for value in (1, 2, 1, 3, 2):
            small._predict_tiles([tile(value)], 1)
        self.assertEqual(small.tile_batches.stats()['entries'], 2)
        self.assertEqual(len(self.calls), 4)

        with patch.dict('os.environ', NOTSOSAFETY_TILE_CACHE_SIZE='0'):
            disabled = self.make_model(self.forward)
        inputs = [tile(i % 2) for i in range(7)]
        np.testing.assert_array_equal(disabled._predict_tiles(inputs, 2), reference(inputs, 2))
        self.assertEqual([len(c) for c in self.calls[4:]], [2, 2, 2, 1])
        self.assertEqual(disabled.tile_batches.stats()['entries'], 0)

    def test_different_encodings_reuse_pixels_but_one_changed_pixel_is_a_miss(self):
        pixels = tile(52)
        blob = io.BytesIO()
        Image.fromarray(pixels).save(blob, format='BMP')
        first = self.model.score([png(pixels)])
        self.assertEqual(self.model.score([blob.getvalue()]), first)
        pixels[0, 0, 0] += 1
        self.assertNotEqual(self.model.score([png(pixels)]), first)
        self.assertEqual(len(self.calls), 2)

    def test_every_byte_value_and_full_size_tensor_strides(self):
        pixels = np.arange(384 * 384 * 3, dtype=np.uint8).reshape(384, 384, 3)
        for count in (1, 2, 8):
            tiles = [pixels] * count
            actual = scorer.normalize_tiles(np.stack(tiles))
            expected = original_batch(tiles)
            self.assertEqual(actual.strides, expected.strides)
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

    def test_slot_and_short_tail_are_distinct(self):
        self.check_tiles([tile(1), tile(2), tile(1)])
        self.assertEqual(sorted(map(len, self.calls)), [1, 2])
        self.check_tiles([tile(2), tile(1)])
        self.check_tiles([tile(1)], size=1)
        self.assertEqual(len(self.calls), 3)

    def test_score_preserves_invalid_positions_strip_maxima_and_duplicates(self):
        # A 12x4 strip at 25% overlap has starts 0, 3, 6 and 8, with no scaling.
        strip = np.zeros((SIZE, 12, 3), dtype=np.uint8)
        strip[:, 3, 0] = 255
        strip[:, 9, 2] = 230
        image = png(tile(14))
        buffers = [b'', image, b'bad', png(strip), image, png(tile(201))]
        tiles = [tile(14), *(strip[:, x:x + SIZE] for x in (0, 3, 6, 8)), tile(14), tile(201)]
        probs = reference(tiles, 3)
        summarize = self.model._summarize
        expected = [
            None, summarize(probs[0]), None, summarize(probs[1:5].max(axis=0)),
            summarize(probs[5]), summarize(probs[6]),
        ]
        self.assertEqual(self.model.score(buffers, batch_size=3), expected)
        self.assertEqual(self.model.score(buffers, batch_size=3), expected)
        self.assertEqual(sorted(map(len, self.calls)), [1, 3, 3])

    def test_warmup_always_runs(self):
        self.model.warmup()
        self.model.warmup()
        self.assertEqual(len(self.calls), 2)
        for batch in self.calls:
            np.testing.assert_array_equal(batch, np.zeros((1, 3, SIZE, SIZE), dtype=np.float32))

    def test_expired_deadline_even_on_hits(self):
        tiles = [tile(4), tile(8)]
        self.check_tiles(tiles)
        with self.assertRaisesRegex(scorer.UnsupportedVideoDecode, 'nvdec_timeout'):
            self.model._predict_tiles(tiles, 2, deadline=time.monotonic() - 1)
        self.assertEqual(len(self.calls), 1)

    def test_failure_and_nonfinite_results_are_not_reused(self):
        buffers = [png(tile(1)), png(tile(2))]
        original = self.model._forward

        def fail_then_nan(batch):
            result = original(batch)
            if len(self.calls) == 1:
                raise RuntimeError('forward failed')
            if len(self.calls) == 2:
                result[0, 1] = np.nan
            return result

        with patch.object(self.model, '_forward', fail_then_nan):
            with self.assertRaisesRegex(RuntimeError, 'forward failed'):
                self.model.score(buffers)
            with self.assertRaises(ValueError):
                self.model.score(buffers)
            self.check_tiles([tile(1), tile(2)])
            self.check_tiles([tile(1), tile(2)])
        self.assertEqual(len(self.calls), 3)

    def test_concurrent_identical_work_runs_once_on_inference_thread(self):
        started = threading.Event()
        release = threading.Event()
        original = self.model._forward
        callers = set()
        barrier = threading.Barrier(4, timeout=WAIT)

        def blocked(batch):
            started.set()
            self.assertTrue(release.wait(WAIT))
            return original(batch)

        def predict():
            callers.add(threading.get_ident())
            barrier.wait()
            self.check_tiles([tile(7), tile(9)])

        with patch.object(self.model, '_forward', blocked), ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(predict) for _ in range(4)]
            try:
                self.assertTrue(started.wait(WAIT))
            finally:
                release.set()
            for job in jobs:
                job.result(WAIT)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(self.owners), 1)
        self.assertTrue(self.owners.isdisjoint(callers))

    def test_same_model_name_does_not_share_predictions_between_instances(self):
        tiles = [tile(11), tile(20)]
        self.check_tiles(tiles)
        other = self.make_model(lambda batch: 1 - self.forward(batch))
        np.testing.assert_array_equal(other._predict_tiles(tiles, 2), 1 - reference(tiles, 2))
        self.assertEqual(len(self.calls), 2)


if __name__ == '__main__':
    unittest.main()
