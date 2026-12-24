"""Exercise the real inference and decoder queues without CUDA, model files or a server."""

import threading
import time
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

from notsosafety.gpu import scorer


WAIT = 5.0


class VideoSchedulingTest(unittest.TestCase):
    def setUp(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = []
        self.owners = set()

        def forward(batch):
            self.owners.add(threading.get_ident())
            self.calls.append(batch.item())
            if batch.item() == 0:
                self.started.set()
                if not self.release.wait(WAIT):
                    raise AssertionError('blocked batch was never released')
            return batch

        network = {
            'model_name': 'test', 'device': 'cpu', 'image_size': 1, 'forward': forward,
            'labels': ['photo', 'explicit'],
            'block_rule': {
                'labels': ['explicit'], 'style_label': 'photo',
                'style_cut': 0.5, 'photo': 0.5, 'drawn': 0.5,
            },
        }
        self.network = network
        with patch.object(scorer, '_load_network', return_value=network), patch.dict(
            'os.environ', NOTSOSAFETY_NVDEC_INFLIGHT='1',
        ):
            self.model = scorer.NotSoSafetyScorer(video_decode_mode='cuda')
        self.model._nvdec_ok = True
        self.callers = ThreadPoolExecutor(max_workers=5)
        self.addCleanup(self.model.executor.shutdown)
        self.addCleanup(self.model.png_executor.shutdown)
        self.addCleanup(self.model.video_score_executor.shutdown)
        self.addCleanup(self.model.video_executor.shutdown)
        self.addCleanup(self.callers.shutdown)
        self.addCleanup(self.release.set)

    def block_image(self):
        active = self.callers.submit(self.model.run, np.array([0]))
        self.assertTrue(self.started.wait(WAIT))
        return active

    def enqueue(self, number, *, images, videos, video=False):
        deadline = time.monotonic() + WAIT if video else None
        result = self.callers.submit(self.model.run, np.array([number]), deadline=deadline)
        until = time.monotonic() + WAIT
        while time.monotonic() < until:
            counts = self.model.video_decode_info()['inference_waiting']
            if counts == {'images': images, 'video': videos}:
                return result
            time.sleep(0.001)
        self.fail(f'expected {images} images and {videos} video batches, got {counts}')

    def test_video_gets_next_turn_and_images_keep_progressing_on_one_thread(self):
        # Confirm each arrival before submitting the next, regardless of caller thread scheduling.
        requests = [
            self.block_image(),
            self.enqueue(1, images=1, videos=0),
            self.enqueue(2, images=2, videos=0),
            self.enqueue(3, images=2, videos=1, video=True),
            self.enqueue(4, images=2, videos=2, video=True),
        ]
        self.assertEqual(self.calls, [0])
        self.release.set()
        for i, future in enumerate(requests):
            self.assertEqual(future.result(WAIT).item(), i)
        self.assertEqual(self.calls, [0, 3, 1, 4, 2])
        self.assertEqual(len(self.owners), 1)

    def test_expired_video_never_starts_after_the_image_finishes(self):
        active = self.block_image()
        with self.assertRaisesRegex(scorer.UnsupportedVideoDecode, 'nvdec_timeout'):
            self.model.run(np.array([1]), deadline=time.monotonic() + 0.05)
        self.release.set()
        active.result(WAIT)
        self.model.run(np.array([2]))
        self.assertEqual(self.calls, [0, 2])
        self.assertFalse(self.model.lost)

    def test_timed_out_native_call_keeps_its_slot_until_it_stops(self):
        stopped = threading.Event()

        def decode(buffer, *, deadline, **kwargs):
            if buffer == b'slow':
                self.started.set()
                self.release.wait(WAIT)
                try:
                    scorer._check_deadline(deadline)
                except scorer.UnsupportedVideoDecode:
                    stopped.set()
                    raise
            return {'frames_b64': []}

        with patch.object(self.model, '_decode_video_nvdec_sync', decode):
            with patch.object(scorer, 'NVDEC_TIMEOUT_SECONDS', 0.1):
                with self.assertRaisesRegex(scorer.UnsupportedVideoDecode, 'nvdec_timeout'):
                    self.model.decode_video(b'slow')
            self.assertTrue(self.started.is_set())
            with self.assertRaisesRegex(scorer.UnsupportedVideoDecode, 'nvdec_busy'):
                self.model.decode_video(b'busy')
            info = self.model.video_decode_info()
            self.assertEqual(info['busy_fallbacks'], 1)
            self.assertEqual(info['outcomes']['timeout_timeline'], 1)
            self.release.set()
            # A barrier on the same worker also waits for its completion callback.
            self.model.video_executor.submit(lambda: None).result(WAIT)
            self.assertTrue(stopped.is_set())
            self.assertEqual(self.model.decode_video(b'next'), {'frames_b64': []})

    def test_scoring_worker_expires_even_if_native_frame_never_arrives(self):
        progress = scorer._VideoProgress(stage='extract')
        score = self.model.video_score_executor.submit(
            self.model._score_selected_frames, [Future()], progress, False, True, time.monotonic() + 0.05,
        )
        with self.assertRaisesRegex(scorer.UnsupportedVideoDecode, 'nvdec_timeout'):
            score.result(WAIT)
        self.assertFalse(self.calls)
        self.assertFalse(self.model.lost)

    def test_unknown_and_large_decodes_have_exclusive_surfaces(self):
        model = self.model
        a = model._reserve_surfaces(1920, 1080, None)
        b = model._reserve_surfaces(720, 1280, time.monotonic() + WAIT)
        model._release_surfaces(a)
        for size in ((3840, 2160), (0, 0)):
            with self.assertRaisesRegex(scorer.UnsupportedVideoDecode, 'nvdec_timeout'):
                model._reserve_surfaces(*size, time.monotonic() + 0.01)
        model._release_surfaces(b)
        big = model._reserve_surfaces(3840, 2160, time.monotonic() + WAIT)
        with self.assertRaisesRegex(scorer.UnsupportedVideoDecode, 'nvdec_timeout'):
            model._reserve_surfaces(320, 180, time.monotonic() + 0.01)
        model._release_surfaces(big)
        self.assertEqual(model._surface_units, 0)

    def test_two_decoders_report_independent_stages_and_timeout_owner(self):
        with patch.object(scorer, '_load_network', return_value=self.network), patch.dict(
            'os.environ', NOTSOSAFETY_NVDEC_INFLIGHT='2', NOTSOSAFETY_NVDEC_WORKERS='99',
        ):
            model = scorer.NotSoSafetyScorer(video_decode_mode='cuda')
        model._nvdec_ok = True
        for pool in (model.executor, model.png_executor, model.video_score_executor, model.video_executor):
            self.addCleanup(pool.shutdown)
        self.addCleanup(self.release.set)
        second = threading.Event()

        def decode(buffer, *, progress, **kwargs):
            if buffer == b'first':
                self.started.set()
            else:
                model._video_phase(progress, 'extract')
                second.set()
            self.release.wait(WAIT)
            return {}

        with patch.object(model, '_decode_video_nvdec_sync', decode):
            with patch.object(scorer, 'NVDEC_TIMEOUT_SECONDS', 0.25):
                first = self.callers.submit(model.decode_video, b'first')
                self.assertTrue(self.started.wait(WAIT))
            other = self.callers.submit(model.decode_video, b'other')
            self.assertTrue(second.wait(WAIT))
            info = model.video_decode_info()
            self.assertEqual(info['workers'], 2)
            self.assertEqual(info['active_stages'], {'timeline': 1, 'extract': 1})
            self.assertEqual(info['active_stage'], 'mixed')
            with self.assertRaisesRegex(scorer.UnsupportedVideoDecode, 'nvdec_timeout'):
                first.result(WAIT)
            with self.assertRaisesRegex(scorer.UnsupportedVideoDecode, 'nvdec_busy'):
                model.decode_video(b'third')
            self.assertEqual(model.video_decode_info()['outcomes'], {'timeout_timeline': 1})
            self.release.set()
            self.assertEqual(other.result(WAIT), {})
            model.video_executor.shutdown()
            info = model.video_decode_info()
            self.assertEqual(info['active_stage'], 'idle')
            self.assertEqual(set(info['stage_seconds']), {'timeline', 'extract'})

    def test_cancel_before_decode_reclaims_the_slot_and_skips_the_work(self):
        # Keep the worker occupied without consuming the one admission slot.
        blocker = self.model.video_executor.submit(self.release.wait, WAIT)
        with patch.object(self.model, '_decode_video_nvdec_sync', return_value={}) as decode:
            with patch.object(scorer, 'NVDEC_QUEUE_SECONDS', 0.05):
                with self.assertRaisesRegex(scorer.UnsupportedVideoDecode, 'nvdec_busy'):
                    self.model.decode_video(b'cancel')
            info = self.model.video_decode_info()
            self.assertEqual(info['busy_fallbacks'], 1)
            self.assertEqual(info['outcomes']['queue_full'], 1)
            self.release.set()
            self.assertTrue(blocker.result(WAIT))
            self.assertEqual(self.model.decode_video(b'next'), {})
            decode.assert_called_once()
            self.assertEqual(decode.call_args.args[0], b'next')


if __name__ == '__main__':
    unittest.main()
