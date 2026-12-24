"""Exercise real policy and batch scheduling with synthetic per-tile predictions."""
import sys
import threading
import time
import unittest
import weakref
from concurrent.futures import Future
from unittest.mock import MagicMock, patch

import numpy as np
from notsosafety.gpu import scorer

from notsosafety.gpu.vision_review import VisionFramePolicy as Policy


class EarlyStopTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.labels = list((Policy.VISION_CATEGORIES | Policy.VISION_SCORE_ONLY).values())
        self.raw = np.zeros((26, len(self.labels)), dtype=np.float32)
        self.raw[:, self.labels.index('vision/medium/photo')] = 1

        def forward(batch):
            self.calls.append(len(batch))
            positions = np.rint((batch[:, 0, 0, 0] + 1) * 127.5).astype(int)
            return self.raw[positions]

        loaded = {
            'model_name': 's1-v5.1', 'device': 'cpu', 'image_size': 4, 'labels': self.labels,
            'block_rule': {
                'labels': list(Policy.VISION_CATEGORIES.values()), 'style_label': 'vision/medium/photo',
                'style_cut': 0.5, 'photo': 0.38, 'drawn': 0.95,
            },
            'forward': forward,
        }
        with patch.object(scorer, '_load_network', return_value=loaded):
            self.model = scorer.NotSoSafetyScorer(batch_size=8)
        for pool in (self.model.executor, self.model.video_score_executor, self.model.video_executor, self.model.png_executor):
            self.addCleanup(pool.shutdown)

    def run_scan(self, *, adult=True, early=True, slices=None):
        tiles = [np.full((4, 4, 3), i, np.uint8) for i in range(26)]
        slices = slices or [(i, i, i+1) for i in range(26)]
        return self.model._score_frames(tiles, slices, len(slices), 8, stop_on_flag=early, scan_adult=adult)

    def test_overlap_and_compact_preview_positions_through_decoder(self):
        self.raw[2, self.labels.index('vision/nudity/genitalia_male')] = .99
        expected = self.run_scan()
        self.calls.clear()
        self.model.tile_batches = scorer.TileBatches(len(self.labels), 0)
        self.model._nvdec_ok = True
        started = threading.Event()
        original = self.model._forward

        def forward(batch):
            started.set()
            return original(batch)

        # NVDEC owns one reusable native surface. Keep candidate pixels independently.
        codec, torch = MagicMock(), MagicMock()
        codec.PyNvVCExceptionUnsupported = RuntimeError
        codec.PyNvVCException = type('DecoderError', (Exception,), {})
        torch.OutOfMemoryError = MemoryError
        demux = codec.CreateDemuxer.return_value
        demux.__iter__.return_value = [MagicMock(bsl=100, index=i) for i in range(26)]
        demux.Width.return_value = demux.Height.return_value = 4
        demux.FrameRate.return_value = 1
        surface = np.empty((3, 4, 4), np.uint8)

        def frames(packet):
            surface.fill(packet.index)
            yield surface

        codec.CreateDecoder.return_value.Decode.side_effect = frames
        codec.SimpleDecoder.side_effect = AssertionError('decoder reopened for extraction')

        def fit(frame, edge):
            pixels = frame.transpose(1, 2, 0).copy()
            saved = MagicMock()
            saved.numel.return_value = pixels.size
            saved.shape = pixels.shape
            saved.cpu.return_value.numpy.return_value = pixels
            return saved

        def read(store, index):
            if index == 16:
                self.assertTrue(started.wait(3))
            return original_read(store, index)

        original_read = scorer._CandidateFrames.read
        torch.from_dlpack.side_effect = lambda frame: frame
        torch.stack.return_value.permute.return_value.contiguous.return_value.cpu.return_value.numpy.return_value = (
            np.zeros((26, 96, 160, 3), np.uint8)
        )
        with patch.dict(sys.modules, torch=torch, PyNvVideoCodec=codec), patch.object(
            scorer, '_get_shared_cuda_handles', return_value=(1, 1),
        ), patch.object(scorer, '_gpu_thumb_chw_u8'), patch.object(
            scorer, '_fit_candidate', side_effect=fit,
        ), patch.object(self.model, '_forward', forward), patch.object(scorer._CandidateFrames, 'read', read):
            result = self.model.decode_video(b'clip', score_frames=True, compact=True, stop_on_flag=True)
            self.assertEqual(result['vision_results'], expected)
            self.assertEqual([i for i, png in enumerate(result['frames_b64']) if png], [0, 2])
            self.assertEqual(self.calls, [8])
            self.assertEqual(self.model.video_decode_info()['scan_counts']['skipped_tiles'], 36)
            codec.SimpleDecoder.assert_not_called()
            self.assertEqual(codec.CreateDecoder.call_count, 1)
            self.assertEqual(result['timestamps_s'], list(range(26)))
            # A second full scan with only two frames in VRAM exercises host overflow.
            with patch.object(scorer._CandidateFrames, 'DEVICE_LIMIT', 96):
                full = self.model.decode_video(b'clip', score_frames=True)
                self.assertEqual(full['vision_results'], self.run_scan(early=False))
                self.assertEqual(len(full['frames_b64']), 26)
                self.assertTrue(all(full['frames_b64']))
                with (
                    patch.object(scorer._CandidateFrames, 'HOST_LIMIT', 96),
                    self.assertRaisesRegex(scorer.UnsupportedVideoDecode, 'candidate_storage_limit'),
                ):
                    self.model.decode_video(b'big', score_frames=True)
                # Some containers have more decoded frames than compressed packets.
                # Missing evidence must force a fallback before scoring.
                with (
                    patch.object(scorer, '_forecast_baseline', return_value=({0, 1}, 1)),
                    self.assertRaisesRegex(scorer.UnsupportedVideoDecode, 'incomplete_candidate_frames'),
                ):
                    self.model.decode_video(b'short-index', score_frames=True)
            # A short read must wake the waiting consumer and free its slot.
            with (
                patch.object(scorer._CandidateFrames, 'read', side_effect=scorer.UnsupportedVideoDecode('short_candidate_read')),
                self.assertRaisesRegex(scorer.UnsupportedVideoDecode, 'short_candidate_read'),
            ):
                self.model.decode_video(b'bad', score_frames=True)
            self.assertEqual(self.model.video_decode_info()['active_stage'], 'idle')
            for exc in (
                codec.PyNvVCException('m_api.cuvidCreateDecoder(...) returned error 2\nat decoder'),
                codec.PyNvVCException('CUDA driver API error CUDA_ERROR_OUT_OF_MEMORY'),
                MemoryError(),
            ):
                with patch.object(codec.CreateDecoder.return_value, 'Decode', side_effect=exc):
                    with self.assertRaisesRegex(scorer.UnsupportedVideoDecode, 'nvdec_memory'):
                        self.model.decode_video(b'no-memory')
            self.assertEqual(self.model.video_decode_info()['outcomes']['memory'], 3)
            invalid = codec.PyNvVCException('cuvidCreateDecoder(...) returned error 201')
            with patch.object(codec.CreateDecoder.return_value, 'Decode', side_effect=invalid):
                with self.assertRaises(codec.PyNvVCException):
                    self.model.decode_video(b'other-error')

            # Recreate from packet zero even if the first packets had no output.
            # The complete result (including PNG bytes) and batch boundaries must match.
            self.model.memory_guard = guard = MagicMock()
            for lazy in (False, True):
                self.calls.clear()
                started.clear()
                guard.reset_mock()
                codec.reset_mock()
                failures = []

                class FailedDecoder:
                    def Decode(self, packet):
                        if packet.index == 0:
                            return []
                        raise codec.PyNvVCException('m_api.cuvidCreateDecoder(...) returned error 2')

                def create(**kwargs):
                    if codec.CreateDecoder.call_count == 1:
                        if not lazy:
                            raise codec.PyNvVCException('CUDA_ERROR_OUT_OF_MEMORY')
                        decoder = FailedDecoder()
                        failures.append(weakref.ref(decoder))
                        return decoder
                    return codec.CreateDecoder.return_value

                def recover(deadline):
                    self.assertLess(time.monotonic(), deadline)
                    self.assertTrue(all(ref() is None for ref in failures))
                    return True

                codec.CreateDecoder.side_effect = create
                guard.recover_decoder.side_effect = recover
                actual = self.model.decode_video(b'clip', score_frames=True, compact=True, stop_on_flag=True)
                self.assertEqual(actual, result)
                self.assertEqual(self.calls, [8])
                self.assertEqual(codec.CreateDecoder.call_count, 2)
                self.assertEqual(codec.CreateDemuxer.call_count, 2)
                self.assertEqual(*codec.CreateDecoder.call_args_list)
                guard.recover_decoder.assert_called_once()
                guard.decoder_result.assert_called_once_with(True)

            # Once a frame was delivered, even surface reallocation cannot replay it.
            codec.CreateDecoder.side_effect = None
            guard.reset_mock()
            for exc, emitted in (
                (codec.PyNvVCException('CUDA_ERROR_OUT_OF_MEMORY'), False),
                (codec.PyNvVCException('cuvidCreateDecoder(...) returned error 2'), True),
                (MemoryError(), False),
            ):
                output = [[surface], exc] if emitted else [exc]
                with patch.object(codec.CreateDecoder.return_value, 'Decode', side_effect=output):
                    with self.assertRaisesRegex(scorer.UnsupportedVideoDecode, 'nvdec_memory'):
                        self.model.decode_video(b'no-memory')
            guard.recover_decoder.assert_not_called()
            guard.decoder_result.assert_not_called()

    def test_decoder_recovery_is_bounded_by_count_and_original_deadline(self):
        def fail():
            raise scorer._DecoderAllocation('nvdec_memory')
            yield

        for allow, expires in ((True, False), (False, False), (True, True)):
            guard, release, open_frames = MagicMock(), MagicMock(), MagicMock(side_effect=fail)
            guard.recover_decoder.return_value = allow
            with patch.object(scorer.time, 'monotonic', side_effect=[1, 3 if expires else 1]):
                reason = 'nvdec_timeout' if expires else 'nvdec_memory'
                with self.assertRaisesRegex(scorer.UnsupportedVideoDecode, reason):
                    list(scorer._start_decoder(open_frames, release, guard, 2))
            self.assertEqual(open_frames.call_count, 2 if allow and not expires else 1)
            release.assert_called_once()
            guard.recover_decoder.assert_called_once_with(2)
            if allow:
                guard.decoder_result.assert_called_once_with(False)
            else:
                guard.decoder_result.assert_not_called()

    def prefix_setup(self):
        progress = scorer._VideoProgress('timeline')
        prefix = scorer._PrefixScoring(self.model, progress, True, True, None)
        self.addCleanup(prefix.close)
        candidates = scorer._CandidateFrames()
        candidates.frames = {i: np.full((4, 4, 3), i, np.uint8) for i in range(26)}
        return prefix, candidates

    def test_overlapped_block_never_submits_the_next_batch(self):
        self.raw[2, self.labels.index('vision/nudity/genitalia_male')] = .99
        prefix, candidates = self.prefix_setup()
        picks = list(range(26))
        prefix.offer(candidates, set(picks), 8)
        prefix.pending.result(timeout=3)
        prefix.offer(candidates, set(picks), 16)
        scores, blocked = prefix.finish(picks)
        self.assertTrue(blocked)
        self.assertEqual(len(scores), 8)
        self.assertEqual(scores[3:], [None] * 5)
        self.assertEqual(self.calls, [8])
        # A prediction can only be reused at the exact original row.
        self.assertEqual(prefix.finish([0, 1, *picks[3:]]), ([], False))

    def test_unresolved_spike_prefetches_without_changing_batch_order(self):
        prefix, candidates = self.prefix_setup()
        baseline = set(range(26)) - {3}
        self.raw[10, self.labels.index('vision/violence/gore')] = .99
        prefix.offer(candidates, baseline, 16)
        self.assertEqual(prefix.finish(list(range(26))), ([], False))
        self.assertEqual(self.calls, [])
        self.assertEqual(set(prefix.prepared), set(range(16)) - {3})
        frames = []
        for pos, pixels in candidates.frames.items():
            f = Future()
            f.set_result(pixels)
            frames.append(f)
        prefix.progress.prepared = prefix.prepared
        actual = self.model._score_selected_frames(frames, prefix.progress, True, True, None)
        self.assertEqual(self.calls, [8, 8])
        self.assertEqual(actual, self.run_scan())

    def test_strips_never_start_speculative_single_tile_batches(self):
        prefix, candidates = self.prefix_setup()
        candidates.frames[0] = np.zeros((4, 11, 3), np.uint8)
        prefix.offer(candidates, set(range(26)), 26)
        self.assertIsNone(prefix.pending)
        self.assertFalse(prefix.prepared)

    def test_sparse_storage_tracks_actual_scene_clock(self):
        # 30 fps cannot hit every 1/24 s target. The next target advances
        # from the last sampled time, so we retain even-indexed frames.
        packet = MagicMock(bsl=512)
        base, gap = scorer._forecast_baseline([packet] * 600 + [MagicMock(bsl=0)], 30, 1/24, 32, None)
        times = [i / 30 for i in range(0, 600, 2)]
        self.assertEqual(base, set(scorer._select_timeline_indices(times, (), max_frames=32)))
        self.assertEqual(gap, 2)
        self.assertIn(299, base)
        scores = np.zeros(len(times))
        scores[4::5] = 0.5
        chosen = scorer._select_timeline_indices(times, scores, max_frames=32)
        self.assertEqual(len(chosen), 32)
        self.assertTrue(base.issubset(chosen))

    @unittest.skipIf(scorer._native is None, 'requires the Rust extension')
    def test_rust_matches_numpy_with_independent_flash_and_scene_clocks(self):
        native = scorer._ThumbnailAnalysis()
        with patch.object(scorer, '_native', None):
            reference = scorer._ThumbnailAnalysis()
        scores = []
        times = []
        rng = np.random.default_rng(5090)
        for i in range(280):
            arr = rng.integers(256, size=(96, 160, 3), dtype=np.uint8)
            if i % 4 < 2:
                arr[:] = (255, 0, 0) if i % 4 else (0, 0, 0)
            ts = i / 24
            flash, scene = i < 132 and i % 7 != 0, i % 3 == 0
            diff = native.push(arr, ts, flash, scene)
            self.assertEqual(diff, reference.push(arr, ts, flash, scene))
            if scene:
                times.append(ts)
                scores.append(diff)
        self.assertEqual(native.summarize(), reference.summarize())
        self.assertTrue(native.summarize()['triggered'])
        actual = scorer._select_timeline_indices(times, scores, max_frames=23)
        with patch.object(scorer, '_native', None):
            self.assertEqual(actual, scorer._select_timeline_indices(times, scores, max_frames=23))

    def test_stream_matches_original_strip_pooling_and_short_tail(self):
        self.raw[0, self.labels.index('vision/violence/gore')] = .96
        self.raw[10, self.labels.index('vision/violence/gore')] = .99
        # 4px squares, stride 3: 11 and 15 tiles respectively.
        frames = [Future(), Future()]
        for frame, start, width in zip(frames, (0, 11), (34, 46)):
            arr = np.zeros((4, width, 3), np.uint8)
            arr[:, ::3] = (np.arange(arr[:, ::3].shape[1]) + start)[:, None]
            frame.set_result(arr)
        for early in (True, False):
            self.model.tile_batches = scorer.TileBatches(len(self.labels), 0)
            expected = self.run_scan(early=early, slices=[(0, 0, 11), (1, 11, 26)])
            self.calls.clear()
            progress = scorer._VideoProgress(stage='extract')
            actual = self.model._score_selected_frames(frames, progress, early, True, None)
            self.assertEqual(actual, expected)
            self.assertEqual(self.calls, [8, 8] if early else [8, 8, 8, 2])

    def test_first_hit_keeps_batch_shape_and_skips_later_gpu_calls(self):
        self.raw[2, self.labels.index('vision/nudity/genitalia_male')] = .99
        self.raw[24, self.labels.index('vision/violence/gore')] = .99
        prefix = self.run_scan()
        self.assertEqual(self.calls, [8])
        self.assertEqual(prefix[3:], [None] * 23)
        self.assertEqual(self.model._preview_indices(prefix, True), [0, 2])
        self.assertEqual(self.model.video_decode_info()['scan_counts']['skipped_tiles'], 18)
        full = self.run_scan(early=False)
        self.assertEqual(self.calls, [8, 8, 8, 2])
        self.assertEqual(prefix[:3], full[:3])
        self.assertEqual(self.model._preview_indices(full, True), [2, 24])
        self.assertIsNotNone(full[-1])

    def test_raw_explicit_bit_with_suppressed_label_does_not_stop(self):
        self.raw[0, self.labels.index('vision/sexual/act')] = .8
        outputs = self.run_scan()
        self.assertTrue(outputs[0]['explicit'])
        self.assertIsNotNone(outputs[-1])
        self.assertEqual(self.calls, [8, 8, 8, 2])
        self.assertEqual(self.model._preview_indices(outputs, True), [0, 25])

    def test_held_frame_is_a_block_even_with_adult_filter_off(self):
        self.raw[0, self.labels.index('vision/nudity/genitalia_male')] = .99
        self.raw[11, self.labels.index('vision/subject/minor')] = .95
        self.raw[11, self.labels.index('vision/sexual/suggestive')] = .6
        outputs = self.run_scan(adult=False)
        self.assertEqual(self.calls, [8, 8])
        self.assertEqual(self.model._preview_indices(outputs, False), [0, 11])
        self.assertEqual(outputs[12:], [None] * 14)

    def test_strip_takes_all_its_tiles_before_stopping(self):
        self.raw[0, self.labels.index('vision/violence/gore')] = .96
        self.raw[10, self.labels.index('vision/violence/gore')] = .99
        outputs = self.run_scan(slices=[(0, 0, 11), (1, 11, 26)])
        self.assertEqual(self.calls, [8, 8])
        self.assertEqual(outputs[0]['scores']['vision/violence/gore'], float(np.float32(.99)))
        self.assertIsNone(outputs[1])


if __name__ == '__main__':
    unittest.main()
