"""Exercise a single allocation failure using a short synthetic video on CUDA."""
import io
import unittest
from unittest.mock import patch

import numpy as np
from notsosafety.gpu import scorer

from notsosafety.gpu.gpu_memory import GpuMemoryGuard, MIB


class DecoderRecoveryTest(unittest.TestCase):
    @unittest.skipUnless(scorer._detect_nvdec_available(), 'requires NVDEC and CUDA')
    def test_first_allocation_retry_matches_video(self):
        import av
        import PyNvVideoCodec as nv
        import torch

        output = io.BytesIO()
        with av.open(output, 'w', format='mp4') as container:
            enc = container.add_stream('libx264', rate=12)
            enc.width, enc.height, enc.pix_fmt = 320, 192, 'yuv420p'
            for i in range(24):
                frame = np.full((192, 320, 3), (i * 10, 48, 126), dtype=np.uint8)
                frame[:, i * 8:i * 8 + 64] = 255
                container.mux(enc.encode(av.VideoFrame.from_ndarray(frame, format='rgb24')))
            container.mux(enc.encode())
        clip = output.getvalue()
        info = dict(model_name='fixture', device='cuda:bfloat16', image_size=32, labels=['style'], forward=None,
                    block_rule=dict(labels=[], style_label='style', style_cut=.5, photo=.5, drawn=.5))
        with patch.object(scorer, '_load_network', return_value=info):
            model = scorer.NotSoSafetyScorer()
        for pool in (model.executor, model.video_executor, model.video_score_executor, model.png_executor):
            self.addCleanup(pool.shutdown)
        original = model.decode_video(clip)
        self.assertTrue(original['frames_b64'])
        guard = GpuMemoryGuard(torch.cuda, torch.device('cuda'), 1792 * MIB)
        model.memory_guard = guard
        guard.start()
        self.addCleanup(guard.stop)
        create = nv.CreateDecoder

        def retry_once(**kwargs):
            if attempts.call_count == 1:
                raise RuntimeError('CUDA_ERROR_OUT_OF_MEMORY')
            return create(**kwargs)

        with patch.object(nv, 'CreateDecoder', side_effect=retry_once) as attempts:
            repeated = model.decode_video(clip)
        self.assertEqual(attempts.call_count, 2)
        self.assertTrue(repeated == original, 'Decoded video changed on retry')
        self.assertEqual(guard.stats()['gpu_decoder_recovered_total'], 1)
        self.assertEqual(guard.stats()['gpu_error_total'], 0)
