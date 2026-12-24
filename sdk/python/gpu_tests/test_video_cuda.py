"""Compare batched CUDA analysis with the Rust reference at every batch boundary."""

import unittest

import numpy as np
from notsosafety.gpu import scorer
from notsosafety.gpu.video_cuda import Analyzer


class VideoCudaTest(unittest.TestCase):
    @unittest.skipIf(scorer._native is None, 'requires the Rust tracker')
    def test_independent_clocks_and_previous_scene(self):
        try:
            import torch
        except ImportError:
            self.skipTest('requires PyTorch')
        if not torch.cuda.is_available():
            self.skipTest('requires CUDA')
        reference = scorer._ThumbnailAnalysis()
        actual = scorer._ThumbnailAnalysis(gpu=True)
        gpu = Analyzer(scorer._get_srgb_lut())
        rng = np.random.default_rng(555)
        start = 0
        for n in [64, 1, 32, 43, 64, 19, 5, 2, 60] * 4:
            pixels = rng.integers(0, 256, (n, 96, 160, 3), np.uint8)
            pixels[::4] = 255
            pixels[1::4] = 0
            pixels[2::4] = [255, 0, 0]
            pixels[3::8] = [80, 0, 0]
            flashes, scenes = rng.integers(0, 2, (2, n)).astype(bool).tolist()
            if n == 64:
                flashes[-1] = scenes[-1] = True
            if n == 32:
                flashes[:] = [False] * n
            if n == 19:
                scenes[:] = [False] * n
            thumbs = torch.from_numpy(pixels).permute(0, 3, 1, 2).cuda()
            batch = []
            expected = []
            for i, thumb in enumerate(thumbs):
                ts = (start + i) / 24
                batch.append((ts, flashes[i], thumb, thumb if scenes[i] else None))
                expected.append(reference.push(pixels[i], ts, flashes[i], scenes[i]))
            self.assertEqual(list(actual.gpu_batch(gpu, batch)), expected)
            self.assertEqual(actual.summarize(), reference.summarize())
            self.assertEqual(actual.lum.event_times, reference.lum.event_times)
            self.assertEqual(actual.red.event_times, reference.red.event_times)
            start += n


if __name__ == '__main__':
    unittest.main()
