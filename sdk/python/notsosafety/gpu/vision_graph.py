"""Replay one fixed Large batch on the scorer's serialized CUDA owner."""

import logging


class VisionGraph:
    def __init__(self, predict):
        self.predict = predict
        self.graph = None
        self.state = 'disabled'
        self.replays = 0

    def capture(self, device, dtype, size):
        import torch

        if device.type != 'cuda' or dtype != torch.bfloat16:
            self.state = 'unsupported'
            return
        try:
            with torch.inference_mode(), torch.cuda.device(device):
                self._capture(torch, device, dtype, size)
        except (RuntimeError, ValueError) as exc:
            self.state = 'fallback'
            logging.warning('Vision graph disabled, using eager forwards (%s)', exc)
        finally:
            # Release ordinary warmup workspaces on this shared GPU.
            torch.cuda.empty_cache()

    def _capture(self, torch, device, dtype, size):
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        batch = torch.empty((8, 3, size, size), device=device, dtype=dtype, memory_format=torch.channels_last)
        with torch.cuda.stream(stream):
            batch.zero_()
            for _ in range(3):
                self.predict(batch)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream, capture_error_mode='thread_local'):
            output = self.predict(batch)
        # Check distinct inputs against the regular stream before publishing.
        generator = torch.Generator(device=device).manual_seed(379)
        for _ in range(2):
            batch.uniform_(-1, 1, generator=generator)
            eager = self.predict(batch)
            graph.replay()
            if not torch.equal(output, eager) or not torch.isfinite(output).all().item():
                raise ValueError('graph score mismatch')
        self.input, self.output = batch, output
        self.graph = graph
        self.state = 'ready'

    def __call__(self, pixels):
        # The caller copies the result to CPU before the next call. Short
        # batches and different memory layouts must use their original kernels.
        if self.graph is not None and (
            pixels.shape == self.input.shape and pixels.stride() == self.input.stride()
            and pixels.dtype == self.input.dtype and pixels.device == self.input.device
        ):
            self.input.copy_(pixels)
            self.graph.replay()
            self.replays += 1
            return self.output
        return self.predict(pixels)

    def stats(self):
        return {'state': self.state, 'replays': self.replays}
