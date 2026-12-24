"""Bounded, per-request GPU video analysis on the decoder's PyTorch stream."""

from __future__ import annotations

import ctypes
import threading
from pathlib import Path

import numpy as np

_lock = threading.Lock()
_module = None


def _ok(result):
    if int(result[0]) != 0:
        raise RuntimeError(f'Video CUDA call failed: {result[0]}')
    return result[1] if len(result) == 2 else None


class Kernels:
    def __init__(self):
        from cuda.bindings import driver, nvrtc
        import torch

        # Loading a driver module requires a current context even in a fresh process.
        torch.empty(0, device='cuda')
        major, minor = torch.cuda.get_device_capability()
        arch = f'--gpu-architecture=sm_{major}{minor}'.encode()
        source = Path(__file__).with_name('video_kernels.cu').read_bytes()
        prog = _ok(nvrtc.nvrtcCreateProgram(source, b'video_kernels.cu', 0, [], []))
        try:
            (status,) = nvrtc.nvrtcCompileProgram(prog, 2, [arch, b'--fmad=false'])
            if int(status):
                log = bytearray(_ok(nvrtc.nvrtcGetProgramLogSize(prog)))
                _ok(nvrtc.nvrtcGetProgramLog(prog, log))
                raise RuntimeError(log.decode())
            cubin = bytearray(_ok(nvrtc.nvrtcGetCUBINSize(prog)))
            _ok(nvrtc.nvrtcGetCUBIN(prog, cubin))
        finally:
            nvrtc.nvrtcDestroyProgram(prog)
        self.driver = driver
        self.module = _ok(driver.cuModuleLoadData(np.frombuffer(cubin, np.uint8)))
        self.functions = {
            name: _ok(driver.cuModuleGetFunction(self.module, name.encode()))
            for name in ('analyze', 'transitions', 'unpack')
        }

    def launch(self, name, stream, blocks, threads, *args):
        # CUDA copies arguments at launch. Tensors live on the caller's stream.
        params = [
            v if isinstance(v, (ctypes.c_ulonglong, ctypes.c_int)) else ctypes.c_void_p(v.data_ptr())
            for v in args
        ]
        ptrs = (ctypes.c_void_p * len(params))(*(ctypes.addressof(p) for p in params))
        _ok(
            self.driver.cuLaunchKernel(
                self.functions[name],
                blocks,
                1,
                1,
                threads,
                1,
                1,
                0,
                stream,
                ctypes.addressof(ptrs),
                0,
            )
        )


def kernels():
    global _module
    with _lock:
        if _module is None:
            _module = Kernels()
        return _module


class Analyzer:
    def __init__(self, lut, timer=None):
        import torch

        self.timer = timer
        self.kernels = kernels()
        self.stream = torch.cuda.current_stream().cuda_stream
        self.lut = torch.as_tensor(lut, device='cuda')
        self.extrema = torch.zeros(96, dtype=torch.float32, device='cuda')
        self.dirs = torch.zeros(96, dtype=torch.int32, device='cuda')
        self.previous = None
        self.initialized = False

    def batch(self, thumbs, flashes, scenes):
        import torch

        n = len(thumbs)
        assert 1 <= n <= 64
        flash = sum(int(flag) << i for i, flag in enumerate(flashes))
        scene = sum(int(flag) << i for i, flag in enumerate(scenes))
        prev = self.previous
        if prev is None:
            prev = thumbs[(scene & -scene).bit_length() - 1] if scene else thumbs[0]
        if self.timer:
            start = self.timer.start('hazard')
        rgb = torch.stack([prev, *thumbs])
        stats = torch.zeros((n, 5), dtype=torch.int32, device='cuda')
        values = torch.empty((n, 96), dtype=torch.float32, device='cuda')
        mask = ctypes.c_ulonglong(flash)
        self.kernels.launch(
            'analyze', self.stream, n, 64, rgb, self.lut, mask, ctypes.c_ulonglong(scene), values, stats
        )
        if flash:
            self.kernels.launch(
                'transitions',
                self.stream,
                1,
                96,
                values,
                mask,
                ctypes.c_int(n),
                ctypes.c_int(self.initialized),
                self.extrema,
                self.dirs,
                stats,
            )
            self.initialized = True
        if scene:
            self.previous = thumbs[scene.bit_length() - 1]
        if self.timer:
            self.timer.stop('hazard', start)
        return stats.cpu().tolist()

    def rgb(self, src, height, width, sy=1, sx=1):
        import torch

        h, w = (height + sy - 1) // sy, (width + sx - 1) // sx
        dst = torch.empty((3, h, w), dtype=torch.uint8, device='cuda')
        self.kernels.launch(
            'unpack',
            self.stream,
            (w * h + 255) // 256,
            256,
            src,
            dst,
            *(ctypes.c_int(x) for x in (height, src.stride(0), w, h, sy, sx)),
        )
        return dst


def native_index(path, demux, version, check, frame_limit):
    """Only opt into NV12 for fixed-format 8-bit HD AVC with a known matrix.

    The decoder can report UNSPEC even with an explicit SD matrix. Inspect
    AVC headers independently, reject interleaved sequence changes, and count
    compressed packets in this same pass. No codec is opened for frame decode.
    """
    if (
        version != '3.0.0'
        or demux.GetContainerName() != 'mp4'
        or demux.Width() < 1280
        or demux.Height() < 720
        or demux.BitDepth() != 8
    ):
        return None
    try:
        import av
    except ModuleNotFoundError:
        return None

    try:
        with av.open(path, format='mov', options={'protocol_whitelist': 'file'}) as container:
            if len(container.streams.video) != 1:
                return None
            stream = container.streams.video[0]
            codec = stream.codec_context
            extra = codec.extradata or b''
            if (
                codec.name != 'h264'
                or codec.codec_tag != 'avc1'
                or codec.pix_fmt != 'yuv420p'
                or codec.colorspace not in (1, 2)
                or codec.color_range not in (0, 1)
                or codec.width != demux.Width()
                or codec.height != demux.Height()
                or codec.width % 2
                or codec.height % 2
                or len(extra) < 8
                or extra[0] != 1
                or extra[5] & 31 != 1
            ):
                return None
            # An SPS in the packets could change range, subsampling or matrix.
            headers = av.bitstream.BitStreamFilterContext('filter_units=pass_types=7|15', stream)
            count = 0
            for packet in container.demux(stream):
                check()
                if packet.size:
                    count += 1
                    if count > frame_limit or headers.filter(packet):
                        return None
            return count or None
    except (av.FFmpegError, ValueError, OSError):
        return None
