"""Cooperate on one card without moving tensors or changing model inputs.

A process can only release its
own allocator cache. An empty file on a private shared volume signals a peer
to check its cache even if that peer is currently idle.
"""
from __future__ import annotations

import os
import threading
import time
from collections import Counter
from pathlib import Path


MIB = 1024 ** 2
MEMORY_KINDS = ('allocated', 'reserved', 'unused', 'target_free')
MEMORY_EVENTS = (
    'trim', 'released', 'pressure', 'error', 'batch_wait', 'batch_shortfall',
    'decoder_retry', 'decoder_recovered', 'decoder_failed',
)


class GpuMemoryGuard:
    @classmethod
    def from_env(cls, device):
        import torch

        device = torch.device(device)
        if device.type != 'cuda':
            return None
        target = int(os.getenv('NOTSOSAFETY_GPU_FREE_MIB', '0'))
        directory = os.getenv('NOTSOSAFETY_GPU_PRESSURE_DIR')
        return cls(torch.cuda, device, max(0, target) * MIB, Path(directory) if directory else None)

    def __init__(self, cuda, device, target, directory=None):
        self.cuda = cuda
        self.device = device
        self.device_name = 'cuda:0' if str(device) == 'cuda' else str(device)
        self.target = target
        self._directory = directory if directory and target else None
        self._seen = {}
        self._lock = threading.Condition()
        self._wake = threading.Event()
        self._stopping = False
        self._urgent = False
        self._low = False
        self._last_wait = self._last_trim = self._last_request = -float('inf')
        self._free = None
        self._allocated = self._reserved = self._reclaimed = 0
        self._events = Counter()
        self._thread = threading.Thread(target=self._monitor, name='gpu-memory', daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        with self._lock:
            self._stopping = True
            self._lock.notify_all()
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1)

    def stats(self):
        # Never acquire a CUDA lock on the health or metrics request path.
        with self._lock:
            return {
                'gpu_allocated_bytes': self._allocated,
                'gpu_reserved_bytes': self._reserved,
                'gpu_unused_bytes': max(0, self._reserved - self._allocated),
                'gpu_target_free_bytes': self.target,
                'gpu_reclaimed_bytes_total': self._reclaimed,
                **{'gpu_' + event + '_total': self._events[event] for event in MEMORY_EVENTS},
            }

    def _notify(self, kind):
        if not self._directory:
            return
        try:
            signal = self._directory / kind
            signal.touch(mode=0o600)
            self._seen[kind] = signal.stat().st_mtime_ns
        except OSError:
            with self._lock:
                self._events['error'] += 1

    def _peer_request(self, kind):
        if not self._directory:
            return False
        try:
            stamp = (self._directory / kind).stat().st_mtime_ns
        except FileNotFoundError:
            return False
        except OSError:
            with self._lock:
                self._events['error'] += 1
            return False
        if stamp == self._seen.get(kind):
            return False
        self._seen[kind] = stamp
        return 0 <= time.time_ns() - stamp < 500_000_000

    def _sample(self, urgent=False, forecast=False):
        # A single observer serializes all trim attempts, including under
        # concurrent NVDEC retries. Don't hold the request lock across CUDA.
        free, _ = self.cuda.mem_get_info(self.device)
        allocated = self.cuda.memory_allocated(self.device)
        reserved = self.cuda.memory_reserved(self.device)
        low = free < self.target
        critical = urgent or free < min(self.target, 256 * MIB)
        now = time.monotonic()
        with self._lock:
            if low and not self._low:
                self._events['pressure'] += 1
            self._low = low
        # Unused bytes can include non-releasable blocks and graph pools.
        # Rate limit even unsuccessful attempts to avoid allocator thrashing.
        if (self.target and (low or urgent or forecast)
                and reserved - allocated >= (32 if critical else 256) * MIB
                and now - self._last_trim >= (0.5 if critical else 5.0)):
            self._last_trim = now
            with self._lock:
                self._events['trim'] += 1
            self.cuda.empty_cache()
            after = self.cuda.memory_reserved(self.device)
            if after < reserved:
                with self._lock:
                    self._events['released'] += 1
                    self._reclaimed += reserved - after
            reserved = after
            allocated = self.cuda.memory_allocated(self.device)
            free, _ = self.cuda.mem_get_info(self.device)
        with self._lock:
            self._allocated, self._reserved, self._free = allocated, reserved, free
            self._lock.notify_all()

    def _monitor(self):
        while True:
            self._wake.clear()
            with self._lock:
                if self._stopping:
                    return
                urgent, self._urgent = self._urgent, False
            try:
                with self.cuda.device(self.device):
                    self._sample(self._peer_request('decoder') or urgent, self._peer_request('batch'))
                delay = 0.060 if self.target else 2.0
            except Exception:
                # Keep serving on devices where the allocator probe failed.
                with self._lock:
                    self._events['error'] += 1
                    self._free = None
                    self._lock.notify_all()
                delay = 2.0
            self._wake.wait(delay)

    def before_batch(self, estimated_bytes):
        """Wait at most 80 ms per second for space, never alter the batch."""
        if not self.target:
            return True

        def fits():
            if self._free is None or self._stopping:
                return True
            reusable = max(0, self._reserved - self._allocated)
            return self._free >= self.target + max(0, estimated_bytes - reusable)

        with self._lock:
            if fits():
                return True
            now = time.monotonic()
            if now - self._last_wait < 1:
                return False
            self._last_wait = now
            self._events['batch_wait'] += 1
        # Only the other process can raise our available capacity by
        # trimming. Its monitor checks this hint even between requests.
        self._notify('batch')
        with self._lock:
            self._wake.set()
            if self._lock.wait_for(fits, timeout=max(0, now + 0.080 - time.monotonic())):
                return True
            self._events['batch_shortfall'] += 1
            return False

    def recover_decoder(self, deadline):
        """Request release once, preserving the caller's original deadline."""
        if not self.target:
            return False
        now = time.monotonic()
        remaining = deadline - now - 0.1
        if remaining <= 0:
            return False
        with self._lock:
            if self._stopping:
                return False
            send = now - self._last_request >= 0.25
            if send:
                self._last_request = now
                self._urgent = True
                self._wake.set()
        if send:
            self._notify('decoder')
        # Allow both allocators time to react. A stale free-byte snapshot
        # from before the failed allocation cannot prove there is room now.
        until = now + min(remaining, 0.180)
        with self._lock:
            self._lock.wait_for(lambda: self._stopping, timeout=max(0, until - time.monotonic()))
            if self._stopping or time.monotonic() >= deadline:
                return False
            self._events['decoder_retry'] += 1
            return True

    def decoder_result(self, success):
        with self._lock:
            self._events['decoder_recovered' if success else 'decoder_failed'] += 1
