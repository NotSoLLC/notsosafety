"""Bounded collection of compatible scans, with no standing worker thread."""

from __future__ import annotations

import math
from collections import deque
from concurrent.futures import CancelledError, Future
from dataclasses import dataclass
from threading import Condition, get_ident
from time import monotonic


class BatchFull(RuntimeError):
    """A pending request would exceed the configured admission budget."""


@dataclass(frozen=True)
class Batching:
    max_wait_ms: float = 2
    max_items: int = 8
    vision_tiles: int = 8
    max_pending_bytes: int = 128 * 1024 * 1024
    max_pending_items: int = 128

    def __post_init__(self):
        if (
            type(self.max_wait_ms) not in (int, float)
            or not math.isfinite(self.max_wait_ms)
            or not 0 <= self.max_wait_ms <= 1000
        ):
            raise ValueError("max_wait_ms must be between 0 and 1000")
        for key, limit in (
            ("max_items", 32),
            ("max_pending_items", 4096),
            ("vision_tiles", 8),
            ("max_pending_bytes", 1024**3),
        ):
            value = getattr(self, key)
            if type(value) is not int or not 1 <= value <= limit:
                raise ValueError(f"{key} must be an integer between 1 and {limit}")


class Admission:
    """Charge work before copying inputs, including tasks queued in an executor."""

    def __init__(self, owner, count, size):
        self.owner = owner
        self.count = count
        self.size = size
        self.consumed = 0
        self.started = monotonic()
        self.dispatch_wait = 0.0

    def consume(self, size):
        # An async caller can reserve known buffer bytes before its first await.
        self.consumed += size
        with self.owner.condition:
            extra = max(0, self.consumed - self.size)
            self.owner.check(0, extra)
            self.owner.pending_bytes += extra
            self.size += extra

    def close(self):
        with self.owner.condition:
            self.owner.pending_items -= self.count
            self.owner.pending_bytes -= self.size
            self.count = self.size = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class ScanLane:
    """Serialize ready groups in arrival order, including across cancellation polls."""

    def __init__(self):
        self.condition = Condition()
        self.waiting = deque()
        self._owner = None
        self._depth = 0

    def acquire(self, jobs=()):
        owner = get_ident()
        with self.condition:
            # Warmup calls prefetch under the same lock. Adapters can also
            # re-enter the scanner from the thread already doing the work.
            if self._owner != owner:
                self.waiting.append(owner)
                try:
                    while self._owner is not None or self.waiting[0] != owner:
                        if jobs and all(j.cancelled is not None and j.cancelled.is_set() for j in jobs):
                            return False
                        # Retain our place across polls. Repeated timed RLock
                        # acquisitions let newer scans overtake long waiters.
                        self.condition.wait(0.02 if jobs else None)
                    self._owner = owner
                finally:
                    self.waiting.remove(owner)
                    if self._owner is None:
                        self.condition.notify_all()
            self._depth += 1
            return True

    def release(self):
        with self.condition:
            if self._owner != get_ident():
                raise RuntimeError("Cannot release an unowned scan lane")
            self._depth -= 1
            if self._depth == 0:
                self._owner = None
                self.condition.notify_all()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args):
        self.release()


class Collector:
    def __init__(self, config):
        self.config = config
        self.pending = {}
        self.pending_bytes = 0
        self.pending_items = 0
        self.condition = Condition()
        self.closed = False

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()

    def check(self, count, size):
        if self.closed:
            raise RuntimeError("Scanner is closed")
        if (
            size + self.pending_bytes > self.config.max_pending_bytes
            or count + self.pending_items > self.config.max_pending_items
        ):
            raise BatchFull("Pending scan capacity exceeded")

    def reserve(self, count, size=0):
        with self.condition:
            self.check(count, size)
            self.pending_bytes += size
            self.pending_items += count
            return Admission(self, count, size)

    def submit(self, request, execute, cancelled=None):
        future = Future()
        deadline = monotonic() + self.config.max_wait_ms / 1000
        # Do not hold a prompt behind image decoding, OCR or an entire video.
        lane = request.data is None
        with self.condition:
            self.check(0, 0)
            if cancelled is not None and cancelled.is_set():
                raise CancelledError
            group = self.pending.setdefault(lane, [])
            group.append((request, future, cancelled))
            if len(group) >= self.config.max_items:
                self.condition.notify_all()
            if len(group) == 1:
                while not self.closed and self.pending.get(lane) is group:
                    remaining = deadline - monotonic()
                    if (
                        remaining <= 0
                        or len(group) >= self.config.max_items
                        or any(e is not None and e.is_set() for _, _, e in group)
                    ):
                        break
                    self.condition.wait(min(remaining, 0.02))
            elif len(group) < self.config.max_items:
                group = None
            if group and self.pending.get(lane) is group:
                del self.pending[lane]
            else:
                group = None
        if group:
            ready = []
            for entry, target, event in group:
                if event is not None and event.is_set():
                    target.cancel()
                else:
                    ready.append((entry, target))
            if ready:
                try:
                    results = execute([item for item, _ in ready])
                    for (_, target), result in zip(ready, results, strict=True):
                        if result is None:
                            target.cancel()
                        else:
                            target.set_result(result)
                except BaseException as exc:
                    # Even an interrupted leader (e.g. asyncio.CancelledError
                    # from a provider) must wake every sibling in this group.
                    for _, target in ready:
                        if not target.done():
                            target.set_exception(exc)
                    if not isinstance(exc, Exception):
                        raise
        return future.result()
