"""Bounded timing metrics. Never store media, identifiers, labels or model output."""

from __future__ import annotations

import threading
import time
from collections import deque

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

_BUCKETS = (
    0.0001,
    0.00025,
    0.0005,
    0.001,
    0.0025,
    0.005,
    0.01,
    0.02,
    0.04,
    0.06,
    0.08,
    0.1,
    0.15,
    0.2,
    0.3,
    0.5,
    0.75,
    1,
    1.5,
    2,
    3,
    5,
    8,
    12,
    20,
    30,
)


class StreamTimer:
    """CUDA event pairs on the caller's stream. Never wait for unfinished GPU work."""

    def __init__(self, metrics, torch):
        self.metrics = metrics
        self.torch = torch
        self.pending = []
        self.samples = {}

    def start(self, stage, every=1):
        i = self.samples.get(stage, 0)
        self.samples[stage] = i + 1
        if i % every:
            return None
        event = self.torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def stop(self, stage, start):
        if start is not None:
            end = self.torch.cuda.Event(enable_timing=True)
            end.record()
            self.pending.append((stage, start, end))

    def collect(self):
        # Collect after an existing CPU read. Pending pairs stay request-local.
        waiting = []
        for stage, start, end in self.pending:
            if end.query():
                self.metrics.gpu.labels(stage).observe(start.elapsed_time(end) / 1000)
            else:
                waiting.append((stage, start, end))
        self.pending = waiting


class VisionMetrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        self.memory_guard = None
        self.registry.register(self)

        def histogram(name, help_text, *labels):
            return Histogram(
                'notsosafety_' + name + '_seconds',
                help_text,
                labels,
                registry=self.registry,
                buckets=_BUCKETS,
            )

        self.wait = histogram('queue', 'Time before work starts, excluding cached submissions.', 'lane')
        self.service = histogram(
            'forward', 'Batch wall time including transfers, excluding queue wait.', 'lane', 'size'
        )
        self.model = histogram(
            'model_gpu', 'CUDA stream elapsed time for model and calibration.', 'lane', 'size'
        )
        self.gpu = histogram('video_gpu', 'Sampled CUDA stream time per video operation.', 'stage')
        self.requests = histogram(
            'request', 'Scorer wall time including waits, excluding HTTP.', 'lane', 'outcome'
        )
        self.stage = histogram('video_stage', 'Wall time in each video phase per admitted request.', 'stage')
        self.outcomes = Counter(
            'notsosafety_video_outcomes',
            'Video completion or fallback reason.',
            ('reason',),
            registry=self.registry,
        )
        # Publish zeros before the first rare event so rate() sees the first increment.
        for reason in ('ok', 'busy', 'unsupported', 'memory', 'queue_full', 'crasher', 'error'):
            self.outcomes.labels(reason)
        for phase in ('queued', 'timeline', 'extract', 'preprocess', 'inference', 'png', 'idle'):
            self.outcomes.labels('timeout_' + phase)
        self.depth = Gauge(
            'notsosafety_pending', 'Current waiting classifier batches.', ('lane',), registry=self.registry
        )
        self.active = Gauge(
            'notsosafety_video_active', 'Current video work by phase.', ('stage',), registry=self.registry
        )
        self.counts = Gauge(
            'notsosafety_scan_count',
            'Cumulative video scan statistics since startup.',
            ('kind',),
            registry=self.registry,
        )
        self._lock = threading.Lock()
        self._recent = deque(maxlen=4096)
        self._serial = 0
        # Written and consumed exclusively by the classifier owner thread.
        self.last_gpu_seconds = None

    def collect(self):
        guard = self.memory_guard
        if guard is None:
            return
        from .gpu_memory import MEMORY_EVENTS, MEMORY_KINDS

        # Scrapes only read the guard's cached snapshot. Never touch CUDA here.
        stats = guard.stats()
        labels = ['service', 'device']
        values = ['notsosafety', guard.device_name]
        memory = GaugeMetricFamily('nsb_gpu_memory_bytes', 'GPU memory by kind.', labels=[*labels, 'kind'])
        for kind in MEMORY_KINDS:
            memory.add_metric([*values, kind], stats[f'gpu_{kind}_bytes'])
        yield memory
        events = CounterMetricFamily(
            'nsb_gpu_memory_events', 'GPU memory guard events.', labels=[*labels, 'event']
        )
        for event in MEMORY_EVENTS:
            if event.startswith('batch_'):
                continue  # Diffusion-only admission counters.
            events.add_metric([*values, event], stats[f'gpu_{event}_total'])
        yield events
        reclaimed = CounterMetricFamily(
            'nsb_gpu_memory_reclaimed_bytes', 'GPU cache bytes released by the guard.', labels=labels
        )
        reclaimed.add_metric(values, stats['gpu_reclaimed_bytes_total'])
        yield reclaimed

    def _record(self, kind, start, elapsed, **values):
        with self._lock:
            self._serial += 1
            self._recent.append(dict(seq=self._serial, kind=kind, start=start, elapsed=elapsed, **values))

    def recent(self, after):
        # Use the host's monotonic clock to line up timings with other workers.
        with self._lock:
            return {
                'now': time.monotonic(),
                'seq': self._serial,
                'events': [row for row in self._recent if row['seq'] > after],
            }

    def forward(self, lane, rows, start, wait):
        seconds = time.monotonic() - start
        size = '1' if rows == 1 else '8' if rows == 8 else 'other'
        self.service.labels(lane, size).observe(seconds)
        gpu = self.last_gpu_seconds
        if gpu is not None:
            self.model.labels(lane, size).observe(gpu)
        self._record('forward', start, seconds, lane=lane, rows=rows, wait=wait, gpu=gpu)

    def request(self, lane, start, outcome, inputs=0, scored=0):
        seconds = time.monotonic() - start
        self.requests.labels(lane, outcome).observe(seconds)
        self._record('request', start, seconds, lane=lane, outcome=outcome, inputs=inputs, scored=scored)

    def render(self, info):
        for lane, count in info['inference_waiting'].items():
            self.depth.labels(lane).set(count)
        for stage in ('queued', 'timeline', 'extract', 'preprocess', 'inference', 'png'):
            self.active.labels(stage).set(info['active_stages'].get(stage, 0))
        for key, value in info['scan_counts'].items():
            self.counts.labels(key).set(value)
        return generate_latest(self.registry)
