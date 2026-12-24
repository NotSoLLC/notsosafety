"""Reuse exact SigLIP tile scores without changing the shape of a forward pass."""
from __future__ import annotations

import hashlib
import threading
from collections import Counter, OrderedDict
from typing import Callable

import numpy as np


# A model in eval mode operates independently on each row. Changing the
# batch size can still change the CUDA kernel and the resulting probabilities.
# Keep the original row index too, including for a short final batch.
TileKey = tuple[int, int, bytes]


def normalize_tiles(pixels: np.ndarray) -> np.ndarray:
    """Use the original float32 arithmetic and channels-last strides."""
    values = pixels.astype(np.float32)
    values /= 255.0
    values -= 0.5
    values /= 0.5
    return values.transpose(0, 3, 1, 2)


class TileBatches:
    """One bounded score cache per loaded model. Never retain pixels or decisions."""

    def __init__(self, labels: int, capacity: int = 32768):
        self.labels = labels
        self.capacity = max(0, capacity)
        self._cache: OrderedDict[TileKey, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        self._counts = Counter(
            requested_batches=0, requested_tiles=0, forward_batches=0, forward_tiles=0,
            saved_batches=0, saved_tiles=0, queue_hits=0,
        )

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {'capacity': self.capacity, 'entries': len(self._cache), **self._counts}

    def _lookup(self, keys: list[TileKey]) -> dict[TileKey, np.ndarray]:
        found = {}
        with self._lock:
            for key in keys:
                if key in self._cache:
                    found[key] = self._cache[key]
                    self._cache.move_to_end(key)
        return found

    def forward(
        self, inputs: np.ndarray, keys: list[TileKey], run: Callable[[np.ndarray], np.ndarray],
    ) -> np.ndarray:
        """Only the GPU owner calls this. A previous queued request may have filled the cache."""
        if keys:
            found = self._lookup(keys)
            if len(found) == len(keys):
                with self._lock:
                    self._counts['queue_hits'] += 1
                    self._counts['saved_batches'] += 1
                    self._counts['saved_tiles'] += len(keys)
                return np.stack([found[key] for key in keys])

        probs = run(inputs)
        if probs.shape != (len(inputs), self.labels) or not np.isfinite(probs).all():
            raise ValueError('Invalid probabilities from NotSoSafety model')
        with self._lock:
            self._counts['forward_batches'] += 1
            self._counts['forward_tiles'] += len(inputs)
            for key, row in zip(keys, probs):
                self._cache[key] = row.copy()
                self._cache.move_to_end(key)
                if len(self._cache) > self.capacity:
                    self._cache.popitem(last=False)
        return probs

    def predict(
        self,
        tiles: list[np.ndarray],
        batch_size: int,
        submit: Callable[[np.ndarray, list[TileKey]], np.ndarray],
        check_deadline: Callable[[], None],
    ) -> np.ndarray:
        """Reassemble all tile probabilities in input order, including duplicate rows."""
        full = len(tiles) // batch_size * batch_size
        chunks = []
        for start, stop, size in ((0, full, batch_size), (full, len(tiles), len(tiles) - full)):
            if start == stop:
                continue
            group = tiles[start:stop]
            check_deadline()
            with self._lock:
                self._counts['requested_batches'] += len(group) // size
                self._counts['requested_tiles'] += len(group)
            if not self.capacity:
                for pos in range(0, len(group), size):
                    check_deadline()
                    chunks.append(submit(normalize_tiles(np.stack(group[pos:pos + size])), []))
                continue

            # Every tile is already an RGB canvas of the model's fixed input size.
            # Hash the exact bytes before the pointwise normalization.
            keys = []
            for index, pixels in enumerate(group):
                if index % size == 0:
                    check_deadline()
                keys.append((size, index % size, hashlib.sha256(pixels).digest()))
            scores = self._lookup(keys)

            # Pack misses down each column independently. For example, two
            # batches with missing rows [A, -] and [-, B] need one pass [A, B].
            # A column that runs out keeps its original tile as padding.
            columns = [dict() for _ in range(size)]
            for index, key in enumerate(keys):
                if key not in scores:
                    columns[index % size].setdefault(key, index)
            todo = [list(column.values()) for column in columns]
            steps = max(map(len, todo))
            for step in range(steps):
                check_deadline()
                indices = [column[step] if step < len(column) else slot for slot, column in enumerate(todo)]
                batch_keys = [keys[i] for i in indices]
                inputs = normalize_tiles(np.stack([group[i] for i in indices]))
                probs = submit(inputs, batch_keys)
                scores.update(zip(batch_keys, probs))
            chunks.append(np.stack([scores[key] for key in keys]))
            # Only credit completed groups. A deadline or a failed GPU pass
            # must never be counted as work saved by the cache.
            with self._lock:
                self._counts['saved_batches'] += len(group) // size - steps
                self._counts['saved_tiles'] += len(group) - steps * size
        check_deadline()
        return np.concatenate(chunks, axis=0)
