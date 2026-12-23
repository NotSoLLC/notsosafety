"""Batch equal-shape Audio windows and retain per-upload positions and routing."""

from __future__ import annotations

from itertools import islice

import numpy as np


def audio_batch(client, owners, results):
    model = client.models._get("audio")

    def windows():
        for owner in owners:
            if owner.stopped:
                continue
            for mel, positions in model.frontend.batches(owner.pcm, 8):
                for row, position in zip(mel, positions, strict=True):
                    if owner.stopped:
                        break
                    yield owner, row, position
                if owner.stopped:
                    break

    rows = windows()
    while chunk := list(islice(rows, 8)):
        chunk = [item for item in chunk if not item[0].stopped]
        if not chunk:
            continue
        client.devices.begin()
        scores = model.predict(mel=np.stack([row for _, row, _ in chunk]))
        report = client.devices.report()
        for (owner, _, (start, end)), output in zip(chunk, scores, strict=True):
            owner.record_routes(report)
            results[owner].append((start, end, model.named(output)))
