"""Optional CPU clip head for the default Vision Large video policy."""

import hashlib
from pathlib import Path

import numpy as np
from .vision_review import VIDEO_POLICY, temporal_strength

CHECKPOINT_SHA = '083d08ea5539c42f469a1a236fc80231f32233285771fe5ae1987c92bb559863'


def load_head(directory, scorer):
    from .video_model import NotSoSafetyVideoMIL

    config = Path(directory) / 'config.json'
    if hashlib.sha256(config.read_bytes()).hexdigest() != '32cb3b9bdad20de8df7029dcf5935fbf418a075c93515c30c291240977a1bff2':
        raise ValueError('Unexpected temporal configuration')
    weights = Path(directory) / 'model.safetensors'
    if hashlib.sha256(weights.read_bytes()).hexdigest() != CHECKPOINT_SHA:
        raise ValueError('Unexpected temporal weights')
    head = NotSoSafetyVideoMIL.load(directory).eval().requires_grad_(False)
    if head.labels != list(scorer.labels) or head.feature_dim != 1152 or scorer.feature_graph is None:
        raise ValueError('Incompatible temporal head')
    return head


class VideoEvidence:
    """Provide clip scores to the API without rewriting any frame predictions."""

    def __init__(self, head):
        self.head = head
        self.payload = None

    @staticmethod
    def should_stop(scores, adult):
        return temporal_strength(scores) >= VIDEO_POLICY['early']

    def finish(self, result, stop, adult):
        import torch

        rows = result['vision_results']
        events = [self.should_stop(r['scores'], adult) for r in rows if r is not None]
        pairs = [row.pop('_trial') for row in rows if row is not None]
        n = len(events)
        if not adult or not n or len(rows) != len(result['timestamps_s']) or any(r is None for r in rows[:n]):
            raise ValueError('Incomplete temporal input')
        self.payload = {'policy': VIDEO_POLICY['id'], 'scores': None}
        if any(events):
            if (stop and events.index(True) + 1 != n) or (not stop and n != len(rows)):
                raise ValueError('Unexpected stop position')
            return
        if n != len(rows):
            raise ValueError('Temporal scoring requires every selected frame')
        emb, logits = map(np.stack, zip(*pairs, strict=True))
        timestamps = np.asarray(result['timestamps_s'], dtype=np.float32)
        dt = np.maximum(0, np.diff(timestamps, prepend=timestamps[:1]))
        with torch.inference_mode():
            inputs = [torch.from_numpy(x).unsqueeze(0) for x in (emb, logits, dt)]
            probs = self.head.calibrated_probs(*inputs)[0].numpy()
        if not np.isfinite(probs).all():
            raise ValueError('Invalid temporal probabilities')
        self.payload['scores'] = dict(zip(self.head.labels, probs.tolist(), strict=True))
