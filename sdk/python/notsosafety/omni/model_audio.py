"""NumPy equivalent of the 16 kHz Audio ONNX reference frontend."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np


class AudioFrontend:
    def __init__(self, meta: dict) -> None:
        self.rate = int(meta["sample_rate"])
        self.fft = int(meta["n_fft"])
        self.hop = int(meta["hop_length"])
        self.target = int(meta["target_frames"])
        self.step = int(meta["hop_frames"])
        self.top_db = float(meta["top_db"])
        if self.rate != 16000 or self.fft != meta["win_length"] or not 0 < self.step <= self.target:
            raise ValueError("Unsupported audio frontend")

        # Periodic Hann and unnormalized HTK triangular filters.
        phase = np.arange(self.fft, dtype=np.float32) * np.float32(2 * np.pi / self.fft)
        self.hann = 0.5 - 0.5 * np.cos(phase)
        frequencies = np.linspace(0, self.rate / 2, self.fft // 2 + 1)
        limits = 2595 * np.log10(1 + np.array([meta["f_min"], meta["f_max"]]) / 700)
        mels = np.linspace(*limits, int(meta["n_mels"]) + 2)
        bins = 700 * (10 ** (mels[:, None] / 2595) - 1)
        lo, mid, hi = bins[:-2], bins[1:-1], bins[2:]
        up = (frequencies - lo) / (mid - lo)
        down = (hi - frequencies) / (hi - mid)
        self.filters = np.maximum(0, np.minimum(up, down)).astype(np.float32)

    def _spectrogram(self, pcm: np.ndarray) -> np.ndarray:
        pad = self.fft // 2
        # Reflection requires more samples than the padding width.
        padded = np.pad(pcm, pad, mode="reflect" if len(pcm) > pad else "constant")
        frames = np.lib.stride_tricks.sliding_window_view(padded, self.fft)[:: self.hop]
        db = np.empty((len(self.filters), len(frames)), dtype=np.float32)
        # Bound the FFT scratch space even for a long track.
        for i in range(0, len(frames), 4096):
            spectrum = np.fft.rfft(frames[i : i + 4096] * self.hann)
            power = (spectrum.real**2 + spectrum.imag**2).astype(np.float32, copy=False)
            mel = self.filters @ power.T
            db[:, i : i + len(power)] = 10 * np.log10(np.maximum(mel, 1e-10))
        np.maximum(db, db.max() - self.top_db, out=db)
        return db

    def batches(
        self, pcm: np.ndarray, batch_size: int
    ) -> Iterator[tuple[np.ndarray, list[tuple[float, float]]]]:
        pcm = np.asarray(pcm, dtype=np.float32)
        if pcm.ndim != 1 or not pcm.size or not np.isfinite(pcm).all():
            raise ValueError("Audio requires nonempty, finite mono PCM")
        duration = len(pcm) / self.rate
        db = self._spectrogram(pcm)
        if db.shape[1] < self.target:
            # The ONNX graph has no padding mask. Match its standalone loader
            # by using the clip floor and reporting only the real duration.
            db = np.pad(db, ((0, 0), (0, self.target - db.shape[1])), constant_values=db.min())

        last = db.shape[1] - self.target
        windows, spans = [], []
        for offset in range(0, last + self.step, self.step):
            start = min(offset, last)  # Keep a final window aligned to the tail.
            end = start + self.target
            windows.append(db[:, start:end])
            spans.append((start * self.hop / self.rate, min(end * self.hop / self.rate, duration)))
            if len(windows) == batch_size or start == last:
                yield np.stack(windows), spans
                windows, spans = [], []
