"""Lazy, opt-in speech transcription. Only timestamps leave the evaluator."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path

from .artifacts import _ensure

WHISPER = json.loads(Path(__file__).with_name("whisper.json").read_text(encoding="utf-8"))
GATE = 0.40
SAMPLE_RATE = 16_000


class Speech:
    def __init__(self, adapter, *, cache_dir, offline, device, threads):
        self.adapter = getattr(adapter, "transcribe", adapter)
        if adapter is not None and not callable(self.adapter):
            raise TypeError("Expected a transcriber callable or transcribe method")
        if device not in {"cpu", "cuda"}:
            raise ValueError("whisper_device must be cpu or cuda")
        self.device = device
        self.root = (
            cache_dir
            / "whisper"
            / "models--Systran--faster-whisper-small"
            / "snapshots"
            / WHISPER["revision"]
        )
        self.ready = False
        self.offline = offline
        self.threads = threads
        self.model = None

    def close(self):
        self.model = None

    def prefetch(self):
        if self.adapter is None and not self.ready:
            url = "https://huggingface.co/Systran/faster-whisper-small/resolve/" + WHISPER["revision"]
            for name, spec in WHISPER["files"].items():
                _ensure(self.root / name, f"{url}/{name}", spec, self.offline)
            self.ready = True

    def _local(self, pcm):
        if self.model is None:
            from faster_whisper import WhisperModel

            self.prefetch()
            self.model = WhisperModel(
                str(self.root),
                device=self.device,
                cpu_threads=self.threads,
                compute_type="int8" if self.device == "cpu" else "float16",
                local_files_only=True,
            )
        segments, _ = self.model.transcribe(pcm)
        return segments

    def streams(self, pcm):
        segments = self._local(pcm) if self.adapter is None else self.adapter(pcm, SAMPLE_RATE)
        streams = []
        length = 0
        for index, item in enumerate(segments):
            if index >= 2048:
                raise ValueError("Too many segments")
            if isinstance(item, Mapping):
                start = item.get("start_s", item.get("start"))
                end = item.get("end_s", item.get("end"))
                text = item.get("text")
            else:
                start, end, text = item.start, item.end, item.text
            if (
                not isinstance(text, str)
                or not math.isfinite(start)
                or not math.isfinite(end)
                or not 0 <= start <= end <= len(pcm) / SAMPLE_RATE + 0.1
            ):
                raise ValueError("Invalid speech segment")
            length += len(text)
            if length > 1_000_000:
                raise ValueError("Transcript too long")
            if text.strip():
                streams.append(
                    {"source": "audio_asr", "start_s": float(start), "end_s": float(end), "text": text}
                )
        return streams
