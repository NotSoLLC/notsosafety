"""Lazy ONNX Runtime adapters for the selected bundle and device providers."""

from __future__ import annotations

import json
import platform
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from .artifacts import MODELS, model_specs, threshold_table

if TYPE_CHECKING:
    import numpy as np
    from PIL.Image import Image

_BATCH_SIZE = 8
_TEXT_LIMIT = 2048
_TEXT_TOKEN_BUDGET = 2048
_TEXT_BATCH_ROWS = 32
CHUNK_CHAR_TRIGGER = 280
WINDOW_CHARS = 240
STRIDE_CHARS = 160
MAX_CHUNKS = 12
_CONTEXT_SINK_LABELS = frozenset({
    "text/context/profanity",
    "text/context/gaming_fiction",
    "text/context/meta_discussion",
})


def split_long_text_windows(
    text: str,
    *,
    trigger: int = CHUNK_CHAR_TRIGGER,
    window_chars: int = WINDOW_CHARS,
    stride_chars: int = STRIDE_CHARS,
    max_chunks: int = MAX_CHUNKS,
) -> list[str]:
    """Split long text (> trigger chars) into overlapping boundary-aware windows covering start, middle, and tail."""
    if not text or len(text) <= trigger or max_chunks <= 0:
        return []
    n = len(text)
    win = max(1, int(window_chars))
    stride = max(1, int(stride_chars))
    cap = max(1, int(max_chunks))

    def _snap_end(start: int, raw_end: int) -> int:
        if raw_end >= n:
            return n
        lo = start + max(1, win // 2)
        nl = text.rfind("\n", lo, raw_end)
        if nl > start:
            return nl
        best_sent = -1
        for sep in (". ", "! ", "? ", "。", "！", "？"):
            pos = text.rfind(sep, lo, raw_end)
            if pos > best_sent:
                best_sent = pos + len(sep)
        if best_sent > lo:
            return best_sent
        ws = text.rfind(" ", lo, raw_end)
        if ws > lo:
            return ws
        wt = text.rfind("\t", lo, raw_end)
        if wt > lo:
            return wt
        return raw_end

    def _snap_start(raw_start: int) -> int:
        if raw_start <= 0:
            return 0
        lo = max(0, raw_start - max(1, win // 4))
        hi = min(n, raw_start + max(1, win // 4))
        nl = text.rfind("\n", lo, raw_start + 1)
        if nl >= lo:
            return nl + 1
        for sep in (". ", "! ", "? "):
            pos = text.rfind(sep, lo, raw_start + 1)
            if pos >= lo:
                return pos + len(sep)
        ws_back = text.rfind(" ", lo, raw_start + 1)
        if ws_back >= lo:
            return ws_back + 1
        ws_fwd = text.find(" ", raw_start, hi)
        if ws_fwd != -1:
            return ws_fwd + 1
        return raw_start

    if n <= win:
        starts = [0]
    else:
        max_start = n - win
        all_starts = list(range(0, max_start + 1, stride))
        if all_starts[-1] != max_start:
            all_starts.append(max_start)
        if len(all_starts) <= cap:
            starts = all_starts
        elif cap == 1:
            starts = [0]
        else:
            starts = []
            seen_s: set[int] = set()
            for i in range(cap):
                s = round(i * max_start / (cap - 1))
                if s not in seen_s:
                    seen_s.add(s)
                    starts.append(s)
            if starts[0] != 0:
                starts[0] = 0
            if starts[-1] != max_start:
                starts[-1] = max_start

    windows_out: list[str] = []
    seen_w: set[str] = set()
    last_idx = len(starts) - 1
    for i, raw_start in enumerate(starts):
        s = 0 if i == 0 else _snap_start(raw_start)
        if i == last_idx:
            s = min(s, max(0, n - win))
            if s > 0 and not text[s - 1].isspace():
                lo = max(0, s - max(1, win // 4))
                bnd = max(text.rfind(" ", lo, s), text.rfind("\n", lo, s))
                if bnd >= lo:
                    s = bnd + 1
            e = n
        else:
            e = _snap_end(s, min(n, s + win))
            if e <= s:
                e = min(n, s + win)
        chunk = text[s:e].strip()
        if chunk and chunk not in seen_w:
            seen_w.add(chunk)
            windows_out.append(chunk)
            if len(windows_out) >= cap:
                break
    return windows_out


def aggregate_chunked_scores(global_scores: dict[str, float], window_scores: list[dict[str, float]]) -> dict[str, float]:
    """Max-pool harm heads and text/subject/minor across global + windows; keep context sinks global."""
    out = dict(global_scores)
    for ws in window_scores:
        for lbl, val in ws.items():
            if lbl in _CONTEXT_SINK_LABELS:
                continue
            fv = float(val)
            if lbl not in out or fv > out[lbl]:
                out[lbl] = fv
    return out


def _vision_tiles(image: Image, size: int) -> Iterator[np.ndarray]:
    """Match the Vision loader's default strip tiling and RGB letterbox."""
    import numpy as np
    from PIL import Image

    width, height = image.size
    short, long = sorted(image.size)
    if short < 1 or long > 32 * short:
        raise ValueError("Unsupported image aspect ratio")
    image = image.convert("RGB")
    # Include a final tile flush with the edge even for a partial stride.
    last = long - short if long > 2.5 * short else 0
    stride = max(1, int(short * 0.75))
    for start in range(0, last + stride, stride):
        offset = min(start, last)
        tile = image
        if last:
            if width > height:
                tile = image.crop((offset, 0, offset + short, height))
            else:
                tile = image.crop((0, offset, width, offset + short))
        scale = size / max(tile.size)
        w, h = (max(1, round(d * scale)) for d in tile.size)
        canvas = Image.new("RGB", (size, size), (128, 128, 128))
        canvas.paste(tile.resize((w, h), Image.Resampling.BICUBIC), ((size - w) // 2, (size - h) // 2))
        pixels = np.asarray(canvas, dtype=np.float32) / 255.0
        yield ((pixels - 0.5) / 0.5).transpose(2, 0, 1)


def _vision_batches(
    images: list[Image], size: int, *, isolate: bool = False
) -> Iterator[tuple[list[int], np.ndarray]]:
    """Keep strip tiles together and optionally separate unrelated images."""
    import numpy as np

    owners, tiles = [], []
    for index, image in enumerate(images):
        for tile in _vision_tiles(image, size):
            owners.append(index)
            tiles.append(tile)
            if len(tiles) == _BATCH_SIZE:
                yield owners, np.stack(tiles)
                owners, tiles = [], []
        if isolate and tiles:
            yield owners, np.stack(tiles)
            owners, tiles = [], []
    if tiles:
        yield owners, np.stack(tiles)


def _text_batches(tokenizer, texts: list[str]) -> Iterator[tuple[list[int], np.ndarray, np.ndarray]]:
    """Batch equal lengths to preserve the individual INT8 graph's scores."""
    import numpy as np

    # The quantized exports can change scores when other messages add padding.
    # Bound the staging area and keep token positions identical to single calls.
    for start in range(0, len(texts), _TEXT_BATCH_ROWS):
        groups = {}
        for index in range(start, min(len(texts), start + _TEXT_BATCH_ROWS)):
            encoded = tokenizer.encode(texts[index])
            if len(encoded) > _TEXT_LIMIT:
                raise ValueError(f"Text exceeds the preview limit of {_TEXT_LIMIT} tokens")
            groups.setdefault(len(encoded), []).append((index, encoded))
        for width, rows in groups.items():
            # Allow for providers which round up to fixed power-of-two shapes.
            bucket = max(32, 1 << (width - 1).bit_length())
            count = _TEXT_TOKEN_BUDGET // bucket
            for offset in range(0, len(rows), count):
                group = rows[offset : offset + count]
                owners = [index for index, _ in group]
                ids = np.asarray([encoded.ids for _, encoded in group], dtype=np.int64)
                mask = np.asarray([encoded.attention_mask for _, encoded in group], dtype=np.int64)
                yield owners, ids, mask


class _Model:
    def __init__(
        self,
        family: str,
        resolve: Callable[[str], Path],
        threads: int,
        *,
        specs=MODELS,
        devices=None,
        censor_pack=None,
    ) -> None:
        # Check local dependencies before resolving potentially large weights.
        try:
            import_module("onnxruntime")

            if family == "text":
                from tokenizers import Tokenizer
            elif family == "vision":
                import_module("PIL.Image")
        except ImportError as exc:
            raise ImportError(f"Install notsosafety[{family}] for {family} inference") from exc

        root = resolve(family) / "onnx"
        manifest = specs[family]
        stem = manifest["repo"].rsplit("/", 1)[-1]
        variant = manifest["precision"]
        filename = f"{stem}.{variant}.onnx"
        meta = json.loads((root / f"{stem}.json").read_text(encoding="utf-8"))
        formats = {f"notsosafety-{family}-onnx/1"}
        if family == "audio":
            formats.add("notsosafety-audio-onnx/2")
        if (
            meta["format"] not in formats
            or meta["files"][variant] != filename
            or meta["output"]["name"] != "probs"
            or f"onnx/{filename}" not in manifest["files"]
        ):
            raise ValueError(f"Incompatible {family} ONNX export")
        self.labels = tuple(meta["labels"])
        expected = threshold_table({family: manifest["size"]})
        if len(self.labels) != len(expected) or set(self.labels) != expected.keys():
            raise ValueError(f"Invalid {family} label map")
        if family == "text":
            self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
            # The shipped tokenizer silently truncates. Detect overflow instead.
            self.tokenizer.no_truncation()
            self.tokenizer.no_padding()
        elif family == "vision":
            self.image_size = int(meta["image_size"])
        elif family == "audio":
            from .model_audio import AudioFrontend

            self.frontend = AudioFrontend(meta)

        path = root / filename
        self._run_options = None
        if family == "text" and censor_pack is not None:
            self.censor = censor_pack
            if not censor_pack.separate_encoder:
                path = censor_pack.encoder(manifest)
            if getattr(censor_pack, "fused", False):
                import onnxruntime as ort

                self._run_options = ort.RunOptions()
                self._run_options.only_execute_path_to_fetches = True
        if devices is None:
            from .devices import Devices

            devices = Devices("cpu", [family])
        self.session = devices.session(family, path, threads, precision=variant)
        # On Linux x86, the INT8 Vision graphs can shift a score by more than
        # two percentage points when rows from another image share the batch.
        # Match a single-image call, including its existing strip tile groups.
        self.isolate_vision = (
            family == "vision"
            and variant == "int8"
            and devices.choice(family) in ("cpu", "auto")
            and platform.system() == "Linux"
            and platform.machine().lower() in {"amd64", "x86_64"}
        )

    def predict(self, **inputs: np.ndarray) -> np.ndarray:
        # All three graphs already apply per-label temperature and sigmoid.
        if self._run_options is not None:
            scores = self.session.run(["probs"], inputs, run_options=self._run_options)[0]
        else:
            scores = self.session.run(["probs"], inputs)[0]
        return self.checked(scores, len(next(iter(inputs.values()))))

    def checked(self, scores: np.ndarray, rows: int) -> np.ndarray:
        import numpy as np

        if scores.shape != (rows, len(self.labels)) or not np.all((scores >= 0) & (scores <= 1)):
            raise ValueError("Invalid model probabilities")
        return scores

    def named(self, row: np.ndarray) -> dict[str, float]:
        return dict(zip(self.labels, row.tolist(), strict=True))


class Models:
    """One session per enabled family, shared by all calls on a scanner."""

    def __init__(
        self,
        resolve: Callable[[str], Path],
        threads: int = 2,
        *,
        sizes=None,
        devices=None,
        censor_pack=None,
    ) -> None:
        if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
            raise ValueError("threads must be a positive integer")
        self._resolve = resolve
        self._batch_rows = devices.batch_rows if devices is not None else lambda _: nullcontext()
        self._threads = threads
        self._options = {}
        if sizes is not None or devices is not None:
            self._options = {"specs": model_specs(sizes, devices), "devices": devices}
        if censor_pack is not None:
            self._options["censor_pack"] = censor_pack
        self._lock = Lock()
        self._models: dict[str, _Model] = {}
        self._closed = False

    def _get(self, family: str) -> _Model:
        # Serialize cold starts only. Each provider manages its own concurrency.
        with self._lock:
            if self._closed:
                raise RuntimeError("Model sessions are closed")
            if family not in {"vision", "text", "audio"}:
                raise ValueError(f"Unsupported model family: {family}")
            if family not in self._models:
                self._models[family] = _Model(family, self._resolve, self._threads, **self._options)
            return self._models[family]

    def warmup(self, family: str) -> None:
        model = self._get(family)
        if warmup := getattr(getattr(model, "session", None), "warmup_partitions", None):
            warmup()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for model in self._models.values():
                if close := getattr(getattr(model, "session", None), "close_partitions", None):
                    close()
            self._models.clear()
            if (pack := self._options.get("censor_pack")) is not None:
                pack.close()

    def vision(self, image: Image) -> dict[str, float]:
        return self.vision_batch([image])[0]

    def vision_batch(self, images: list[Image]) -> list[dict[str, float]]:
        if not images:
            return []
        model = self._get("vision")
        import numpy as np

        peaks = np.zeros((len(images), len(model.labels)), dtype=np.float32)
        isolate = getattr(model, "isolate_vision", False) is True
        for owners, pixels in _vision_batches(images, model.image_size, isolate=isolate):
            with self._batch_rows(owners):
                np.maximum.at(peaks, owners, model.predict(pixels=pixels))
        return [model.named(row) for row in peaks]

    def _text_raw_batch(self, model: _Model, texts: list[str]) -> list[dict[str, float]]:
        results = [{} for _ in texts]
        for owners, ids, mask in _text_batches(model.tokenizer, texts):
            with self._batch_rows(owners):
                scores = model.predict(input_ids=ids, attention_mask=mask)
            for index, row in zip(owners, scores, strict=True):
                results[index] = model.named(row)
        return results

    def text(self, text: str) -> dict[str, float]:
        return self.text_batch([text])[0]

    def text_spans(self, text: str) -> tuple[dict[str, float], list[dict] | None]:
        """Score an original message and decode its optional token classifications."""
        model = self._get("text")
        if not hasattr(model, "censor"):
            raise ValueError("No matching neural censor is configured")
        scores, spans = model.censor.score(model, text, limit=_TEXT_LIMIT, threads=self._threads)
        windows_list = split_long_text_windows(text)
        if windows_list:
            scores = aggregate_chunked_scores(scores, self._text_raw_batch(model, windows_list))
        return scores, spans

    def text_batch(self, texts: list[str]) -> list[dict[str, float]]:
        if not texts:
            return []
        model = self._get("text")
        flat: list[str] = list(texts)
        slices: list[tuple[int, int]] = []
        for item in texts:
            wins = split_long_text_windows(item)
            start = len(flat)
            flat.extend(wins)
            slices.append((start, len(flat)))
        raw = self._text_raw_batch(model, flat)
        return [
            aggregate_chunked_scores(raw[i], raw[s:e]) if e > s else raw[i]
            for i, (s, e) in enumerate(slices)
        ]

    def audio(self, pcm: np.ndarray) -> list[tuple[float, float, dict[str, float]]]:
        """Classify a mono 16 kHz waveform, retaining spans for per-window findings."""
        model = self._get("audio")
        result = []
        for inputs, spans in model.frontend.input_batches(pcm, _BATCH_SIZE):
            scores = model.predict(**inputs)
            for (start, end), row in zip(spans, scores, strict=True):
                result.append((start, end, model.named(row)))
        return result
