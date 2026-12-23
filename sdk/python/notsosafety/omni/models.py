"""Lazy ONNX Runtime adapters for the selected bundle and device providers."""

from __future__ import annotations

import json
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


def _vision_batches(images: list[Image], size: int) -> Iterator[tuple[list[int], np.ndarray]]:
    """Pack tiles across images, preserving each tile's original input index."""
    import numpy as np

    owners, tiles = [], []
    for index, image in enumerate(images):
        for tile in _vision_tiles(image, size):
            owners.append(index)
            tiles.append(tile)
            if len(tiles) == _BATCH_SIZE:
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
        if (
            meta["format"] != f"notsosafety-{family}-onnx/1"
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
        if family == "text" and censor_pack is not None:
            self.censor = censor_pack
            if not censor_pack.separate_encoder:
                path = censor_pack.encoder(manifest)
        if devices is None:
            from .devices import Devices

            devices = Devices("cpu", [family])
        self.session = devices.session(family, path, threads, precision=variant)

    def predict(self, **inputs: np.ndarray) -> np.ndarray:
        # All three graphs already apply per-label temperature and sigmoid.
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
        for owners, pixels in _vision_batches(images, model.image_size):
            with self._batch_rows(owners):
                np.maximum.at(peaks, owners, model.predict(pixels=pixels))
        return [model.named(row) for row in peaks]

    def text(self, text: str) -> dict[str, float]:
        return self.text_batch([text])[0]

    def text_spans(self, text: str) -> tuple[dict[str, float], list[dict] | None]:
        """Score an original message and decode its optional token classifications."""
        model = self._get("text")
        if not hasattr(model, "censor"):
            raise ValueError("No matching neural censor is configured")
        return model.censor.score(model, text, limit=_TEXT_LIMIT, threads=self._threads)

    def text_batch(self, texts: list[str]) -> list[dict[str, float]]:
        if not texts:
            return []
        model = self._get("text")
        results = [{} for _ in texts]
        for owners, ids, mask in _text_batches(model.tokenizer, texts):
            with self._batch_rows(owners):
                scores = model.predict(input_ids=ids, attention_mask=mask)
            for index, row in zip(owners, scores, strict=True):
                results[index] = model.named(row)
        return results

    def audio(self, pcm: np.ndarray) -> list[tuple[float, float, dict[str, float]]]:
        """Classify a mono 16 kHz waveform, retaining spans for per-window findings."""
        model = self._get("audio")
        result = []
        for windows, spans in model.frontend.batches(pcm, _BATCH_SIZE):
            scores = model.predict(mel=windows)
            for (start, end), row in zip(spans, scores, strict=True):
                result.append((start, end, model.named(row)))
        return result
