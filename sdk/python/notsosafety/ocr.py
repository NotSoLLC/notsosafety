"""Local image/video OCR and QR extraction for NotSoSafety.

Extracts isolated text streams (`image_ocr`, `video_ocr`, `image_qr`) and the
computed `hazard/qr_code` label using RapidOCR and zxing-cpp or OpenCV.
The default OCR engine uses CPU. The SDK can inject per-stage ONNX sessions.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import difflib
import io
from pathlib import Path
import time
import unicodedata

import numpy as np
from PIL import Image, ImageOps

QR_HAZARD_LABEL = "hazard/qr_code"
DEFAULT_MAX_SIDE = 1280
DEFAULT_QR_MAX_SIDE = 1600
DEFAULT_MIN_BOX_SCORE = 0.50
DEFAULT_MAX_CHARS = 8000
_SINGLE_PUNCT_MIN_SCORE = 0.75


@dataclass(frozen=True)
class OCRBox:
    text: str
    score: float
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True)
class QRHit:
    payload: str
    format: str
    bbox: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class ImageTextExtraction:
    ocr_text: str
    ocr_boxes: tuple[OCRBox, ...]
    qr_payloads: tuple[QRHit, ...]
    hazards: tuple[str, ...]
    width: int
    height: int
    elapsed_ms: float

    def streams(self, *, ocr_source: str = "image_ocr", qr_source: str = "image_qr") -> dict[str, str]:
        """Return non-empty extracted streams separately (never concatenated)."""
        out: dict[str, str] = {}
        if self.ocr_text:
            out[ocr_source] = self.ocr_text
        if self.qr_payloads:
            payload_text = "\n".join(hit.payload for hit in self.qr_payloads if hit.payload)
            if payload_text:
                out[qr_source] = payload_text
        return out


def _clean_text(text: str) -> str:
    norm = unicodedata.normalize("NFC", text or "")
    cleaned = "".join(
        ch for ch in norm
        if ch == "\n" or (unicodedata.category(ch) not in ("Cc", "Cf") and ch != "\x00")
    )
    return cleaned.strip()


def _is_punct_noise(text: str, score: float) -> bool:
    if len(text) == 1 and not text.isalnum() and score < _SINGLE_PUNCT_MIN_SCORE:
        return True
    return False


def reading_order_join(boxes: Sequence[OCRBox], max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Group OCR boxes into horizontal lines and join in top-to-bottom, left-to-right order."""
    valid = [b for b in boxes if _clean_text(b.text)]
    if not valid:
        return ""
    sorted_boxes = sorted(valid, key=lambda b: ((b.bbox[1] + b.bbox[3]) * 0.5, b.bbox[0]))
    lines: list[list[OCRBox]] = []
    line_ranges: list[tuple[float, float]] = []
    for box in sorted_boxes:
        y0, y1 = box.bbox[1], box.bbox[3]
        h_box = max(1.0, y1 - y0)
        best_idx = -1
        best_ratio = 0.0
        for idx, (ly0, ly1) in enumerate(line_ranges):
            h_line = max(1.0, ly1 - ly0)
            overlap = min(y1, ly1) - max(y0, ly0)
            ratio = overlap / min(h_box, h_line)
            if ratio >= 0.45 and ratio > best_ratio:
                best_ratio = ratio
                best_idx = idx
        if best_idx >= 0:
            lines[best_idx].append(box)
            ly0, ly1 = line_ranges[best_idx]
            count = len(lines[best_idx])
            line_ranges[best_idx] = (
                (ly0 * (count - 1) + y0) / count,
                (ly1 * (count - 1) + y1) / count,
            )
        else:
            lines.append([box])
            line_ranges.append((y0, y1))

    ordered = sorted(zip(line_ranges, lines), key=lambda item: (item[0][0] + item[0][1]) * 0.5)
    rendered_lines = []
    for _, line_boxes in ordered:
        line_boxes.sort(key=lambda b: b.bbox[0])
        joined = " ".join(_clean_text(b.text).replace("\n", " ") for b in line_boxes)
        joined = " ".join(joined.split())
        if joined:
            rendered_lines.append(joined)
    text = _clean_text("\n".join(rendered_lines))
    if len(text) > max_chars:
        text = text[:max_chars].rstrip()
    return text


def _decode_rgb(image: bytes | Image.Image | np.ndarray) -> tuple[np.ndarray, int, int]:
    if isinstance(image, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(image))) as im:
            im = ImageOps.exif_transpose(im)
            pil_img = _to_rgb(im)
    elif isinstance(image, Image.Image):
        pil_img = _to_rgb(ImageOps.exif_transpose(image))
    elif isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            pil_img = Image.fromarray(arr.astype(np.uint8, copy=False), mode="L").convert("RGB")
        elif arr.ndim == 3 and arr.shape[2] == 4:
            pil_img = _to_rgb(Image.fromarray(arr.astype(np.uint8, copy=False), mode="RGBA"))
        elif arr.ndim == 3 and arr.shape[2] == 3:
            return np.ascontiguousarray(arr, dtype=np.uint8), int(arr.shape[1]), int(arr.shape[0])
        else:
            raise ValueError(f"Unsupported ndarray shape for OCR: {arr.shape}")
    else:
        raise TypeError(f"Unsupported image type for OCR: {type(image)!r}")
    arr = np.ascontiguousarray(np.asarray(pil_img, dtype=np.uint8))
    return arr, int(pil_img.width), int(pil_img.height)


def _to_rgb(im: Image.Image) -> Image.Image:
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    if im.mode != "RGB":
        return im.convert("RGB")
    return im.copy()


def _resize_rgb(rgb: np.ndarray, max_side: int) -> tuple[np.ndarray, float, float]:
    h, w = rgb.shape[:2]
    longest = max(w, h)
    if longest <= max_side or longest <= 0:
        return rgb, 1.0, 1.0
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = np.asarray(
        Image.fromarray(rgb, mode="RGB").resize((new_w, new_h), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )
    return np.ascontiguousarray(resized), w / float(new_w), h / float(new_h)


def _to_gray(rgb: np.ndarray) -> np.ndarray:
    gray = np.rint(0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2])
    return np.ascontiguousarray(np.clip(gray, 0, 255).astype(np.uint8))


def _scale_bbox(bbox: tuple[float, float, float, float] | None, sx: float, sy: float) -> tuple[float, float, float, float] | None:
    if bbox is None:
        return None
    x0, y0, x1, y1 = bbox
    return (round(x0 * sx, 2), round(y0 * sy, 2), round(x1 * sx, 2), round(y1 * sy, 2))


def _zxing_position_bbox(pos) -> tuple[float, float, float, float] | None:
    try:
        xs = [pos.top_left.x, pos.top_right.x, pos.bottom_right.x, pos.bottom_left.x]
        ys = [pos.top_left.y, pos.top_right.y, pos.bottom_right.y, pos.bottom_left.y]
        return (float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys)))
    except AttributeError:
        return None


def decode_qr_codes(rgb: np.ndarray, *, max_side: int = DEFAULT_QR_MAX_SIDE) -> tuple[QRHit, ...]:
    """Decode QR codes using zxing-cpp (preferred) with OpenCV fallback, including inverted retry."""
    work, sx, sy = _resize_rgb(rgb, max_side)
    hits: list[QRHit] = []
    seen: set[str] = set()

    def _add(payload: str, fmt: str, bbox: tuple[float, float, float, float] | None) -> None:
        clean = _clean_text(payload)
        if not clean or clean in seen:
            return
        seen.add(clean)
        hits.append(QRHit(payload=clean, format=fmt, bbox=_scale_bbox(bbox, sx, sy)))

    try:
        import zxingcpp  # type: ignore[import-not-found]
    except ImportError:
        zxingcpp = None

    if zxingcpp is not None:
        def _scan_zxing(arr: np.ndarray) -> None:
            for item in zxingcpp.read_barcodes(
                arr,
                formats=zxingcpp.BarcodeFormat.QRCode,
                try_rotate=True,
                try_downscale=True,
            ):
                _add(item.text or "", str(item.format), _zxing_position_bbox(item.position))

        _scan_zxing(work)
        if not hits:
            inv = np.ascontiguousarray(255 - _to_gray(work))
            _scan_zxing(inv)
        return tuple(hits)

    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("QR detection requires zxing-cpp or OpenCV") from exc

    detector = cv2.QRCodeDetector()

    def _scan_cv2(arr: np.ndarray) -> None:
        ok, decoded, points, _ = detector.detectAndDecodeMulti(arr)
        if not ok or not decoded:
            return
        for idx, payload in enumerate(decoded):
            bbox = None
            if points is not None and idx < len(points):
                pts = np.asarray(points[idx], dtype=np.float32)
                if pts.ndim == 2 and pts.shape[1] >= 2:
                    bbox = (float(pts[:, 0].min()), float(pts[:, 1].min()),
                            float(pts[:, 0].max()), float(pts[:, 1].max()))
            _add(payload or "", "QR Code", bbox)

    _scan_cv2(work)
    if not hits:
        inv = np.ascontiguousarray(255 - _to_gray(work))
        _scan_cv2(inv)
    return tuple(hits)


class LocalImageOCR:
    """RapidOCR and independent local QR extraction."""

    def __init__(
        self,
        *,
        max_side: int = DEFAULT_MAX_SIDE,
        qr_max_side: int = DEFAULT_QR_MAX_SIDE,
        min_box_score: float = DEFAULT_MIN_BOX_SCORE,
        max_chars: int = DEFAULT_MAX_CHARS,
        intra_threads: int = 2,
        inter_threads: int = 1,
        det_limit_side_len: int = 960,
        det_limit_type: str = "max",
        use_cls: bool = True,
        model_paths: dict[str, Path] | None = None,
        sessions: dict | None = None,
    ):
        from rapidocr import RapidOCR  # type: ignore[import-not-found]

        self.max_side = max_side
        self.qr_max_side = qr_max_side
        self.min_box_score = min_box_score
        self.max_chars = max_chars
        self._engine = RapidOCR(params={
            **{f"{k}.model_path": str(v) for k, v in (model_paths or {}).items()},
            "Global.log_level": "error",
            "Global.text_score": float(min_box_score),
            "Global.use_cls": bool(use_cls),
            "EngineConfig.onnxruntime.use_cuda": False,
            "EngineConfig.onnxruntime.use_dml": False,
            "EngineConfig.onnxruntime.use_cann": False,
            "EngineConfig.onnxruntime.use_coreml": False,
            "EngineConfig.onnxruntime.intra_op_num_threads": int(intra_threads),
            "EngineConfig.onnxruntime.inter_op_num_threads": int(inter_threads),
            "EngineConfig.onnxruntime.enable_cpu_mem_arena": False,
            "Det.limit_side_len": int(det_limit_side_len),
            "Det.limit_type": str(det_limit_type),
        })
        if sessions:
            # RapidOCR 3.10 accepts a real InferenceSession in each stage's
            # config. Bind it before loading to avoid building duplicate models.
            from omegaconf import flag_override

            for name, session in sessions.items():
                cfg = self._engine.cfg[name]
                with flag_override(cfg, "allow_objects", True):
                    cfg.session = session.raw
                stage = getattr(self._engine, f"_load_{name.lower()}_model")()
                # Keep RapidOCR's input/output and character dictionary handling.
                # Only dispatch run() through the SDK's provider selection.
                stage.session.session = session

    def extract(self, image: bytes | Image.Image | np.ndarray, *, decode_qr: bool = True) -> ImageTextExtraction:
        t0 = time.monotonic()
        rgb, orig_w, orig_h = _decode_rgb(image)
        qr_hits = decode_qr_codes(rgb, max_side=self.qr_max_side) if decode_qr else ()
        work, sx, sy = _resize_rgb(rgb, self.max_side)
        out = self._engine(work)

        boxes: list[OCRBox] = []
        raw_boxes = getattr(out, "boxes", None)
        raw_txts = getattr(out, "txts", None)
        raw_scores = getattr(out, "scores", None)
        if raw_txts and raw_scores and raw_boxes is not None:
            for poly, txt, score in zip(raw_boxes, raw_txts, raw_scores):
                sc = float(score)
                clean = _clean_text(str(txt))
                if not clean or sc < self.min_box_score or _is_punct_noise(clean, sc):
                    continue
                pts = np.asarray(poly, dtype=np.float32)
                x0 = float(pts[:, 0].min()) * sx
                y0 = float(pts[:, 1].min()) * sy
                x1 = float(pts[:, 0].max()) * sx
                y1 = float(pts[:, 1].max()) * sy
                boxes.append(OCRBox(
                    text=clean,
                    score=round(sc, 4),
                    bbox=(round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)),
                ))

        ocr_text = reading_order_join(boxes, max_chars=self.max_chars)
        hazards = (QR_HAZARD_LABEL,) if qr_hits else ()
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return ImageTextExtraction(
            ocr_text=ocr_text,
            ocr_boxes=tuple(boxes),
            qr_payloads=qr_hits,
            hazards=hazards,
            width=orig_w,
            height=orig_h,
            elapsed_ms=elapsed_ms,
        )

    def extract_video_frames(
        self,
        frames: Iterable[bytes | Image.Image | np.ndarray],
        *,
        dedup_ratio: float = 0.90,
    ) -> list[tuple[int, ImageTextExtraction]]:
        """Extract text/QR across video frames, suppressing consecutive near-duplicate overlays."""
        kept: list[tuple[int, ImageTextExtraction]] = []
        prev_norm: str | None = None
        prev_qr: tuple[str, ...] | None = None
        for idx, frame in enumerate(frames):
            res = self.extract(frame)
            cur_norm = " ".join(res.ocr_text.lower().split())
            cur_qr = tuple(h.payload for h in res.qr_payloads)
            if not cur_norm and not cur_qr:
                continue
            if prev_norm is not None and cur_qr == prev_qr:
                if cur_norm == prev_norm:
                    continue
                if prev_norm and cur_norm:
                    ratio = difflib.SequenceMatcher(None, prev_norm, cur_norm).quick_ratio()
                    if ratio >= dedup_ratio:
                        continue
            kept.append((idx, res))
            prev_norm = cur_norm
            prev_qr = cur_qr
        return kept
