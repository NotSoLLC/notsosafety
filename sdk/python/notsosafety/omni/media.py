"""CPU media decoding and extraction for the local scanner.

Only the requested streams and detectors run. The caller owns model scoring and
the final decision. Raw media and strings stay in the intermediate objects here.
"""

from __future__ import annotations

import hashlib
import io
import math
import shutil
import subprocess
from concurrent.futures import CancelledError
from dataclasses import dataclass, field, replace
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from typing import TYPE_CHECKING

from .devices import OCR_STAGES, DeviceError, Devices
from .downscale import DEFAULT_DOWNSCALE
from .files import _Spool

if TYPE_CHECKING:
    import numpy as np
    from PIL import Image
    from ..video import VideoMetadata

_VISUAL = {"image_matching", "vision", "ocr", "qr_code", "flashing_epilepsy", "client_crasher", "oversized_image"}
_FRAMES = {"image_matching", "vision", "ocr", "qr_code"}
_SOUND = {"audio_events", "audio_jumpscare", "whisper"}
_MAX_FRAME_PIXELS = 128 * 1024 * 1024
_OCR_MODELS = {
    "Det": (
        "PP-OCRv6_det_small.onnx",
        "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
    ),
    "Cls": (
        "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
        "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
    ),
    "Rec": (
        "PP-OCRv6_rec_small.onnx",
        "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
    ),
}


@dataclass(frozen=True)
class Frame:
    index: int
    timestamp_s: float
    image: Image.Image = field(repr=False)
    ocr_text: str = field(default="", repr=False)
    qr_payloads: tuple[str, ...] = field(default=(), repr=False)
    alpha: Image.Image | None = field(default=None, repr=False)
    jpeg_options: dict | None = field(default=None, repr=False)


@dataclass
class MediaResult:
    kind: str
    frames: tuple[Frame, ...] = ()
    pcm: np.ndarray | None = field(default=None, repr=False)
    hazards: dict[str, dict] = field(default_factory=dict)
    coverage: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    duration_s: float = 0.0
    audio_duration_s: float = 0.0
    flashing_duration_s: float = 0.0
    motion_metadata: VideoMetadata | None = None
    image_output: bool = False

    def fail(self, names, reason: str) -> None:
        for name in names:
            self.coverage[name] = "error"
            self.errors[name] = reason


def _has_audio(path: str) -> bool:
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            path,
        ],
        capture_output=True,
        timeout=15,
        check=True,
    )
    return bool(probe.stdout.strip())


def _read_audio(source: str | bytes, checks, result: MediaResult) -> None:
    from .. import audio_dsp

    # Probe only when an enabled consumer needs sound. Empty PCM from an
    # existing track is a decode error, distinct from a missing track.
    if result.kind == "video" and not _has_audio(source):
        return
    limit = audio_dsp.DEFAULT_MAX_SECONDS
    audio = audio_dsp.decode_audio_pcm(source, max_seconds=limit + 0.1)
    if not audio.samples.size:
        result.fail(checks, "empty_audio_track")
        return
    if audio.duration_s > limit:
        result.fail(checks, "audio_duration_limit")
        return
    result.pcm = audio.samples
    result.audio_duration_s = audio.duration_s
    if result.kind == "audio":
        result.duration_s = audio.duration_s
    for name in checks:
        result.coverage[name] = "ran"
    if "audio_jumpscare" in checks:
        hazard = audio_dsp.scan_audio_hazards(audio)
        if hazard.jumpscare_detected:
            result.hazards[audio_dsp.JUMPSCARE_HAZARD_LABEL] = {
                "timestamp_s": hazard.jumpscare_time_s,
                "score": hazard.jumpscare_score,
            }


class Media:
    """One lazy OCR engine per scanner. Independent calls share only the engine."""

    def __init__(self, *, threads: int = 2, devices: Devices | None = None):
        self._threads = threads
        self._devices = devices
        self._lock = RLock()
        self._engine = None
        self._paths: dict[str, Path] = {}

    def prefetch(self) -> None:
        """Verify the models already bundled with the OCR extra, without network I/O."""
        with self._lock:
            if self._paths:
                return
            try:
                package = metadata.distribution("rapidocr")
            except metadata.PackageNotFoundError as exc:
                raise ImportError(
                    "Install notsosafety[ocr] for image text extraction"
                ) from exc
            if package.version != "3.10.1":
                raise ImportError("The OCR extra requires rapidocr==3.10.1")
            paths = {}
            for stage, (name, digest) in _OCR_MODELS.items():
                path = Path(package.locate_file(f"rapidocr/models/{name}"))
                if (
                    not path.is_file()
                    or hashlib.sha256(path.read_bytes()).hexdigest() != digest
                ):
                    raise OSError(
                        f"Missing or corrupt RapidOCR {stage} model. Reinstall the OCR extra."
                    )
                paths[stage] = path
            self._paths = paths

    def warmup(self) -> None:
        with self._lock:
            if self._engine is None:
                self.prefetch()
                from ..ocr import LocalImageOCR

                sessions = None
                if self._devices is not None:
                    sessions = {
                        name: self._devices.session(
                            stage, self._paths[name], self._threads, precision="fp32"
                        )
                        for name, stage in OCR_STAGES.items()
                    }
                self._engine = LocalImageOCR(
                    intra_threads=self._threads,
                    model_paths=self._paths,
                    sessions=sessions,
                )

    def close(self) -> None:
        with self._lock:
            self._engine = None
            self._paths = {}

    def _frame(self, sample, checks, result: MediaResult) -> Frame:
        text = ""
        qr = ()
        alpha = None
        if sample.image.mode == "RGBA":
            # Keep the original alpha for the optional copy. All models still
            # see the same three color channels as a scan without output.
            alpha = sample.image.getchannel("A")
            sample = replace(sample, image=sample.image.convert("RGB"))
        # Keep decoder/model failures isolated. Recognized strings and URLs
        # must never be interpolated into an exception returned to the caller.
        if "ocr" in checks and "ocr" not in result.errors:
            try:
                with self._lock:
                    self.warmup()
                    text = self._engine.extract(sample.image, decode_qr=False).ocr_text
            except ImportError:
                result.fail({"ocr"}, "ocr_dependency_missing")
            except DeviceError:
                raise
            except Exception as exc:  # noqa: BLE001 - isolate native failures without exposing OCR inputs
                # RapidOCR wraps inference errors. Preserve failed forced placement.
                cause = exc.__cause__
                if isinstance(cause, DeviceError):
                    raise DeviceError(str(cause)) from None
                result.fail({"ocr"}, "ocr_extraction_failed")
        if "qr_code" in checks and "qr_code" not in result.errors:
            try:
                import numpy as np

                from ..ocr import QR_HAZARD_LABEL, decode_qr_codes

                qr = tuple(
                    hit.payload for hit in decode_qr_codes(np.asarray(sample.image))
                )
                if qr:
                    result.hazards.setdefault(
                        QR_HAZARD_LABEL,
                        {
                            "frame": sample.index,
                            "timestamp_s": sample.timestamp_s,
                        },
                    )
            except ImportError:
                result.fail({"qr_code"}, "qr_dependency_missing")
            except Exception:  # noqa: BLE001 - isolate decoder failures and redact raw input
                result.fail({"qr_code"}, "qr_decode_failed")
        return Frame(sample.index, sample.timestamp_s, sample.image, text, qr, alpha, sample.jpeg_options)

    def _read_visual(self, source, checks, result, options, cancelled):
        from .. import video

        if result.kind == "video" and (
            not shutil.which("ffprobe")
            or (checks - {"client_crasher"} and not shutil.which("ffmpeg"))
        ):
            result.fail(checks, "ffmpeg_or_ffprobe_missing")
            return
        need_frames = checks & _FRAMES
        sample = video.sample_video_frames(
            source,
            decode="cpu",
            max_frame_pixels=_MAX_FRAME_PIXELS,
            preserve_still_size=True,
            check_hazards="client_crasher" in checks,
            check_oversized_image="oversized_image" in checks,
            check_flashing="flashing_epilepsy" in checks,
            extract_frames=bool(need_frames),
            **options,
        )
        if "client_crasher" in checks:
            result.coverage["client_crasher"] = "ran"
        if sample.crasher.triggered:
            result.hazards[video.CRASHER_HAZARD_LABEL] = {
                "reasons": list(sample.crasher.reasons)
            }
            result.fail(checks - {"client_crasher", "oversized_image"}, "unsafe_or_malformed_media")
            return
        meta = sample.metadata
        if "oversized_image" in checks and meta.is_still:
            result.coverage["oversized_image"] = "ran"
            threshold = options.get("extract_still_above")
            result.image_output = threshold is not None and max(meta.width, meta.height) > threshold
            if video.OVERSIZED_IMAGE_HAZARD_LABEL in sample.hazards:
                result.image_output = True
                result.hazards[video.OVERSIZED_IMAGE_HAZARD_LABEL] = {
                    "width": meta.width,
                    "height": meta.height,
                    "pixels": meta.width * meta.height,
                    "max_pixels": video.MAX_DELIVERY_PIXELS,
                }
        if meta.is_animated_image:
            result.kind = "animation"
        if result.kind in ("animation", "video") and not meta.is_still:
            result.motion_metadata = meta
        result.duration_s = meta.duration_s
        if sample.flashing is not None:
            flash = sample.flashing
            result.flashing_duration_s = flash.analyzed_duration_s
            result.coverage["flashing_epilepsy"] = "ran"
            if flash.triggered:
                result.hazards[video.FLASHING_HAZARD_LABEL] = {
                    "timestamp_s": flash.worst_window_start_s,
                    "flashes_per_second": max(
                        flash.max_flashes_per_sec, flash.max_red_flashes_per_sec
                    ),
                }
            if (
                not meta.is_animated_image
                and meta.duration_s > video.DEFAULT_FLASH_SECONDS
            ):
                result.fail({"flashing_epilepsy"}, "flashing_duration_limit")
        for name in need_frames:
            result.coverage[name] = "ran"
        frames = []
        for frame in sample.frames:
            if cancelled is not None and cancelled.is_set():
                raise CancelledError
            frames.append(self._frame(frame, checks, result))
        result.frames = tuple(frames)

    def read(
        self,
        data: bytes,
        kind: str,
        checks,
        *,
        mode: str = "balanced",
        fps: float | None = None,
        min_frames: int | None = None,
        max_frames: int | None = None,
        scene_threshold=...,
        return_downscaled_image=False,
        downscale=DEFAULT_DOWNSCALE,
        cancelled=None,
    ) -> MediaResult:
        """Read a stable byte snapshot, sharing a seekable source across video consumers."""
        result = MediaResult(kind)
        checks = set(checks)
        result.coverage = dict.fromkeys(
            sorted(checks & (_VISUAL | _SOUND)), "not_applicable"
        )
        visual = checks & _VISUAL if kind in {"image", "animation", "video"} else set()
        if kind != "image":
            visual.discard("oversized_image")
        sound = checks & _SOUND if kind in {"audio", "video"} else set()
        if not visual and not sound:
            return result
        if not data:
            raise ValueError("Media must not be empty")
        options = {
            "mode": mode,
            "fps": fps,
            "min_frames": min_frames,
            "max_frames": max_frames,
            "extract_oversized_still": return_downscaled_image and "oversized_image" in visual,
        }
        if options["extract_oversized_still"]:
            # A stricter delivery budget can request a copy of an ordinary
            # still. Keep full analysis resolution and the original verdict.
            if downscale.max_image_side < DEFAULT_DOWNSCALE.max_image_side:
                options["extract_still_above"] = downscale.max_image_side
            if downscale.max_image_bytes < DEFAULT_DOWNSCALE.max_image_bytes and len(data) > downscale.max_image_bytes:
                options["extract_still_above"] = 0
        if scene_threshold is not ...:
            if scene_threshold is not None and (
                not math.isfinite(scene_threshold) or not 0 <= scene_threshold <= 1
            ):
                raise ValueError("scene_threshold must be in [0, 1] or None")
            options["scene_threshold"] = scene_threshold

        def process(source):
            if cancelled is not None and cancelled.is_set():
                raise CancelledError
            if visual:
                try:
                    self._read_visual(source, visual, result, options, cancelled)
                except (ValueError, CancelledError):
                    raise
                except ImportError:
                    result.fail(visual, "video_dependency_missing")
                except Exception:  # noqa: BLE001 - isolate decoder failures and redact raw input
                    result.fail(visual, "visual_decode_failed")
            if sound:
                if cancelled is not None and cancelled.is_set():
                    raise CancelledError
                if "hazard/client_crasher" in result.hazards:
                    result.fail(sound, "unsafe_or_malformed_media")
                    return
                try:
                    _read_audio(source, sound, result)
                except (ImportError, FileNotFoundError):
                    result.fail(sound, "audio_dependency_missing")
                except Exception:  # noqa: BLE001 - isolate decoder failures and redact raw input
                    result.fail(sound, "audio_decode_failed")

        if isinstance(data, _Spool):
            # Use the same completed file for probing, seeking and decoding.
            # Do not split a container at transport chunk boundaries.
            process(str(data.path))
        elif kind in {"image", "animation"}:
            with io.BytesIO(data) as stream:
                process(stream)
        elif kind == "audio" and data.startswith(b"RIFF") and data[8:12] == b"WAVE":
            process(data)
        else:
            # MP4 indexes can follow the media data. FFmpeg needs a seekable
            # source, shared by both consumers and removed even on failure.
            with TemporaryDirectory(prefix="notsosafety-") as directory:
                path = Path(directory) / "upload"
                path.write_bytes(data)
                process(str(path))
        return result
