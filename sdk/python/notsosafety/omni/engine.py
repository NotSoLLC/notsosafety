"""Request-local evidence. One pass through each selected input, independent of policy."""

from __future__ import annotations

import base64
import io
import math
import os
from concurrent.futures import CancelledError
from pathlib import Path

from . import files, matching
from .artifacts import threshold_table
from .checks import MEDIA, SUPPORTED
from .devices import DeviceError
from .privacy import check_secrets
from .rules import Observation, defer_temporal_gore
from .speech import GATE


def snapshot(value, limit, *, charge=None):
    if isinstance(value, files._Spool):
        if charge is not None:
            charge(len(value.header))
        return value, None
    if value is None:
        return None, None
    if isinstance(value, (str, os.PathLike)):
        path = Path(value)
        if not path.is_file():
            raise ValueError("Input must be a regular file")
        size = path.stat().st_size
        if size > limit:
            raise ValueError("File exceeds input limit")
        if charge is not None:
            charge(size)
        with path.open("rb") as stream:
            data = stream.read(size + 1)
        if len(data) != size:
            raise ValueError("File size changed while reading")
        name = path.name
    else:
        if not isinstance(value, (bytes, bytearray, memoryview, io.BytesIO)):
            raise TypeError("Expected a path, bytes, bytearray, memoryview or BytesIO")
        with value.getbuffer() if isinstance(value, io.BytesIO) else memoryview(value) as view:
            if view.nbytes > limit:
                raise ValueError("Buffer exceeds input limit")
            if charge is not None:
                charge(view.nbytes)
            data = value if isinstance(value, bytes) else view.tobytes()
        name = None
    if not data or len(data) > limit:
        raise ValueError("Empty or oversized attachment")
    return data, name


def _failure(exc):
    # Provider and decoder errors can contain paths, raw input, or private URLs.
    if isinstance(exc, ImportError):
        return "dependency_missing"
    if isinstance(exc, FileNotFoundError):
        return "artifact_unavailable"
    if isinstance(exc, OSError):
        return "artifact_or_io_error"
    if isinstance(exc, ValueError):
        return "unsupported_input_or_model"
    return "inference_failed"


class Evidence:
    def __init__(self, client, enabled):
        self.client = client
        self.enabled = enabled
        self.cancelled = None
        self.observations = []
        self.frames = ()
        self.motion_metadata = None
        self.image_output = False
        self.precomputed_vision = None
        self.temporal_evidence = None
        self.decode_backend = "cpu"
        self.hazards = {}
        self.hits = []
        self.media = {"kind": "text"}
        self.streams = []
        self.document_pixels = 0
        self.coverage = {}
        self.used = set()
        self.visual = []
        self.routes = {}
        self.pcm = None
        self.neural = False
        self.neural_spans = None
        for name in sorted(SUPPORTED | {"whisper", "fusion", "censor"}):
            if name == "image_matching" and name not in client.checks.enabled:
                continue
            if name in enabled:
                entry = {"status": "not_applicable"}
            else:
                reason = "request_disabled" if name in client.checks.enabled else "not_selected"
                entry = {"status": "disabled", "reason": reason}
            if name in {"malware", "file_safety"}:
                entry["verdict"] = "unscanned"
            self.coverage[name] = entry

    @property
    def stopped(self):
        return self.cancelled is not None and self.cancelled.is_set()

    def record_routes(self, report):
        for stage, row in report.items():
            previous = self.routes.get(stage)
            if previous is None or previous == row:
                self.routes[stage] = row
                continue
            routes = []
            for record in (previous, row):
                for route in record.get("routes", [record]):
                    candidate = {key: value for key, value in route.items() if key != "requested"}
                    if candidate not in routes:
                        routes.append(candidate)
            self.routes[stage] = {"requested": row["requested"], "device": "mixed", "routes": routes}

    def fail(self, name, reason):
        self.coverage[name].update(status="error", reason=reason)

    def collect(self, data, text, filename, mime_type, sampling):
        if text is not None and self.enabled & {"text", "links", "secrets", "impersonation"}:
            self.streams.append({"source": "prompt", "text": text})
        if data is not None:
            spool = isinstance(data, files._Spool)
            header = data.header if spool else data
            kind = files.detect_type(header)
            stream = kind.partition("/")[0]
            category = stream if stream in ("image", "video", "audio") else "file"
            self.media = {"kind": category, "mime_type": kind}
            if "malware" in self.enabled and not self.stopped:
                self.coverage["malware"], hits = files.scan_malware(data, self.client.malware_provider)
                self.hits.extend(hits)
                if hits or self.coverage["malware"]["status"] == "error":
                    # Keep unsafe or unchecked bytes away from decoders and image providers.
                    for name in self.enabled & (MEDIA | {"documents", "file_safety"}):
                        self.coverage[name].update(status="stopped", reason="malware" if hits else "malware_incomplete")
                    return
            if spool and category == "file":
                for check in self.enabled & {"documents", "file_safety"}:
                    self.fail(check, "container_exceeds_inspection_limit")
                return
            extract = category == "file" and "documents" in self.enabled and kind != files._EXECUTABLE
            if "file_safety" in self.enabled or extract:
                parts = [] if extract else None
                inspection, hits = files.inspect_file(
                    header, filename, mime_type, limits=self.client.file_limits, parts=parts
                )
                if "file_safety" in self.enabled:
                    self.coverage["file_safety"] = inspection
                    self.hits.extend(hits)
                if extract:
                    self._documents(parts, inspection)
            if category != "file" and self.enabled & MEDIA and not self.stopped:
                self._read(data, category, sampling)
        self.routes = self.client.devices.report()

    def _documents(self, parts, inspection):
        summary = self.coverage["documents"] = {"status": "ran", "texts": 0, "images": 0, "images_checked": 0}
        if inspection["status"] == "error":
            self.fail("documents", inspection["reason"])
        for index, part in enumerate(parts):
            if self.stopped:
                break
            where = {k: v for k, v in part.items() if v is not None and k in ("entry", "page", "image")}
            where["part"] = index
            if "text" in part:
                summary["texts"] += 1
                self.streams.append(dict(source=part["source"], text=part["text"], **where))
                continue
            summary["images"] += 1
            checks = self.enabled & {"vision", "image_matching", "ocr", "qr_code", "client_crasher"}
            if not checks:
                continue
            try:
                from PIL import Image

                payload = base64.b64decode(part["data"], validate=True)
                with Image.open(io.BytesIO(payload)) as image:
                    self.document_pixels += image.width * image.height
                    if self.document_pixels > self.client.file_limits.max_document_pixels:
                        self.fail("documents", "max_document_pixels")
                        continue
                    if getattr(image, "is_animated", False):
                        self.fail("documents", "embedded_animation")
                        continue
                result = self.client.media.read(payload, "image", checks, cancelled=self.cancelled)
            except (DeviceError, CancelledError):
                raise
            except Exception:  # noqa: BLE001 - normalize private image decoder errors
                self.fail("documents", "embedded_image_unavailable")
                continue
            for name, status in result.coverage.items():
                if status == "error":
                    self.fail(name, result.errors[name])
                    self.fail("documents", "embedded_image_failed")
                elif status == "ran" and self.coverage[name]["status"] != "error":
                    self.coverage[name]["status"] = "ran"
            for label in result.hazards:
                self.hazards.setdefault(label, where)
                if label != "hazard/qr_code":
                    self.hits.append(dict(label=label, source="document_image", action="block", **where))
            if "image_matching" in checks and not result.frames:
                self.fail("image_matching", "no_frames")
            for frame in result.frames:
                if "image_matching" in checks:
                    matching.check(self, frame.image, "document_image", where)
                summary["images_checked"] += 1
                if "vision" in checks:
                    self.visual.append((frame.image, "document_image", where))
                    self.coverage["vision"].update(selected=len(self.visual), scored=0)
                if frame.ocr_text:
                    self.used.add("ocr")
                    self.streams.append(dict(source="document_ocr", text=frame.ocr_text, **where))
                if self.enabled & {"qr_text", "links", "impersonation", "secrets"}:
                    self.streams.extend(dict(source="document_qr", text=x, **where)
                                        for x in frame.qr_payloads if x)

    def check_security(self):
        if not self.streams:
            return
        if "secrets" in self.enabled:
            self.coverage["secrets"], hits = check_secrets(self.streams)
            self.hits.extend(hits)
        if self.enabled & {"links", "impersonation"}:
            provider = self.client.link_provider if "links" in self.enabled else None
            from .reputation import ReputationDatabase

            # Some token formats resemble bare domains. Do not forward them, even
            # when a hostname service is explicitly enabled.
            if provider is not None and not isinstance(provider, (dict, ReputationDatabase)):
                # Disabling reported findings must never disable the check before disclosure.
                guard = self.coverage["secrets"]
                if "secrets" not in self.enabled:
                    guard, _ = check_secrets(self.streams)
                if guard.get("matches") or guard["status"] == "error":
                    self.fail("links", "sensitive_input")
                    provider = None
            coverage, hits = files.check_destinations(self.streams, provider, "impersonation" in self.enabled)
            self.coverage.update(coverage)
            self.hits.extend(hits)

    def _read(self, data, kind, sampling):
        requested = self.enabled & MEDIA
        try:
            if self.cancelled is not None:
                sampling = dict(sampling, cancelled=self.cancelled)
            backend = getattr(self.client, "vision_backend", None)
            if backend is not None and (requested & {"vision", "flashing_epilepsy"}):
                sampling = dict(sampling, vision_backend=backend)
            result = self.client.media.read(data, kind, requested, **sampling)
        except DeviceError:
            raise
        except (ImportError, OSError, ValueError) as exc:
            for name in requested:
                self.fail(name, _failure(exc) if not isinstance(exc, ValueError) else "invalid_media")
            return
        self.media.update(kind=result.kind, duration_s=result.duration_s)
        self.frames = result.frames
        self.motion_metadata = result.motion_metadata
        self.precomputed_vision = result.precomputed_vision
        self.temporal_evidence = result.temporal_evidence
        self.decode_backend = result.decode_backend
        if result.kind == "animation" and self.motion_metadata is not None:
            self.media["frame_count"] = self.motion_metadata.frame_count
        self.image_output = result.image_output
        self.hazards = result.hazards
        for name, status in result.coverage.items():
            self.coverage[name]["status"] = status
            if status == "error":
                self.fail(name, result.errors[name])
            elif name not in {"vision", "image_matching", "ocr", "audio_events", "whisper"} and status == "ran":
                self.coverage[name]["detected"] = "hazard/" + name in result.hazards
        for label, details in result.hazards.items():
            name = label.split("/")[-1]
            self.coverage[name].update(details)
            if name != "qr_code":
                self.hits.append(dict(label=label, source=name, action="block", **details))
        if result.flashing_duration_s:
            self.coverage["flashing_epilepsy"]["analyzed_duration_s"] = result.flashing_duration_s
        if self.coverage.get("flashing_epilepsy", {}).get("status") == "ran":
            self.coverage["flashing_epilepsy"]["flashes_per_second"] = result.flashing_hz
        if result.pcm is not None:
            self.media["has_audio"] = True
            for name in self.enabled & {"audio_events", "audio_jumpscare", "whisper"}:
                self.coverage[name]["analyzed_duration_s"] = result.audio_duration_s
            if self.enabled & {"audio_events", "whisper"}:
                self.pcm = result.pcm
        elif (
            kind == "video"
            and (audio := requested & {"audio_jumpscare", "audio_events", "whisper"})
            and all(result.coverage[k] == "not_applicable" for k in audio)
        ):
            self.media["has_audio"] = False
        self._frames(result)

    def accept_audio(self, windows):
        if "audio_events" in self.enabled:
            if not windows and self.coverage["audio_events"]["status"] != "error":
                self.fail("audio_events", "empty_audio_windows")
            for start, end, scores in windows:
                self.used.add("audio")
                self.observations.append(Observation("audio", scores, {"start_s": start, "end_s": end}))
        if "whisper" not in self.enabled:
            return
        coverage = self.coverage["whisper"]
        if not self.client.checks.whisper_always:
            if not windows or self.coverage["audio_events"]["status"] == "error":
                self.fail("whisper", "speech_gate_failed")
                return
            score = max(scores["audio/speech/present"] for _, _, scores in windows)
            coverage.update(score=score, threshold=GATE)
            if score < GATE:
                coverage.update(status="gated", reason="speech_below_threshold")
                return
        try:
            segments = self.client.speech.streams(self.pcm)
            # Keep the prompt first and transcript segments ahead of all frame text.
            index = int(bool(self.streams and self.streams[0]["source"] == "prompt"))
            self.streams[index:index] = segments
            coverage.update(status="ran", segments=len(segments))
        except Exception as exc:  # noqa: BLE001
            self.fail("whisper", _failure(exc))

    def _frames(self, result):
        still = result.kind == "image"
        if ("image_matching" in self.enabled and result.kind in ("image", "animation", "video")
                and not self.frames):
            self.fail("image_matching", "no_frames")
        for frame in self.frames:
            where = {} if still else {"frame": frame.index, "timestamp_s": frame.timestamp_s}
            if "image_matching" in self.enabled:
                matching.check(self, frame.image, "image" if still else "video_frame", where)
            if "vision" in self.enabled and self.coverage["vision"]["status"] != "error":
                self.visual.append((frame.image, "image" if still else "video_frame", where))
            if frame.ocr_text:
                self.streams.append(
                    dict(source="image_ocr" if still else "video_ocr", text=frame.ocr_text, **where)
                )
            if self.enabled & {"qr_text", "links", "impersonation", "secrets"}:
                self.streams.extend(dict(source="image_qr", text=x, **where) for x in frame.qr_payloads if x)
        if self.coverage["vision"]["status"] == "ran" and not self.visual:
            self.fail("vision", "no_frames")
        if "vision" in self.enabled and self.frames:
            self.coverage["vision"].update(selected=len(self.frames), scored=0)
            if self.decode_backend != "cpu":
                self.coverage["vision"]["decode_backend"] = self.decode_backend
        if self.coverage["ocr"]["status"] == "ran":
            self.used.add("ocr")
            self.coverage["ocr"].update(
                frames_checked=len(self.frames),
                streams=sum(s["source"].endswith("_ocr") for s in self.streams),
            )
        if "qr_text" in self.enabled and self.coverage["qr_code"]["status"] == "error":
            self.fail("qr_text", "qr_decode_failed")

    def rows(self, stage):
        if stage == "vision":
            for image, source, position in self.visual:
                if self.stopped:
                    break
                yield self, image, source, position
        else:
            for stream in self.streams:
                if self.stopped:
                    break
                source = stream["source"]
                if source == "prompt" and ("text" not in self.enabled or self.neural):
                    continue
                if source in {"image_qr", "document_qr"} and "qr_text" not in self.enabled:
                    continue
                position = {k: v for k, v in stream.items() if k not in {"source", "text"}}
                if source in {"document_text", "document_link"}:
                    if "text" in self.enabled:
                        text = stream["text"]
                        for start in range(0, len(text), 896):
                            value = text[start:start + 1024]
                            if value.strip():
                                yield self, value, source, dict(position, offset=start)
                            if start + 1024 >= len(text):
                                break
                    continue
                yield self, stream["text"], source, position

    def accept(self, stage, value, source, position, scores):
        self.used.add(stage)
        if stage == "vision":
            self.observations.append(Observation(source, scores, position))
            self.coverage[stage]["scored"] += 1
        else:
            self.observations.append(Observation.message(source, value, scores, position))
            entry = self.coverage[stage]
            if entry["status"] != "error":
                labels = set(entry.get("sources", ()))
                labels.add(source)
                self.coverage[stage] = {"status": "ran", "sources": sorted(labels)}
            if source in {"image_qr", "document_qr"} and self.coverage["qr_text"]["status"] != "error":
                entry = self.coverage["qr_text"]
                entry.update(status="ran", streams=entry.get("streams", 0) + 1)


def _audio_many(client, entries):
    owners = [e for e in entries if e.pcm is not None and "audio_events" in e.enabled and not e.stopped]
    results = {e: [] for e in owners}
    if len(owners) > 1:
        try:
            from .audio_batch import audio_batch

            audio_batch(client, owners, results)
        except DeviceError:
            raise
        except Exception:  # noqa: BLE001 - isolate a single unsupported row or shape
            results = {e: [] for e in owners}
            for owner in owners:
                results[owner] = _audio_one(client, owner)
    elif owners:
        results[owners[0]] = _audio_one(client, owners[0])
    for entry in entries:
        if entry.stopped:
            entry.pcm = None
            continue
        if entry.pcm is not None:
            entry.accept_audio(results.get(entry, []))
            entry.pcm = None
        if not entry.stopped:
            entry.check_security()


def _audio_one(client, owner):
    if owner.stopped:
        return []
    client.devices.begin()
    try:
        if owner.cancelled is not None and len(owner.pcm) > 60 * 16000:
            from .audio_batch import audio_batch

            results = {owner: []}
            audio_batch(client, [owner], results)
            return results[owner]
        outputs = client.models.audio(owner.pcm)
        owner.record_routes(client.devices.report())
        return outputs
    except DeviceError:
        raise
    except Exception as exc:  # noqa: BLE001
        owner.fail("audio_events", _failure(exc))
        return []


def _split_prompt_windows(text, width=1024, step=896):
    chunks = []
    n = len(text)
    start = 0
    while start < n:
        end = min(n, start + width)
        if end < n:
            lo = start + width // 2
            cut = max(text.rfind("\n", lo, end), text.rfind(". ", lo, end), text.rfind(" ", lo, end))
            if cut > lo:
                end = cut + (2 if text[cut:cut + 2] == ". " else 1)
        piece = text[start:end]
        if piece.strip():
            chunks.append((start, piece))
        if end >= n:
            break
        nxt = max(start + 1, end - (width - step))
        start = nxt
    return chunks


def _score_prompt(client, entry):
    for stream in entry.streams:
        if stream["source"] != "prompt":
            continue
        client.devices.begin()
        try:
            text = stream["text"]
            scores, entry.neural_spans = client.models.text_spans(text)
            if len(text) > 1024 and (hasattr(client.models, "text_batch") or hasattr(client.models, "text")):
                wins = _split_prompt_windows(text)
                if len(wins) > 1:
                    if hasattr(client.models, "text_batch"):
                        win_scores = client.models.text_batch([w for _, w in wins])
                    else:
                        win_scores = [client.models.text(w) for _, w in wins]
                    entry.record_routes(client.devices.report())
                    for (off, w_txt), w_sc in zip(wins, win_scores, strict=True):
                        entry.accept("text", w_txt, "prompt", {"offset": off}, w_sc)
                    break
            entry.record_routes(client.devices.report())
            entry.accept("text", text, "prompt", {}, scores)
        except DeviceError:
            raise
        except Exception as exc:  # noqa: BLE001
            entry.fail("text", _failure(exc))
        break


def _validate_vision_scores(backend, outputs):
    expected = threshold_table({"vision": backend.size}).keys()
    for scores in outputs:
        if scores.keys() != expected or not all(
            type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1 for x in scores.values()
        ):
            raise ValueError("Incompatible vision scores")


def _record_backend_route(owner, backend):
    owner.record_routes({
        "vision": {
            "requested": backend.device,
            "device": backend.device,
            "precision": backend.precision,
            "provider": getattr(backend, "provider", "external"),
        }
    })


def _apply_temporal(owner, backend, evidence):
    if not isinstance(evidence, dict):
        return
    policy = evidence.get("policy")
    scores = evidence.get("scores")
    if scores is None:
        owner.coverage["vision"]["temporal"] = {"policy": policy, "status": "skipped_early_stop"}
        return
    _validate_vision_scores(backend, [scores])
    owner.used.add("vision")
    owner.observations.append(Observation("video_frame", scores, {"temporal": True}))
    owner.coverage["vision"]["temporal"] = {"policy": policy, "status": "ran"}


def _consume_precomputed_vision(client, entries):
    backend = getattr(client, "vision_backend", None)
    if backend is None:
        return
    for entry in entries:
        if entry.stopped or not entry.visual:
            continue
        if entry.precomputed_vision is not None and len(entry.precomputed_vision) == len(entry.visual):
            try:
                _validate_vision_scores(backend, entry.precomputed_vision)
            except Exception as exc:  # noqa: BLE001
                entry.fail("vision", _failure(exc))
                entry.visual.clear()
                continue
            for (_, source, position), scores in zip(entry.visual, entry.precomputed_vision, strict=True):
                _record_backend_route(entry, backend)
                entry.accept("vision", None, source, position, scores)
            if entry.temporal_evidence is not None:
                try:
                    _apply_temporal(entry, backend, entry.temporal_evidence)
                except Exception as exc:  # noqa: BLE001
                    entry.fail("vision", _failure(exc))
            entry.visual.clear()
            continue
        if (
            entry.media.get("kind") == "animation"
            and len(entry.visual) >= 2
            and len(entry.visual) == len(entry.frames)
            and callable(getattr(backend, "score_animation_images", None))
        ):
            try:
                outcome = backend.score_animation_images(
                    [row[0] for row in entry.visual],
                    [frame.timestamp_s for frame in entry.frames],
                )
            except DeviceError:
                raise
            except Exception as exc:  # noqa: BLE001
                entry.fail("vision", _failure(exc))
                entry.visual.clear()
                continue
            if outcome is not None:
                outputs, evidence = outcome
                try:
                    if len(outputs) != len(entry.visual):
                        raise ValueError("Invalid animation batch length")
                    _validate_vision_scores(backend, outputs)
                except Exception as exc:  # noqa: BLE001
                    entry.fail("vision", _failure(exc))
                    entry.visual.clear()
                    continue
                for (_, source, position), scores in zip(entry.visual, outputs, strict=True):
                    _record_backend_route(entry, backend)
                    entry.accept("vision", None, source, position, scores)
                if evidence is not None:
                    try:
                        _apply_temporal(entry, backend, evidence)
                    except Exception as exc:  # noqa: BLE001
                        entry.fail("vision", _failure(exc))
                entry.visual.clear()


def _score(client, rows, stage):
    """Isolate a bad row without discarding successful items in the same call."""
    rows = [row for row in rows if not row[0].stopped]
    if not rows:
        return
    client.devices.begin()
    backend = getattr(client, "vision_backend", None) if stage == "vision" else None
    try:
        if backend is not None:
            outputs = backend.vision_batch([row[1] for row in rows])
            _validate_vision_scores(backend, outputs)
        elif len(rows) == 1:
            outputs = [getattr(client.models, stage)(rows[0][1])]
        else:
            outputs = getattr(client.models, stage + "_batch")([row[1] for row in rows])
        if len(outputs) != len(rows):
            raise ValueError("Invalid model batch length")
    except DeviceError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalize backend errors at the input boundary
        if backend is None and len(rows) > 1 and not isinstance(exc, (ImportError, OSError)):
            split = len(rows) // 2
            _score(client, rows[:split], stage)
            _score(client, rows[split:], stage)
            return
        for owner, _, source, _ in rows:
            owner.fail(stage, _failure(exc))
            if source in {"image_qr", "document_qr"}:
                owner.fail("qr_text", "text_scoring_failed")
        return
    for i, ((owner, value, source, position), scores) in enumerate(zip(rows, outputs, strict=True)):
        if backend is None:
            owner.record_routes(client.devices.report(i))
        else:
            _record_backend_route(owner, backend)
        owner.accept(stage, value, source, position, scores)


def score_many(client, entries, *, vision_tiles, stop_rule=None):
    from itertools import islice

    _audio_many(client, entries)
    _consume_precomputed_vision(client, entries)
    backend = getattr(client, "vision_backend", None)
    has_temporal = backend is not None and getattr(backend, "video_head", None) is not None
    for stage, limit in (("vision", vision_tiles), ("text", 32)):
        if stage == "text":
            for entry in entries:
                if entry.neural and not entry.stopped:
                    _score_prompt(client, entry)
        early = stop_rule is not None and stage == "vision"
        rows = (row for entry in entries for row in entry.rows(stage))
        while chunk := list(islice(rows, 1 if early else limit)):
            _score(client, chunk, stage)
            if early and not entries[0].stopped:
                owner = entries[0]
                progress = owner.coverage["vision"]
                if progress["status"] == "error":
                    break
                observation = owner.observations[-1]
                hits = list(stop_rule.evaluate([observation], observation.scores))
                if (
                    progress["scored"] < progress["selected"]
                    and any(hit["action"] == "block" for hit in hits)
                    and not (
                        has_temporal
                        and observation.source == "video_frame"
                        and defer_temporal_gore(hits, observation.scores)
                    )
                ):
                    progress.update(status="stopped", reason="block", **observation.position)
                    break
    for entry in entries:
        entry.streams.clear()
        entry.visual.clear()
