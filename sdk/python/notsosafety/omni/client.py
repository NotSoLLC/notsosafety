"""Local Python scanner with synchronous and asynchronous entry points."""

from __future__ import annotations

import asyncio
import math
import time
import warnings
from collections.abc import Mapping
from concurrent.futures import CancelledError, Future
from contextvars import copy_context
from copy import deepcopy
from dataclasses import dataclass, field, replace
from io import BytesIO
from threading import Event

from . import antivirus, matching
from .artifacts import MANIFEST, Artifacts, resolve_sizes
from .batching import Batching, Collector, ScanLane
from .checks import Checks, families
from .devices import DeviceError
from .downscale import DEFAULT_DOWNSCALE, VIDEO_EXTENSIONS, DownscaleSettings
from .engine import Evidence, score_many, snapshot
from .files import ClamAV, FileLimits
from .masking import Masking
from .media import Media
from .models import Models
from .reputation import ReputationDatabase, database_path
from .result import (
    Record,
    ScanResult,
    assemble,
    attach_frames,
    can_return_downscaled_image,
    can_return_downscaled_video,
    encode_downscaled_image,
)
from .rules import Policy, Rules
from .speech import GATE, WHISPER, Speech


@dataclass(frozen=True)
class ScanInput:
    value: object = field(default=None, repr=False)
    text: str | None = field(default=None, repr=False)
    policy: str | Policy | None = None
    thresholds: Mapping | None = None
    filename: str | None = field(default=None, repr=False)
    mime_type: str | None = None
    disable: tuple[str, ...] = ()


@dataclass(repr=False)
class _Request:
    data: bytes | None
    text: str | None
    filename: str | None
    mime_type: str | None
    enabled: frozenset
    rules: list
    sampling: dict
    masking: Masking
    return_frames: bool
    return_downscaled_image: bool
    return_downscaled_video: bool
    downscale: DownscaleSettings
    stop: bool
    frame_limits: tuple
    start: float
    ready: float
    cancelled: Event | None = None
    dispatch_wait: float = 0.0


_UNSET = object()


class Scanner:
    """One reusable local scanner. Models are provisioned on first use."""

    def __init__(
        self,
        *,
        bundle="small",
        vision=None,
        vision_backend=None,
        text=None,
        audio_events=None,
        device="auto",
        device_profile=None,
        coreml_specialize=False,
        coreml_cache_dir=None,
        checks: Checks | None = None,
        policy="standard",
        thresholds=None,
        cache_dir=None,
        local_files_only=False,
        network="local",
        threads=2,
        link_provider=None,
        malware_provider=_UNSET,
        image_matchers=None,
        file_limits=None,
        return_downscaled_media=False,
        downscale=None,
        transcriber=None,
        whisper_device="cpu",
        batching: Batching | None = None,
        censor_dir=None,
        censor=False,
        censor_words=(),
        censor_patterns=(),
        censor_style="mask",
        censor_character="*",
        contact_rules=(),
        rescan_censored=False,
    ):
        self.checks = Checks() if checks is None else checks
        if not isinstance(self.checks, Checks):
            raise TypeError("checks must be a Checks instance")
        if network not in ("offline", "local", "connected"):
            raise ValueError("network must be offline, local or connected")
        if type(local_files_only) is not bool:
            raise TypeError("local_files_only must be a boolean")
        if local_files_only and network == "connected":
            raise ValueError("local_files_only conflicts with connected mode")
        self.network = "offline" if local_files_only else network
        local_files_only = self.network == "offline"
        if "links" in self.checks.enabled and (
            link_provider is None or (isinstance(link_provider, str) and link_provider == "local")
        ):
            link_provider = ReputationDatabase(database_path(cache_dir))
        self.image_matchers = matching.configure(image_matchers, self.checks.enabled, self.network)
        self.file_limits = file_limits if file_limits is not None else FileLimits()
        if not isinstance(self.file_limits, FileLimits):
            raise TypeError("file_limits must be FileLimits")
        if malware_provider is _UNSET:
            malware_provider = None
            if "malware" in self.checks.enabled:
                warnings.warn(
                    "Implicit ClamAV selection is deprecated. Supply malware_provider=ClamAV() "
                    "or choose another antivirus provider.", DeprecationWarning, stacklevel=2,
                )
                malware_provider = ClamAV(max_bytes=self.file_limits.max_input_bytes)
        elif malware_provider is None and "malware" in self.checks.enabled:
            raise ValueError("Select a malware_provider or disable the malware check")
        # A user callback can perform arbitrary I/O. Require explicit permission even
        # for an adapter the operator expects to be local.
        if self.network != "connected" and (
            (link_provider is not None and type(link_provider) not in (dict, ReputationDatabase))
            or (malware_provider is not None and type(malware_provider) not in (ClamAV, antivirus.AntivirusSocket))
            or transcriber is not None
        ):
            raise ValueError("Custom providers require network='connected'")
        if link_provider is not None:
            if "links" not in self.checks.enabled:
                raise ValueError("link_provider requires links=True")
            if not isinstance(link_provider, Mapping) and not callable(
                getattr(link_provider, "lookup", link_provider)
            ):
                raise TypeError("Expected a hostname mapping or lookup adapter")
        if malware_provider is not None:
            if "malware" not in self.checks.enabled:
                raise ValueError("malware_provider requires malware=True")
            if not antivirus.streaming(malware_provider) and not callable(getattr(malware_provider, "scan", malware_provider)):
                raise TypeError("Expected a malware scan adapter")
        if type(threads) is not int or threads < 1:
            raise ValueError("threads must be a positive integer")
        from .devices import Devices

        if batching is not None and not isinstance(batching, Batching):
            raise TypeError("batching must be Batching")
        self.batching = batching or Batching(max_wait_ms=0)
        self._collector = Collector(self.batching)
        self.bundle = bundle
        self.sizes = resolve_sizes(bundle, vision=vision, text=text, audio_events=audio_events)
        # An operator-supplied inference engine may already own the GPU and the
        # weights. Never load a second vision graph or silently fall back to CPU.
        self.vision_backend = vision_backend
        if vision_backend is not None and vision_backend.size != self.sizes["vision"]:
            raise ValueError("Vision backend must match the selected threshold table")
        self.devices = Devices(
            device,
            families(self.checks.enabled),
            profile=device_profile,
            threads=threads,
            sizes=self.sizes,
            coreml_specialize=coreml_specialize,
            coreml_cache_dir=coreml_cache_dir,
            text_masking=censor_dir is not None,
        )
        self.device = self.devices.requested
        self.link_provider = dict(link_provider) if isinstance(link_provider, Mapping) else link_provider
        self.malware_provider = malware_provider
        if type(return_downscaled_media) is not bool:
            raise TypeError("return_downscaled_media must be a boolean")
        self.return_downscaled_media = return_downscaled_media
        self.downscale = DEFAULT_DOWNSCALE.override(downscale)
        self._policy = policy
        self._base = Rules(policy, client=thresholds, sizes=self.sizes)
        self._artifacts = Artifacts(cache_dir, local_files_only, sizes=self.sizes, devices=self.devices)
        self._censor = None
        if censor_dir is not None:
            if "text" not in self.checks.enabled:
                raise ValueError("censor_dir requires text")
            from .model_censor import CensorPack

            self._censor = CensorPack(censor_dir, self._artifacts.models["text"])
        self._masking = Masking(
            censor=censor,
            available_neural_kinds=self._censor.kinds if self._censor else frozenset(),
            censor_words=censor_words,
            censor_patterns=censor_patterns,
            censor_style=censor_style,
            censor_character=censor_character,
            contact_rules=contact_rules,
            rescan_censored=rescan_censored,
        )
        if self._masking.selected and "text" not in self.checks.enabled:
            raise ValueError("Masking requires text")
        if transcriber is not None and "whisper" not in self.checks.enabled:
            raise ValueError("transcriber requires whisper=True or whisper='always'")
        self.speech = Speech(
            transcriber,
            cache_dir=self._artifacts.root,
            offline=local_files_only,
            device=whisper_device,
            threads=threads,
        )
        self.models = Models(
            self._artifacts.resolve,
            threads=threads,
            sizes=self.sizes,
            devices=self.devices,
            censor_pack=self._censor,
        )
        self.media = Media(threads=threads, devices=self.devices)
        self._lock = ScanLane()
        self._prompts = ScanLane()
        self._closed = False

    @classmethod
    def from_pretrained(cls, model="small", **options) -> Scanner:
        return cls(bundle=model, **options)

    @classmethod
    def remote(cls, *, base_url, **options):
        from .remote import RemoteScanner

        return RemoteScanner(base_url=base_url, **options)

    def _model_info(self, names):
        info = {}
        for name in names:
            if name == "vision" and self.vision_backend is not None:
                backend = self.vision_backend
                info[name] = dict(revision=backend.revision, precision=backend.precision, size=backend.size)
            elif name == "ocr":
                info[name] = {"revision": "rapidocr-3.10.1"}
            else:
                spec = self._artifacts.models[name]
                stage = "audio_events" if name == "audio" else name
                info[stage] = {
                    "revision": spec["revision"],
                    "precision": spec["precision"],
                    "size": spec["size"],
                }
                if self.devices.choice(name) == "auto" and spec["precision"] == "fp16":
                    cpu = MANIFEST["models"][f"{name}-{spec['size']}"]
                    if cpu["precision"] != spec["precision"]:
                        info[stage]["fallback_precision"] = cpu["precision"]
        return info

    def _open(self):
        if self._closed:
            raise RuntimeError("Scanner is closed")

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._collector.close()
        with self._lock, self._prompts:
            if not self._closed:
                self._closed = True
                self.models.close()
                if self.vision_backend is not None:
                    self.vision_backend.close()
                self.media.close()
                self.speech.close()

    def _rules(self, policy=None, thresholds=None):
        if policy is None:
            return (
                self._base
                if thresholds is None
                else Rules(self._policy, self._base.client, thresholds, sizes=self.sizes)
            )
        return Rules(policy, request=thresholds, sizes=self.sizes)

    def _settings(self, enabled):
        selected = families(enabled)
        plan = self.devices.plan(selected)
        if "vision" in selected and self.vision_backend is not None:
            device = self.vision_backend.device
            plan["vision"] = {"requested": device, "eligible": [device], "provider": getattr(self.vision_backend, "provider", "external")}
        return {
            "bundle": self.bundle,
            "bundle_version": MANIFEST["version"],
            "network": self.network,
            "models": {
                ("audio_events" if n == "audio" else n): self.sizes[n] for n in selected if n != "ocr"
            },
            "device": self.device if isinstance(self.device, str) else "mixed",
            "whisper": {
                "enabled": "whisper" in enabled,
                "speech_gate": None if self.checks.whisper_always else GATE,
                "provider": "adapter" if self.speech.adapter is not None else "local",
                "revision": WHISPER["revision"] if self.speech.adapter is None else None,
                "device": self.speech.device if self.speech.adapter is None else None,
            },
            "devices": plan,
            "decoder": "cpu",
            "requested_device": deepcopy(self.device),
            **({"censor_model": self._censor.describe()} if self._censor and "text" in enabled else {}),
            "checks": sorted(enabled),
            **({"image_matchers": sorted(self.image_matchers)} if "image_matching" in enabled else {}),
            "censor": sorted(self._masking.selected) if "text" in enabled else [],
            "local_files_only": self._artifacts.offline,
        }

    def plan(self, *, kind=None, has_audio=None, policy=None, thresholds=None, disable=()):
        """Describe selected checks, dependencies and thresholds without opening any model."""
        self._open()
        rules = self._rules(policy, thresholds)
        enabled = self.checks.resolve(disable)
        if kind is not None:
            if kind not in {"text", "image", "animation", "video", "audio", "file"}:
                raise ValueError("Unknown media kind")
            if kind == "text":
                enabled &= {"text", "links", "secrets", "impersonation"}
            if kind != "file":
                enabled -= {"documents"}
            if kind not in {"image", "video", "animation"} and "documents" not in enabled:
                enabled -= {"vision", "image_matching", "ocr", "qr_code", "qr_text", "client_crasher"}
            if kind != "image":
                enabled -= {"oversized_image"}
            if kind not in {"video", "animation"}:
                enabled -= {"flashing_epilepsy"}
            if kind not in {"audio", "video"} or has_audio is False:
                enabled -= {"audio_events", "audio_jumpscare", "whisper"}
        return {
            **self._settings(enabled),
            "return_downscaled_media": self.return_downscaled_media,
            "downscale": vars(self.downscale).copy(),
            **rules.describe(),
            "artifacts": self._model_info(families(enabled)),
            "actions": {key: rules.action(key) for key in sorted(rules.adjustable)},
            "thresholds": rules.describe_thresholds(),
        }

    def readiness(self):
        """Check local service availability without sending user data or provisioning models."""
        import sqlite3

        checks = {}
        if self.vision_backend is not None and "vision" in self.checks.enabled:
            checks["vision"] = {"ready": self.vision_backend.ready()}
        if isinstance(self.link_provider, ReputationDatabase):
            try:
                checks["links"] = {"ready": self.link_provider.status()["ready"]}
            except (sqlite3.Error, OSError):
                checks["links"] = {"ready": False, "reason": "database_unavailable"}
        if type(self.malware_provider) is ClamAV:
            checks["malware"] = self.malware_provider.readiness()
        elif self.malware_provider is not None:
            health = antivirus.readiness(self.malware_provider)
            if health is not None:
                checks["malware"] = health
        return {"ready": all(row["ready"] for row in checks.values()), "checks": checks}

    def prefetch(self):
        """Verify selected artifacts or download missing ones. No sessions are created."""
        with self._lock:
            self._open()
            selected = families(self.checks.enabled)
            for key in selected:
                if key == "vision" and self.vision_backend is not None:
                    continue
                if key == "ocr":
                    self.media.prefetch()
                else:
                    self._artifacts.resolve(key)
            if self._censor is not None:
                self._censor.verify()
            if "whisper" in self.checks.enabled:
                self.speech.prefetch()
            return self._model_info(selected)

    def warmup(self):
        with self._lock:
            info = self.prefetch()
            for key in families(self.checks.enabled):
                if key == "vision" and self.vision_backend is not None:
                    if not self.vision_backend.ready():
                        raise DeviceError("Vision backend unavailable")
                elif key == "ocr":
                    self.media.warmup()
                else:
                    self.models.warmup(key)
            return info

    def scan(
        self, value=None, *, text=None, policy=None, thresholds=None, _cancelled=None, **options
    ) -> ScanResult:
        rule = self._rules(policy, thresholds)
        return self._single(value, text, rule, options, _cancelled)

    def _single(self, value, text, rule, options, cancelled=None, ticket=None):
        with ticket or self._collector.reserve(1) as slot:
            job = self._prepare(value, text, [rule], slot, cancelled, **options)
            if self.batching.max_wait_ms and not job.stop:
                results = self._collector.submit(job, self._execute, cancelled)
            else:
                results = self._execute([job])[0]
            if results is None:
                raise CancelledError
            return results[rule.name]

    def scan_policies(
        self, value=None, *, policies, text=None, _cancelled=None, **options
    ) -> dict[str, ScanResult]:
        with self._collector.reserve(1) as slot:
            return self._policies(value, slot, _cancelled, policies=policies, text=text, **options)

    def _policies(self, value, slot, cancelled, *, policies, text=None, **options):
        if isinstance(policies, str):
            raise TypeError("Pass a list of policies")
        rules = [self._rules(p) for p in policies]
        if not 1 <= len(rules) <= 16 or len({r.name for r in rules}) != len(rules):
            raise ValueError("Provide 1 to 16 policies with unique names")
        if options.get("stop_on_flag"):
            raise ValueError("Policy comparisons require complete scoring")
        job = self._prepare(value, text, rules, slot, cancelled, **options)
        result = self._execute([job])[0]
        if result is None:
            raise CancelledError
        return result

    def scan_batch(self, inputs, *, policy=None, _cancelled=None) -> list[ScanResult]:
        """Validate all rows, then batch compatible inputs in their original order."""
        entries = _batch_entries(inputs)
        with self._collector.reserve(len(entries)) as slot:
            return self._batch(entries, slot, _cancelled, policy=policy)

    def _batch(self, entries, slot, cancelled, *, policy=None):
        tasks = []
        for entry in entries:
            rule = self._rules(entry.policy if entry.policy is not None else policy, entry.thresholds)
            tasks.append(
                self._prepare(
                    entry.value,
                    entry.text,
                    [rule],
                    slot,
                    cancelled,
                    filename=entry.filename,
                    mime_type=entry.mime_type,
                    disable=entry.disable,
                    return_downscaled_media=False,
                )
            )
        results = self._execute(tasks)
        if any(row is None for row in results):
            raise CancelledError
        return [next(iter(row.values())) for row in results]

    def _prepare(
        self,
        value,
        text,
        rules,
        slot,
        cancelled,
        *,
        filename=None,
        mime_type=None,
        disable=(),
        sampling="balanced",
        fps=None,
        min_frames=None,
        max_frames=None,
        scene_threshold=...,
        return_flagged_frames=False,
        return_downscaled_media=...,
        return_downscaled_image=...,
        return_downscaled_video=...,
        downscale=None,
        stop_on_flag=False,
        max_flagged_frames=16,
        max_flagged_bytes=16 * 1024 * 1024,
        **mask_options,
    ):
        self._open()
        if cancelled is not None and cancelled.is_set():
            raise CancelledError
        start = slot.started
        if type(stop_on_flag) is not bool:
            raise TypeError("stop_on_flag must be a boolean")
        if set(mask_options) - {
            "censor",
            "censor_words",
            "censor_patterns",
            "censor_style",
            "censor_character",
            "contact_rules",
            "rescan_censored",
        }:
            raise TypeError("Unknown scan option")
        masking = self._masking.override(mask_options)
        if value is None and text is None:
            raise ValueError("Provide an attachment or text")
        if text is not None and (not isinstance(text, str) or not text.strip() or len(text) > 1_000_000):
            raise ValueError("Expected nonempty text of at most 1,000,000 characters")
        if sampling not in {"fast", "balanced", "thorough"}:
            raise ValueError("Unknown sampling preset")
        if type(return_flagged_frames) is not bool:
            raise TypeError("return_flagged_frames must be a boolean")
        downscale = self.downscale.override(downscale)
        if return_downscaled_media is ...:
            return_downscaled_media = self.return_downscaled_media
        if type(return_downscaled_media) is not bool:
            raise TypeError("return_downscaled_media must be a boolean")
        if return_downscaled_image is ...:
            return_downscaled_image = return_downscaled_media
        if return_downscaled_video is ...:
            return_downscaled_video = return_downscaled_media
        if type(return_downscaled_image) is not bool:
            raise TypeError("return_downscaled_image must be a boolean")
        if type(return_downscaled_video) is not bool:
            raise TypeError("return_downscaled_video must be a boolean")
        limits = [max_flagged_frames, max_flagged_bytes]
        limits.extend(x for x in (min_frames, max_frames) if x is not None)
        for limit in limits:
            if type(limit) is not int or limit < 1:
                raise ValueError("Expected positive frame and byte limits")
        if fps is not None and (not math.isfinite(fps) or fps <= 0):
            raise ValueError("fps must be positive")
        if scene_threshold is not ... and scene_threshold is not None and not 0 <= scene_threshold <= 1:
            raise ValueError("scene_threshold must be in [0, 1]")
        enabled = self.checks.resolve(disable)
        if masking.selected and "text" not in enabled:
            raise ValueError("Masking requires text")
        if min_frames and max_frames and min_frames > max_frames:
            raise ValueError("min_frames must not exceed max_frames")
        slot.consume(4 * len(text or ""))
        payload, name = snapshot(value, self.file_limits.max_input_bytes, charge=slot.consume)
        options = {
            "mode": sampling,
            "fps": fps,
            "min_frames": min_frames,
            "max_frames": max_frames,
            "scene_threshold": scene_threshold,
        }
        return _Request(
            payload,
            text,
            filename or name,
            mime_type,
            enabled,
            rules,
            options,
            masking,
            return_flagged_frames,
            return_downscaled_image,
            return_downscaled_video,
            downscale,
            stop_on_flag,
            (max_flagged_frames, max_flagged_bytes),
            start,
            time.monotonic(),
            cancelled,
            slot.dispatch_wait,
        )

    def _execute(self, jobs):
        # One media pass and one prompt pass can proceed together. All calls
        # still share the admission budget and model/provider safeguards.
        lock = self._prompts if all(job.data is None for job in jobs) else self._lock
        if not lock.acquire(jobs):
            return [None] * len(jobs)
        try:
            self._open()
            results = [None] * len(jobs)
            pending = []
            pixels = 0
            pcm_samples = 0
            for index, job in enumerate(jobs):
                if job.cancelled is not None and job.cancelled.is_set():
                    continue
                started = time.monotonic()
                self.devices.begin()
                entry = Evidence(self, job.enabled)
                entry.cancelled = job.cancelled
                entry.neural = bool(self._censor and job.masking.neural)
                try:
                    sampling = job.sampling
                    if job.stop and not job.return_downscaled_video:
                        sampling = {**sampling, "stop_on_flag": True}
                    if job.return_downscaled_image or job.return_downscaled_video:
                        sampling = {
                            **sampling,
                            "return_downscaled_image": job.return_downscaled_image,
                            "return_downscaled_video": job.return_downscaled_video,
                            "downscale": job.downscale,
                        }
                    entry.collect(job.data, job.text, job.filename, job.mime_type, sampling)
                except CancelledError:
                    if not entry.stopped:
                        raise
                    continue
                if entry.stopped:
                    continue
                wait = job.dispatch_wait + started - job.ready
                pending.append((index, entry, wait, time.monotonic() - started))
                pixels += entry.document_pixels + sum(f.image.width * f.image.height for f in entry.frames)
                pcm_samples += len(entry.pcm) if entry.pcm is not None else 0
                if (
                    len(pending) >= self.batching.max_items
                    or pixels >= 16 * 1024 * 1024
                    or pcm_samples >= 60 * 16000
                ):
                    self._score_pending(jobs, pending, results)
                    pending.clear()
                    pixels = pcm_samples = 0
            if pending:
                self._score_pending(jobs, pending, results)
            return results
        finally:
            lock.release()

    def _score_pending(self, jobs, pending, results):
        active = [
            (i, e, q, c)
            for i, e, q, c in pending
            if jobs[i].cancelled is None or not jobs[i].cancelled.is_set()
        ]
        if not active:
            return
        first = jobs[active[0][0]]
        started = time.monotonic()
        score_many(
            self,
            [row[1] for row in active],
            vision_tiles=self.batching.vision_tiles,
            stop_rule=first.rules[0] if first.stop else None,
        )
        score_time = time.monotonic() - started
        for index, entry, wait, collection in active:
            if not entry.stopped:
                results[index] = self._finish(jobs[index], entry, wait, collection, score_time)

    def _finish(self, job, evidence, wait, collection, score_time):
        prepared = job.masking.prepare(evidence, job.text)
        settings = self._settings(job.enabled)
        used = {row["device"] for row in evidence.routes.values()}
        settings.update(
            devices=evidence.routes,
            device="mixed" if len(used) > 1 else next(iter(used), "cpu"),
            artifacts=self._model_info(sorted(evidence.used)),
            sampling=job.sampling["mode"],
            sampling_options={k: v for k, v in job.sampling.items() if v is not ...},
            return_flagged_frames=job.return_frames,
            stop_on_flag=job.stop,
            censor=sorted(job.masking.selected),
        )
        results = {}
        if job.return_downscaled_image or job.return_downscaled_video:
            settings["downscale"] = vars(job.downscale).copy()
        if job.return_downscaled_image and job.return_downscaled_video:
            settings["return_downscaled_media"] = True
        if job.return_downscaled_image:
            settings["return_downscaled_image"] = True
        if job.return_downscaled_video:
            settings["return_downscaled_video"] = True
        for rule in job.rules:
            if evidence.stopped:
                return None
            result = assemble(evidence.coverage, evidence, settings, rule, 0)
            job.masking.attach(result, prepared, rule, evidence)
            results[rule.name] = result
        if job.return_frames:
            frames = evidence.frames if evidence.media["kind"] in ("video", "animation") else ()
            attach_frames(results, frames, evidence.observations, *job.frame_limits)
        if job.return_downscaled_image and evidence.image_output:
            self._attach_image(job, evidence, results)
        if evidence.motion_metadata is not None:
            if job.return_downscaled_image and evidence.media["kind"] == "animation":
                self._attach_animation(job, evidence, results)
            elif job.return_downscaled_video and evidence.media["kind"] == "video":
                self._attach_video(job, evidence, results)
        elapsed = (time.monotonic() - job.start) * 1000
        for result in results.values():
            result.timings.update(
                total_ms=elapsed,
                queue_ms=wait * 1000,
                collect_ms=collection * 1000,
                batch_score_ms=score_time * 1000,
            )
        return results

    def _attach_image(self, job, evidence, results):
        owners = [rule for rule in job.rules if can_return_downscaled_image(results[rule.name])]
        if not owners or evidence.stopped:
            return
        output, reason = encode_downscaled_image(evidence.frames, job.downscale, evidence.media["mime_type"])
        if output is None:
            for rule in owners:
                result = results[rule.name]
                if result.decision == "block":
                    result.errors.append(Record(stage="downscaled_image", reason=reason))
                else:
                    result.media["downscaled_image_error"] = reason
        elif output.mime_type == "image/png" and (output.width, output.height) == evidence.frames[0].image.size:
            # Only unchanged, lossless analysis pixels can skip a second scan.
            for rule in owners:
                results[rule.name].downscaled_image = output
        else:
            self._recheck_output(job, evidence, results, owners, output, "image")

    def _attach_animation(self, job, evidence, results):
        from .animation_output import resize_animation

        owners = [rule for rule in job.rules if can_return_downscaled_image(results[rule.name])]
        if not owners or evidence.stopped:
            return
        # The analysis samples may skip frames. Resize the full sequence from
        # the validated snapshot after any requested flagged frames are saved.
        evidence.frames = ()
        output, reason = resize_animation(
            job.data, evidence.media["mime_type"], evidence.motion_metadata, job.downscale, job.cancelled,
        )
        if output is not None:
            self._recheck_output(job, evidence, results, owners, output, "image")
        elif reason:
            for rule in owners:
                results[rule.name].media["downscaled_image_error"] = reason

    def _attach_video(self, job, evidence, results):
        from .video_output import target_size, transcode

        owners = [rule for rule in job.rules if can_return_downscaled_video(results[rule.name])]
        size = target_size(evidence.motion_metadata, job.downscale, len(job.data))
        if not owners or not size or evidence.stopped:
            return
        # The original has been scored and any requested frames are encoded.
        # Free those pixels before sampling the separately encoded video.
        evidence.frames = ()
        output, reason = transcode(job.data, evidence.motion_metadata, size, job.cancelled, job.downscale)
        if output is None:
            for rule in owners:
                results[rule.name].media["downscaled_video_error"] = reason
            return
        self._recheck_output(job, evidence, results, owners, output, "video")

    def _recheck_output(self, job, evidence, results, owners, output, kind):
        if evidence.stopped:
            return
        evidence.frames = ()
        self.devices.begin()
        copy = Evidence(self, job.enabled)
        copy.cancelled = job.cancelled
        extension = VIDEO_EXTENSIONS[output.mime_type] if kind == "video" else output.mime_type.split("/")[1]
        name = f"resized.{extension}"
        copy.collect(output.buffer, job.text, name, output.mime_type, job.sampling)
        score_many(self, [copy], vision_tiles=self.batching.vision_tiles)
        allowed = can_return_downscaled_video if kind == "video" else can_return_downscaled_image
        for rule in owners:
            if copy.stopped:
                return
            result = results[rule.name]
            verdict = assemble(copy.coverage, copy, {}, rule, 0)
            if verdict.media.kind == evidence.media["kind"] and verdict.decision == "clear" and allowed(verdict):
                setattr(result, f"downscaled_{kind}", output)
            else:
                result.media[f"downscaled_{kind}_error"] = "rescan_failed"


def _batch_entries(inputs):
    if not isinstance(inputs, (list, tuple)) or not 1 <= len(inputs) <= 32:
        raise ValueError("Provide between 1 and 32 inputs")
    return [item if isinstance(item, ScanInput) else ScanInput(item) for item in inputs]


def _known_bytes(item):
    total = 4 * len(item.text) if isinstance(item.text, str) else 0
    value = item.value
    if isinstance(value, (bytes, bytearray, memoryview, BytesIO)):
        with value.getbuffer() if isinstance(value, BytesIO) else memoryview(value) as view:
            total += view.nbytes
    return total


class AsyncScanner:
    """Use the same local evaluator off the event loop. Calls share a warm scanner."""

    def __init__(self, scanner: Scanner):
        self._scanner = scanner
        self._lock = asyncio.Lock()
        # Keep a flood of media from consuming every thread used by to_thread.
        self._media_slots = asyncio.Semaphore(min(4, scanner.batching.max_items))
        self._drained = asyncio.Event()
        self._drained.set()
        self._active = 0
        self._closing = None

    @classmethod
    async def from_pretrained(cls, model="small", **options) -> AsyncScanner:
        return cls(await asyncio.to_thread(Scanner.from_pretrained, model, **options))

    @classmethod
    def remote(cls, *, base_url, **options):
        from .remote import AsyncRemoteScanner

        return AsyncRemoteScanner(base_url=base_url, **options)

    async def __aenter__(self):
        self._scanner._open()
        return self

    async def __aexit__(self, *args):
        await self.close()

    async def _call(self, fn, *args, **kwargs):
        async with self._lock:
            return await asyncio.to_thread(fn, *args, **kwargs)

    def _freeze(self, value):
        # Copy mutable buffers before an await lets another task reuse them.
        if isinstance(value, (bytearray, memoryview, BytesIO)):
            return snapshot(value, self._scanner.file_limits.max_input_bytes)[0]
        return value

    async def _submit(self, entries, run):
        scanner = self._scanner
        admission = scanner._collector.reserve(len(entries), sum(map(_known_bytes, entries)))
        cancelled = Event()
        claimed = Future()
        media = any(entry.value is not None for entry in entries)
        acquired = False
        self._active += 1
        self._drained.clear()

        def finished():
            # Only the event loop touches these counters. Include callers
            # waiting for media slots as well as detached executor work.
            if acquired:
                self._media_slots.release()
            self._active -= 1
            if not self._active:
                self._drained.set()

        try:
            frozen = [
                replace(
                    item,
                    value=self._freeze(item.value),
                    thresholds=deepcopy(item.thresholds),
                    disable=tuple(item.disable),
                )
                for item in entries
            ]
            queued = time.monotonic()
            if media:
                await self._media_slots.acquire()
                acquired = True

            def execute():
                if not claimed.set_running_or_notify_cancel():
                    return None
                admission.dispatch_wait = time.monotonic() - queued
                try:
                    return run(frozen, admission, cancelled)
                finally:
                    admission.close()

            future = asyncio.get_running_loop().run_in_executor(None, copy_context().run, execute)
        except BaseException:
            admission.close()
            finished()
            raise

        def done(completed):
            finished()
            if not completed.cancelled():
                completed.exception()  # A disconnected caller may no longer await this future.

        future.add_done_callback(done)
        try:
            # Cancellation signals native work to stop at a safe boundary. Hold
            # its budget until the actual worker has finished using the inputs.
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            cancelled.set()
            # A queued executor call may wait behind unrelated work indefinitely.
            # Transfer ownership only if the worker has not claimed its inputs.
            # Cancelling the asyncio wrapper alone cannot establish that.
            if claimed.cancel():
                admission.close()
                frozen.clear()
                future.cancel()
            raise

    async def scan(self, value=None, **options) -> ScanResult:
        options = _options(options)
        rule = self._scanner._rules(options.pop("policy", None), options.pop("thresholds", None))
        text = options.pop("text", None)

        def run(items, slot, event):
            return self._scanner._single(items[0].value, text, rule, options, event, slot)

        return await self._submit([ScanInput(value, text)], run)

    async def scan_batch(self, inputs, **options) -> list[ScanResult]:
        entries = _batch_entries(inputs)

        def run(items, slot, event):
            return self._scanner._batch(items, slot, event, **options)

        return await self._submit(entries, run)

    async def scan_policies(self, value=None, **options) -> dict[str, ScanResult]:
        options = _options(options)

        def run(items, slot, event):
            return self._scanner._policies(items[0].value, slot, event, **options)

        return await self._submit([ScanInput(value, options.get("text"))], run)

    async def plan(self, **options):
        return await self._call(self._scanner.plan, **options)

    async def readiness(self):
        return await self._call(self._scanner.readiness)

    async def prefetch(self):
        return await self._call(self._scanner.prefetch)

    async def warmup(self):
        return await self._call(self._scanner.warmup)

    async def close(self):
        # Refuse new work even while the executor is busy. Cancellation of one
        # close waiter must not abandon cleanup for other users of the scanner.
        if self._closing is None:
            self._scanner._collector.close()
            self._closing = asyncio.create_task(self._shutdown())
        await asyncio.shield(self._closing)

    async def _shutdown(self):
        await self._call(self._scanner.close)
        # Workers can still be releasing their tickets after the scanner
        # locks are released. Wait off the executor so queued work can exit.
        await self._drained.wait()


def _options(options):
    for key in (
        "thresholds",
        "disable",
        "policies",
        "censor",
        "censor_words",
        "censor_patterns",
        "contact_rules",
    ):
        if key in options:
            if key == "policies" and isinstance(options[key], (list, tuple)):
                options[key] = tuple(options[key])
            else:
                options[key] = deepcopy(options[key])
    return options
