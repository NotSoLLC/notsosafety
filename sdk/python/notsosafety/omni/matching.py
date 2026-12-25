"""Opt-in image matching on the frames already selected by the scanner."""

from __future__ import annotations

import io
import math
import re
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol
from urllib.parse import urlsplit


class ImageMatcher(Protocol):
    def match(self, image) -> str:
        """Check a decoded RGB Pillow image. Return match, no_match or incomplete."""
        ...


def pdq_fingerprint(image):
    """Return a 64-digit hexadecimal PDQ fingerprint and its integer quality."""
    import numpy as np
    import pdqhash

    pixels = np.ascontiguousarray(np.asarray(image.convert("RGB"), dtype=np.uint8))
    vector, quality = pdqhash.compute(pixels)
    if vector.shape != (256,) or not 0 <= quality <= 100:
        raise ValueError("Invalid PDQ output")
    return np.packbits(vector, bitorder="big").tobytes().hex(), int(quality)


@dataclass(frozen=True, init=False)
class PDQ:
    """Small local reference set. Never transmits images or returns fingerprints in a scan."""

    _references: tuple[int, ...] = field(repr=False)
    max_distance: int
    min_quality: int

    def __init__(self, references, *, max_distance, min_quality):
        if type(max_distance) is not int or not 0 <= max_distance <= 256:
            raise ValueError("Expected a Hamming distance from 0 to 256")
        if type(min_quality) is not int or not 0 <= min_quality <= 100:
            raise ValueError("Expected a minimum quality from 0 to 100")
        entries = set()
        for digest in references:
            if not isinstance(digest, str) or not re.fullmatch("[0-9A-Fa-f]{64}", digest):
                raise ValueError("Invalid reference fingerprint")
            entries.add(int(digest, 16))
        if not entries:
            raise ValueError("Provide at least one reference fingerprint")
        object.__setattr__(self, "_references", tuple(entries))
        object.__setattr__(self, "max_distance", max_distance)
        object.__setattr__(self, "min_quality", min_quality)

    def match(self, image):
        value, quality = pdq_fingerprint(image)
        if quality < self.min_quality:
            return "unmatchable"
        bits = int(value, 16)
        return "match" if any((bits ^ ref).bit_count() <= self.max_distance for ref in self._references) else "no_match"


@dataclass(frozen=True)
class PhotoDNA:
    """For approved deployments only. Verify the service contract before use."""

    endpoint: str = field(repr=False)
    api_key: str = field(repr=False)
    timeout_s: float = 10.0
    max_rps: float = 5.0
    _lock: object = field(default_factory=threading.Lock, repr=False, init=False, compare=False)
    _next: float = field(default=0.0, repr=False, init=False, compare=False)

    def __post_init__(self):
        url = urlsplit(self.endpoint)
        if (url.scheme != "https" or not url.hostname or url.username is not None
                or url.fragment or url.query or not self.api_key.strip()):
            raise ValueError("Supply the approved HTTPS endpoint and a separate subscription key")
        if not all(math.isfinite(x) and x > 0 for x in (self.timeout_s, self.max_rps)):
            raise ValueError("Expected positive rate and timeout")

    def match(self, image):
        import httpx

        rgb = image.convert("RGB")
        rgb.thumbnail((1024, 1024))
        body = io.BytesIO()
        rgb.save(body, "JPEG", quality=90)
        with self._lock:
            delay = self._next - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            object.__setattr__(self, "_next", time.monotonic() + 1.0 / self.max_rps)
        with httpx.stream(
            "POST", self.endpoint, params={"enhance": "true"}, content=body.getvalue(),
            headers={"Ocp-Apim-Subscription-Key": self.api_key, "Content-Type": "image/jpeg"},
            timeout=self.timeout_s, trust_env=False, follow_redirects=False,
        ) as response:
            if response.status_code != 200:
                return "incomplete"
            import json
            payload = bytearray()
            for part in response.iter_bytes(16384):
                if len(payload) + len(part) > 65536:
                    return "incomplete"
                payload.extend(part)
            result = json.loads(payload)
            if result.get("Status", {}).get("Code") != 3000 or type(result.get("IsMatch")) is not bool:
                return "incomplete"
            return "match" if result["IsMatch"] else "no_match"


def configure(matchers, enabled, network):
    if matchers is None:
        if "image_matching" in enabled:
            raise ValueError("Configure at least one image matcher")
        return {}
    if "image_matching" not in enabled or not isinstance(matchers, Mapping) or not matchers:
        raise ValueError("image_matchers requires image_matching=True and a nonempty mapping")
    configured = {}
    for name, provider in matchers.items():
        if not isinstance(name, str) or not re.fullmatch("[a-z][a-z0-9_]{0,39}", name):
            raise ValueError("Expected a short image matcher name")
        if type(provider) is not PDQ and network != "connected":
            raise ValueError("External image matchers require network='connected'")
        if not callable(getattr(provider, "match", None)):
            raise TypeError("Expected an image matcher")
        configured[name] = provider
    return configured


def check(evidence, image, source, position):
    """Emit only bounded counters and findings. Never include image bytes, hashes or vendor replies."""
    coverage = evidence.coverage["image_matching"]
    if coverage["status"] != "error":
        coverage["status"] = "ran"
    stats = coverage.setdefault("providers", {})
    for name, provider in evidence.client.image_matchers.items():
        if evidence.stopped:
            return
        summary = stats.setdefault(name, {"checked": 0, "matches": 0, "unmatchable": 0, "errors": 0})
        if summary["errors"]:
            continue
        try:
            # A custom adapter must not modify the input seen by subsequent checks.
            result = provider.match(image if type(provider) is PDQ else image.copy())
            if type(result) is not str or result not in ("match", "no_match", "unmatchable"):
                raise ValueError("Unknown image matching result")
        except Exception:  # noqa: BLE001 - provider details stay private
            summary["errors"] += 1
            evidence.fail("image_matching", "provider_error")
            continue
        if result == "unmatchable":
            summary["unmatchable"] += 1
            evidence.fail("image_matching", "unmatchable")
            continue
        summary["checked"] += 1
        if result == "match":
            summary["matches"] += 1
            evidence.hits.append(dict(label="image_matching/" + name, source=source, action="review", **position))
