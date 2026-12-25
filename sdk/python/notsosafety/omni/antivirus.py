"""Optional antivirus providers. Bytes and streams have the same verdict contract."""

from __future__ import annotations

import inspect
import json
import math
import re
import socket
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Protocol


class MalwareProvider(Protocol):
    def scan(self, data: bytes) -> Mapping:
        """Return a verdict for an in-memory input."""
        ...


class StreamingMalwareProvider(Protocol):
    def scan_stream(self, chunks: Iterable[bytes], *, size: int) -> Mapping:
        """Consume the whole input before returning a clean verdict."""
        ...


def streaming(provider):
    # Do not make dynamic proxies for scan(data) promise a streaming implementation.
    return inspect.getattr_static(provider, "scan_stream", None) is not None and callable(provider.scan_stream)


def _chunks(data):
    for offset in range(0, len(data), 65536):
        yield data[offset:offset + 65536]


def _read(provider, data, spool):
    if not streaming(provider):
        if spool:
            return {"verdict": "incomplete", "reason": "malware_stream_unsupported"}
        return getattr(provider, "scan", provider)(data)

    size = data.path.stat().st_size if spool else len(data)
    consumed = 0

    def parts():
        nonlocal consumed
        if spool:
            with data.path.open("rb") as handle:
                while part := handle.read(65536):
                    consumed += len(part)
                    if consumed > size:
                        raise OSError("Upload changed")
                    yield part
        else:
            for part in _chunks(data):
                consumed += len(part)
                yield part

    source = parts()
    try:
        result = provider.scan_stream(source, size=size)
        if isinstance(result, Mapping) and result.get("verdict") == "clean":
            if not size or consumed != size or next(source, None) is not None:
                return {"verdict": "incomplete", "reason": "partial_scan"}
        return result
    finally:
        source.close()


def scan(data, provider, *, spool):
    """Invoke one explicitly selected provider. Never forward a filename or expose a raw error."""
    failed = {"status": "error", "verdict": "incomplete"}
    if provider is None:
        return {**failed, "reason": "provider_missing"}, []
    try:
        result = _read(provider, data, spool)
        if not isinstance(result, Mapping):
            return {**failed, "reason": "invalid_response"}, []
        return _normalize(dict(result))
    except TimeoutError:
        return {**failed, "reason": "timeout"}, []
    except Exception:  # noqa: BLE001 - provider errors may contain private information
        return {**failed, "reason": "provider_error"}, []


def _normalize(result):
    verdict = result.get("verdict")
    metadata = {
        key: result[key] for key in ("signature_age_s", "limit", "observed")
        if type(result.get(key)) is int and 0 <= result[key] <= 2**63 - 1
    }
    for key in ("engine", "signatures"):
        value = result.get(key)
        if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9._ +()-]{1,96}", value):
            metadata[key] = value
    if verdict == "malicious":
        names = result.get("matches", [])
        if isinstance(names, (list, tuple)):
            metadata["matches"] = [
                s for s in names[:32] if isinstance(s, str) and re.fullmatch(r"[\w.-]{1,128}", s)
            ]
        return {"status": "ran", "verdict": verdict, **metadata}, [
            {"label": "malware/detected", "source": "malware", "action": "block"}
        ]
    if (verdict == "clean" and result.get("status", "ran") == "ran"
            and not result.get("reason") and not result.get("matches")):
        return {"status": "ran", "verdict": verdict, **metadata}, []
    reason = result.get("reason")
    if not isinstance(reason, str) or not re.fullmatch("[a-z_]{1,64}", reason):
        reason = "unknown_coverage"
    return {"status": "error", "verdict": "incomplete", **metadata, "reason": reason}, []


def readiness(provider):
    if not callable(getattr(provider, "readiness", None)):
        return None
    try:
        state = provider.readiness()
        if isinstance(state, Mapping) and type(state.get("ready")) is bool:
            return {"ready": state["ready"]}
    except Exception:  # noqa: BLE001 - never disclose adapter exceptions
        pass
    return {"ready": False, "reason": "provider_unavailable"}


@dataclass(frozen=True)
class AntivirusSocket:
    """Vendor-independent local adapter. One JSON line, exactly size bytes, one JSON reply."""

    socket_path: str
    timeout_s: float = 60.0

    def __post_init__(self):
        if not isinstance(self.socket_path, str) or not self.socket_path.startswith("/") or "\x00" in self.socket_path:
            raise ValueError("Expected an absolute Unix socket path")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("Expected a positive timeout")

    def _call(self, request, chunks=()):
        timeout = min(2, self.timeout_s) if request["operation"] == "ready" else self.timeout_s
        deadline = time.monotonic() + timeout

        def limit():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            sock.settimeout(remaining)

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            limit()
            sock.connect(self.socket_path)
            limit()
            sock.sendall(json.dumps(request).encode("ascii") + b"\n")
            for part in chunks:
                limit()
                sock.sendall(part)
            reply = bytearray()
            while len(reply) < 8192:
                limit()
                chunk = sock.recv(min(1024, 8192 - len(reply)))
                if not chunk:
                    break
                reply.extend(chunk)
                if b"\n" in reply:
                    line, _, extra = reply.partition(b"\n")
                    if extra:
                        break
                    return json.loads(line)
        raise ValueError("Malformed antivirus reply")

    def readiness(self):
        return self._call({"operation": "ready"})

    def scan_stream(self, chunks, *, size):
        reply = self._call({"operation": "scan", "size": size}, chunks)
        if reply.get("verdict") == "clean" and (type(reply.get("scanned")) is not int or reply["scanned"] != size):
            return {"verdict": "incomplete", "reason": "partial_scan"}
        return reply
