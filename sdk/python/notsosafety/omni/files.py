"""Content-based attachment checks, local ClamAV and hostname reputation.

File names and MIME values are hints only. No input name, URL or archive member
is opened as a path. The optional providers are explicitly supplied by the caller.
"""

from __future__ import annotations

import codecs
import json
import math
import re
import socket
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath


@dataclass(frozen=True)
class _Spool:
    """Private, completed server upload. Only the signature is resident in memory."""

    path: Path
    header: bytes


_MIB = 1024 * 1024
_BINARY = "application/octet-stream"
_ZIP = "application/zip"
_PDF = "application/pdf"
_EXECUTABLE = "application/x-executable"
_UNSUPPORTED = {
    "application/gzip",
    "application/x-7z-compressed",
    "application/vnd.rar",
    "application/x-tar",
    "application/x-bzip2",
    "application/x-xz",
    "application/x-ole-storage",
}
_SIGNATURES = (
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    ((b"GIF87a", b"GIF89a"), "image/gif"),
    ((b"II*\0", b"MM\0*"), "image/tiff"),
    (b"BM", "image/bmp"),
    (b"fLaC", "audio/flac"),
    (b"ID3", "audio/mpeg"),
    (b"%PDF-", _PDF),
    ((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"), _ZIP),
    (b"\x1f\x8b", "application/gzip"),
    (b"BZh", "application/x-bzip2"),
    (b"\xfd7zXZ\0", "application/x-xz"),
    (b"7z\xbc\xaf\x27\x1c", "application/x-7z-compressed"),
    (b"Rar!\x1a\x07", "application/vnd.rar"),
    (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", "application/x-ole-storage"),
    (
        (
            b"MZ",
            b"\x7fELF",
            b"\xcf\xfa\xed\xfe",
            b"\xfe\xed\xfa\xcf",
            b"\xce\xfa\xed\xfe",
            b"\xfe\xed\xfa\xce",
            b"#!",
        ),
        _EXECUTABLE,
    ),
)
_SUFFIXES = {
    "image/jpeg": {"jpg", "jpeg", "jpe", "jfif"},
    "image/png": {"png", "apng"},
    "image/gif": {"gif"},
    "image/webp": {"webp"},
    "image/tiff": {"tiff", "tif"},
    "image/bmp": {"bmp"},
    "image/avif": {"avif"},
    "image/heic": {"heif", "heic"},
    "audio/wav": {"wav", "wave"},
    "audio/mpeg": {"mp2", "mp3"},
    "audio/ogg": {"ogg", "oga", "opus"},
    "audio/flac": {"flac"},
    "audio/mp4": {"m4a", "m4b", "mp4"},
    "audio/aac": {"aac"},
    "video/mp4": {"mp4", "m4v", "mov", "3gp"},
    "video/quicktime": {"mov", "mp4"},
    "video/webm": {"webm"},
    "video/x-matroska": {"mkv", "mka"},
    "video/ogg": {"ogv", "ogg"},
    "video/x-msvideo": {"avi"},
    "video/mpeg": {"mpg", "mpeg"},
    _EXECUTABLE: {"exe", "com", "dll", "so", "elf", "bin", "dylib", "sh", "py", "pl", "rb"},
    _PDF: {"pdf"},
    _ZIP: {"zip"},
    "text/plain": {"txt", "md", "csv", "json", "xml", "yaml", "yml"},
}
_ALIASES = {
    "image/jpg": "image/jpeg",
    "image/apng": "image/png",
    "application/x-zip-compressed": _ZIP,
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/mp3": "audio/mpeg",
    "audio/x-m4a": "audio/mp4",
    "video/x-m4v": "video/mp4",
    "application/x-msdownload": _EXECUTABLE,
    "application/vnd.microsoft.portable-executable": _EXECUTABLE,
}
# OOXML aliases only apply to ZIPs with the matching document structure.
_OFFICE = {
    "word": ("docx", "docm", "wordprocessingml.document", "word.document"),
    "xl": ("xlsx", "xlsm", "spreadsheetml.sheet", "excel.sheet"),
    "ppt": ("pptx", "pptm", "presentationml.presentation", "powerpoint.presentation"),
}


def detect_type(data: bytes) -> str:
    """Identify common file containers without loading any decoders."""
    for magic, kind in _SIGNATURES:
        if data.startswith(magic):
            return kind
    if data.startswith(b"RIFF"):
        return {b"WEBP": "image/webp", b"WAVE": "audio/wav", b"AVI ": "video/x-msvideo"}.get(
            data[8:12], _BINARY
        )
    if data[4:8] == b"ftyp":
        brand = data[8:12]
        if brand in (b"avif", b"avis"):
            return "image/avif"
        if brand in (b"heic", b"heix", b"mif1", b"msf1"):
            return "image/heic"
        if brand in (b"M4A ", b"M4B "):
            return "audio/mp4"
        return "video/quicktime" if brand == b"qt  " else "video/mp4"
    if data.startswith(b"\x1aE\xdf\xa3"):
        return "video/webm" if b"webm" in data[:128] else "video/x-matroska"
    if data.startswith(b"OggS"):
        return "video/ogg" if b"theora" in data[:256] else "audio/ogg"
    if data.startswith(b"\x00\x00\x01\xba"):
        return "video/mpeg"
    if len(data) >= 2 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0:
        return "audio/aac" if data[1] & 6 == 0 else "audio/mpeg"
    if data[257:262] == b"ustar":
        return "application/x-tar"
    prefix = data[:8192]
    if prefix and b"\x00" not in prefix:
        try:
            codecs.utf_8_decode(prefix, "strict", len(data) <= len(prefix))
            return "text/plain"
        except UnicodeDecodeError:
            pass
    return _BINARY


@dataclass(frozen=True)
class FileLimits:
    """One shared ZIP/PDF inspection budget for the upload and its members."""

    max_input_bytes: int = 128 * _MIB
    max_member_bytes: int = 32 * _MIB
    max_expanded_bytes: int = 64 * _MIB
    max_entries: int = 512
    max_depth: int = 3
    max_ratio: int = 200
    timeout_s: float = 5.0
    max_document_chars: int = 64_000
    max_document_pages: int = 64
    max_document_images: int = 12
    max_document_image_bytes: int = 12 * _MIB
    max_document_pixels: int = 12_000_000

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name == "timeout_s":
                if not math.isfinite(value) or value <= 0:
                    raise ValueError("timeout_s must be positive and finite")
            elif type(value) is not int or value < (0 if name == "max_depth" else 1):
                raise ValueError(f"Invalid {name}")


def _file_finding(reason: str, action: str = "review", **extra) -> dict:
    return {"label": "file_safety/" + reason, "source": "file_safety", "action": action, **extra}


def _compare_hints(kind, office, filename, mime_type):
    extensions = _SUFFIXES.get(kind, set())
    mimes = {kind}
    if office in _OFFICE:
        doc, macro, xml_type, macro_type = _OFFICE[office]
        extensions = extensions | {doc, macro}
        mimes.update(
            (
                "application/vnd.openxmlformats-officedocument." + xml_type,
                "application/vnd.ms-" + macro_type + ".macroenabled.12",
            )
        )
    suffix = PureWindowsPath(filename).suffix.lower().lstrip(".") if filename else ""
    mime = mime_type.partition(";")[0].lower().strip() if mime_type else ""
    available = kind != _BINARY and kind not in _UNSUPPORTED
    ext_check = mime_check = "unavailable"
    if suffix and available:
        if suffix in extensions:
            ext_check = "match"
        elif (
            kind == _EXECUTABLE
            or any(suffix in row for row in _SUFFIXES.values())
            or any(suffix in row[:2] for row in _OFFICE.values())
        ):
            ext_check = "mismatch"
    if mime and mime != _BINARY and available:
        mime_check = "match" if _ALIASES.get(mime, mime) in mimes else "mismatch"
    return {"extension": ext_check, "mime": mime_check}


def inspect_file(data: bytes, filename=None, mime_type=None, *, limits: FileLimits | None = None, parts=None):
    """Return structural coverage and findings, without loading media or ML."""
    limits = limits or FileLimits()
    kind = detect_type(data)
    coverage = {"status": "ran", "verdict": "clean", "detected_type": kind}
    findings = []
    if len(data) > limits.max_input_bytes:
        coverage.update(reason="max_input_bytes", limit=limits.max_input_bytes, observed=len(data))
    elif kind in _UNSUPPORTED or kind == _BINARY:
        coverage["reason"] = "unsupported_format" if data else "empty_input"
    elif kind in (_ZIP, _PDF) or (parts is not None and kind == "text/plain"):
        result, findings = _inspect_container(data, limits, parts)
        coverage.update(result)
    hints = _compare_hints(kind, coverage.get("office"), filename, mime_type)
    coverage["hints"] = hints
    if "mismatch" in hints.values():
        findings.append(
            _file_finding("disguised_executable", "block")
            if kind == _EXECUTABLE
            else _file_finding("type_mismatch")
        )
    elif kind == _EXECUTABLE:
        findings.append(_file_finding("executable"))
    if "reason" in coverage:
        coverage.update(status="error", verdict="incomplete")
    elif findings:
        coverage["verdict"] = "suspicious"
    return coverage, findings


def _inspect_container(data: bytes, limits: FileLimits, parts=None):
    # Keep parsing out of the serving process. A timeout kills and reaps the
    # worker, including when a parser has stopped checking its own limits.
    from pathlib import Path

    worker = Path(__file__).with_name("_file_worker.py")
    try:
        run = subprocess.run(
            [sys.executable, "-I", "-B", str(worker), json.dumps(asdict(limits)), str(int(parts is not None))],
            input=data,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=limits.timeout_s,
            check=True,
        )
        coverage, findings, extracted = json.loads(run.stdout)
        if parts is not None:
            parts.extend(extracted)
        return coverage, findings
    except subprocess.TimeoutExpired:
        return {"reason": "timeout_s", "limit": limits.timeout_s, "observed": limits.timeout_s}, []
    except (ValueError, OSError, subprocess.CalledProcessError):
        return {"reason": "inspection_failed"}, []


@dataclass(frozen=True)
class ClamAV:
    """Local clamd adapter. Align max_bytes with the daemon's stream and scan limits.

    Enable the daemon's limit and encryption alerts so omitted content is
    distinguishable from an ordinary negative response.
    """

    socket_path: str = "/run/clamav/clamd.ctl"
    timeout_s: float = 10.0
    max_age_s: float = 48 * 3600
    max_bytes: int = 128 * _MIB

    def __post_init__(self):
        if not all(math.isfinite(n) and n > 0 for n in (self.timeout_s, self.max_age_s, self.max_bytes)):
            raise ValueError("ClamAV limits must be finite and positive")

    def _request(self, command, deadline, data=None):
        if not hasattr(socket, "AF_UNIX"):
            raise OSError("Local ClamAV requires Unix domain sockets")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:

            def set_timeout():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                sock.settimeout(remaining)

            set_timeout()
            sock.connect(self.socket_path)
            set_timeout()
            sock.sendall(b"z" + command + b"\0")
            if data is not None:
                view = memoryview(data)
                for offset in range(0, len(view), 65536):
                    chunk = view[offset : offset + 65536]
                    set_timeout()
                    sock.sendall(len(chunk).to_bytes(4, "big"))
                    sock.sendall(chunk)
                set_timeout()
                sock.sendall(bytes(4))
            response = bytearray()
            while len(response) < 8192:
                set_timeout()
                block = sock.recv(1024)
                if not block:
                    break
                response.extend(block)
                if b"\0" in response:
                    return response.partition(b"\0")[0].decode("ascii").strip()
            raise ValueError("Invalid clamd response")

    def _version(self, deadline):
        info = {"verdict": "incomplete", "limit": self.max_bytes}
        version = self._request(b"VERSION", deadline)
        if version.count("/") < 2:
            return {**info, "reason": "unknown_version"}
        engine, serial, built = version.split("/", 2)
        if not engine.startswith("ClamAV ") or not serial.isdecimal():
            return {**info, "reason": "unknown_version"}
        # A local clamd reports the signature timestamp in the machine's timezone.
        age = int(time.time() - time.mktime(time.strptime(built, "%a %b %d %H:%M:%S %Y")))
        info.update(engine=engine, signatures=serial, signature_age_s=age)
        if age < -300 or age > self.max_age_s:
            return {**info, "reason": "stale_signatures"}
        return info

    def readiness(self):
        try:
            info = self._version(time.monotonic() + min(2, self.timeout_s))
        except (OSError, ValueError, OverflowError):
            return {"ready": False, "reason": "daemon_unavailable"}
        info.pop("verdict")
        return {"ready": "reason" not in info, **info}

    def scan(self, data: bytes) -> dict:
        """Query the daemon version and stream the original bytes once."""
        if not data or len(data) > self.max_bytes:
            return {"verdict": "incomplete", "limit": self.max_bytes,
                    "reason": "input_size", "observed": len(data)}
        deadline = time.monotonic() + self.timeout_s
        info = self._version(deadline)
        if "reason" in info:
            return info
        response = self._request(b"INSTREAM", deadline, data)
        if response == "stream: OK":
            return {**info, "verdict": "clean"}
        if response.startswith("stream: ") and response.endswith(" FOUND"):
            name = response[8:-6]
            if name.startswith(("Heuristics.Limits.", "Heuristics.Encrypted.")):
                return {**info, "reason": "inspection_skipped"}
            return {**info, "verdict": "malicious", "matches": [name]}
        return {**info, "reason": "daemon_error"}


def scan_malware(data: bytes, provider=None):
    """Invoke only the selected adapter. Never fall back or disclose exceptions."""
    if provider is None:
        provider = ClamAV()
    failed = {"status": "error", "verdict": "incomplete"}
    try:
        result = getattr(provider, "scan", provider)(data)
    except TimeoutError:
        return {**failed, "reason": "timeout"}, []
    except Exception:  # noqa: BLE001 - never reveal adapter exceptions or response bodies
        return {**failed, "reason": "provider_error"}, []
    if not isinstance(result, Mapping):
        return {**failed, "reason": "invalid_response"}, []
    verdict = result.get("verdict")
    metadata = {
        key: result[key]
        for key in ("engine", "signatures", "signature_age_s", "limit", "observed")
        if isinstance(result.get(key), (int, float, str))
    }
    if verdict == "malicious":
        names = result.get("matches", [])
        if isinstance(names, (list, tuple)):
            metadata["matches"] = [
                s for s in names[:32] if isinstance(s, str) and re.fullmatch(r"[\w.-]{1,128}", s)
            ]
        return {"status": "ran", "verdict": verdict, **metadata}, [
            {"label": "malware/detected", "source": "malware", "action": "block"}
        ]
    if verdict == "clean" and result.get("status", "ran") == "ran" and not result.get("reason"):
        return {"status": "ran", "verdict": verdict, **metadata}, []
    reason = result.get("reason")
    if not isinstance(reason, str) or not re.fullmatch("[a-z_]{1,64}", reason):
        reason = "unknown_coverage"
    return {**failed, **metadata, "reason": reason}, []


def check_links(sources: Iterable[dict], provider, *, max_urls=128, timeout_s=2.0, impersonation=False):
    """Compatibility entry point for standalone hostname checks."""
    if provider is None:
        raise ValueError("links requires a link_provider")
    coverage, hits = check_destinations(sources, provider, impersonation, max_urls, timeout_s)
    return coverage["links"], hits


def check_destinations(sources, provider, impersonation, max_urls=128, timeout_s=2.0):
    import sqlite3
    from contextlib import ExitStack

    from .destinations import candidates, impersonates, mismatched_display, parse_url
    from .privacy import location
    from .reputation import ACTIONS, ReputationDatabase

    if max_urls <= 0 or timeout_s <= 0 or not math.isfinite(timeout_s):
        raise ValueError("Link limits must be positive")
    deadline = time.monotonic() + timeout_s
    links = {"status": "ran", "matches": 0, "unknown": 0, "errors": 0, "skipped": 0, "lookups": 0}
    brands = {"status": "ran", "matches": 0}
    coverage = {}
    if provider is not None:
        coverage["links"] = links
    if impersonation:
        coverage["impersonation"] = brands
    findings = []
    cache = {}
    hosts = {}
    remaining = 1_000_000

    def failed(reason):
        for row in coverage.values():
            row.update(status="error", reason=reason)
        links["skipped"] += 1
        return coverage, findings

    with ExitStack() as stack:
        now = time.time()
        database = isinstance(provider, ReputationDatabase)
        db = None
        if database:
            try:
                db = stack.enter_context(provider.reader())
                expiry, = db.execute("SELECT min(expires) FROM feeds WHERE generation=0").fetchone()
                if not expiry or expiry <= now:
                    links.update(status="error", reason="stale_reputation")
            except (sqlite3.Error, OSError):
                db = None
                links.update(status="error", reason="database_unavailable")
        else:
            lookup = provider.get if isinstance(provider, Mapping) else getattr(provider, "lookup", provider)
        for source in sources:
            text = source["text"][:remaining]
            ref = location(source)
            if impersonation and mismatched_display(text):
                findings.append(dict(label="links/misleading_display", action="review", **ref))
                brands["matches"] += 1
            for token in candidates(text):
                if len(findings) >= 4096:
                    return failed("match_limit")
                if time.monotonic() >= deadline:
                    return failed("timeout")
                try:
                    dest = parse_url(token)
                    if dest.host not in hosts:
                        if len(hosts) >= max_urls:
                            return failed("lookup_limit")
                        hosts[dest.host] = impersonation and impersonates(dest.host)
                except ValueError:
                    if not token.lower().startswith(("https://", "http://", "www.")):
                        continue
                    links["errors"] += 1
                    brands.update(status="error", reason="invalid_host")
                    continue
                if hosts[dest.host]:
                    findings.append(dict(label="links/impersonation", action="review", **ref))
                    brands["matches"] += 1
                if provider is None or (database and db is None):
                    continue
                key = dest.address if database else dest.host
                if key not in cache:
                    if len(cache) >= max_urls:
                        return failed("lookup_limit")
                    links["lookups"] += 1
                    try:
                        if database:
                            verdict, scope = provider.lookup(db, dest, now)
                        else:
                            verdict, scope = lookup(dest.host), "host"
                        if time.monotonic() > deadline:
                            raise TimeoutError
                        if verdict not in (*ACTIONS, "unknown", None):
                            raise ValueError("Unknown reputation verdict")
                    except Exception:  # noqa: BLE001 - No adapter exceptions or response bodies in the result.
                        links["errors"] += 1
                        verdict, scope = "error", None
                    cache[key] = verdict, scope
                    if ACTIONS.get(verdict):
                        links["matches"] += 1
                    elif verdict is None or verdict == "unknown":
                        links["unknown"] += 1
                verdict, scope = cache[key]
                if action := ACTIONS.get(verdict):
                    # A plain mapping/adapter has no verification contract.
                    if verdict == "phishing" and not database:
                        action = "review"
                    findings.append(dict(label="links/" + verdict, action=action, scope=scope, **ref))
            remaining -= len(source["text"])
            if remaining < 0:
                return failed("text_limit")
        if links["errors"]:
            links.update(status="error", reason="lookup_failed")
        return coverage, findings
