"""Single-use, bounded ZIP and PDF inspector. Reads stdin, never extracts files."""

from __future__ import annotations

import base64
import io
import json
import stat
import sys
import time
import zipfile
from pathlib import Path, PureWindowsPath

# Isolated mode (-I) excludes both cwd and the script directory.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from files import (
        _EXECUTABLE,
        _OFFICE,
        _PDF,
        _UNSUPPORTED,
        _ZIP,
        FileLimits,
        _compare_hints,
        _file_finding,
        detect_type,
    )
else:
    from .files import (
        _EXECUTABLE,
        _OFFICE,
        _PDF,
        _UNSUPPORTED,
        _ZIP,
        FileLimits,
        _compare_hints,
        _file_finding,
        detect_type,
    )


class _LimitReached(Exception):
    pass


def _unsafe_path(name: str) -> bool:
    path = PureWindowsPath(name)
    return bool(path.anchor or ".." in path.parts or "\x00" in name)


class _Inspector:
    def __init__(self, limits: FileLimits, extract=False):
        self.limits = limits
        self.start = time.monotonic()
        self.coverage = {"entries_seen": 0, "entries_inspected": 0, "expanded_bytes": 0}
        self.findings = []
        self.extract = extract
        self.parts = []
        self.chars = self.images = self.image_bytes = self.pages = 0

    def check(self, name, observed):
        limit = getattr(self.limits, name)
        if observed > limit:
            self.coverage.update(reason=name, observed=observed, limit=limit)
            raise _LimitReached

    def error(self, reason, entry=None):
        # Preserve the first failure and any earlier findings. Never expose
        # member names, document text, or a parser exception to the caller.
        if "reason" not in self.coverage:
            self.coverage["reason"] = reason
            if entry is not None:
                self.coverage["entry"] = entry

    def flag(self, name, entry, action="review"):
        self.findings.append(_file_finding(name, action, **({"entry": entry} if entry is not None else {})))

    def text(self, value, entry, page=None, source="document_text"):
        if not isinstance(value, str) or not value.strip():
            return
        available = self.limits.max_document_chars - self.chars
        self.chars += len(value)
        if available > 0:
            self.parts.append({"source": source, "text": value[:available], "entry": entry, "page": page})
        self.check("max_document_chars", self.chars)
        self.check("max_entries", len(self.parts))

    def image(self, data, entry, page=None):
        self.images += 1
        self.image_bytes += len(data)
        self.check("max_document_images", self.images)
        self.check("max_document_image_bytes", self.image_bytes)
        self.parts.append({"source": "document_image", "data": base64.b64encode(data).decode("ascii"),
                               "entry": entry, "page": page, "image": self.images})

    def office_xml(self, data, entry):
        # Use a strict UTF-8 decoder, reject DTDs and never follow external relationships.
        import xml.etree.ElementTree as ET

        decoded = data.decode("utf-8-sig")
        if "\x00" in decoded or "<!DOCTYPE" in decoded or "<!ENTITY" in decoded:
            self.error("unsafe_xml", entry)
            return
        blocks = []
        for _, node in ET.iterparse(io.StringIO(decoded), events=("end",)):
            tag = node.tag.rsplit("}", 1)[-1]
            if tag in ("t", "v", "f", "instrText") and node.text:
                blocks.append(node.text)
            elif tag in ("p", "c", "si", "br", "tab"):
                blocks.append("\n")
            elif tag == "Relationship" and node.get("TargetMode") == "External":
                self.text(node.get("Target"), entry, source="document_link")
            node.clear()
        self.text("".join(blocks), entry)

    def inspect(self, data, depth=0, entry=None):
        kind = detect_type(data)
        if kind not in (_ZIP, _PDF):
            if kind in _UNSUPPORTED:
                self.error("unsupported_member", entry)
                return False
            if self.extract:
                if kind == "text/plain":
                    try:
                        self.text(data.decode("utf-8-sig"), entry)
                    except UnicodeDecodeError:
                        self.error("invalid_text", entry)
                elif kind.startswith("image/"):
                    self.image(data, entry)
                elif kind != _EXECUTABLE:
                    self.error("unsupported_member", entry)
            return True
        self.check("max_depth", depth)
        try:
            if kind == _ZIP:
                self.archive(data, depth)
            else:
                self.pdf(data, entry)
        except _LimitReached:
            raise
        except ImportError:
            self.error("missing_pdf_dependency", entry)
            return False
        except Exception:  # noqa: BLE001 - parser exceptions can contain private document contents
            self.error("unreadable_archive" if kind == _ZIP else "unreadable_pdf", entry)
            return False
        return True

    def archive(self, data, depth):
        # Reject oversized central directories before ZipFile allocates its
        # entry list. This preview supports ordinary single-volume ZIPs only.
        eocd = data.rfind(b"PK\x05\x06", max(0, len(data) - 65557))
        if eocd < 0 or len(data) - eocd < 22:
            raise ValueError("missing end record")
        count = int.from_bytes(data[eocd + 10 : eocd + 12], "little")
        size = int.from_bytes(data[eocd + 12 : eocd + 16], "little")
        self.check("max_entries", self.coverage["entries_seen"] + count)
        max_directory = 4 * 1024 * 1024
        if size > max_directory:
            self.coverage.update(reason="central_directory_bytes", observed=size, limit=max_directory)
            raise _LimitReached
        if data[eocd + 4 : eocd + 8] != bytes(4) or data[eocd - 20 : eocd - 16] == b"PK\x06\x07":
            self.error("unsupported_zip")
            return
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = archive.infolist()
            self.check("max_entries", self.coverage["entries_seen"] + len(members))
            if len(members) != count:
                raise ValueError("bad member count")
            office = "[Content_Types].xml" in archive.namelist()
            if depth == 0 and office:
                for prefix in _OFFICE:
                    if any(item.filename.startswith(prefix + "/") for item in members):
                        self.coverage["office"] = prefix
                        break
            for member in members:
                self.check("timeout_s", time.monotonic() - self.start)
                entry = self.coverage["entries_seen"]
                # Earlier siblings may have consumed more entries recursively.
                self.check("max_entries", entry + 1)
                self.coverage["entries_seen"] += 1
                if _unsafe_path(member.orig_filename):
                    self.flag("unsafe_path", entry, "block")
                if member.flag_bits & 1:
                    self.error("encrypted_member", entry)
                    continue
                if member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    self.error("unsupported_compression", entry)
                    continue
                if member.filename.lower().endswith("/vbaproject.bin"):
                    self.flag("office_macro", entry)
                if member.file_size > max(1, member.compress_size) * self.limits.max_ratio:
                    self.flag("compression_ratio", entry)
                content = self.read(archive, member)
                if stat.S_ISLNK(member.external_attr >> 16):
                    if _unsafe_path(content.decode("utf-8", errors="replace")):
                        self.flag("unsafe_link", entry, "block")
                elif detect_type(content) == _EXECUTABLE:
                    disguised = _compare_hints(_EXECUTABLE, None, member.filename, None)
                    if disguised["extension"] == "mismatch":
                        self.flag("disguised_executable", entry, "block")
                    else:
                        self.flag("executable", entry)
                if member.is_dir():
                    inspected = True
                elif self.extract and office and member.filename.lower().endswith((".xml", ".rels")):
                    self.office_xml(content, entry)
                    inspected = True
                else:
                    inspected = self.inspect(content, depth + 1, entry)
                if inspected:
                    self.coverage["entries_inspected"] += 1

    def read(self, archive, member):
        self.check("max_member_bytes", member.file_size)
        self.check("max_expanded_bytes", self.coverage["expanded_bytes"] + member.file_size)
        out = io.BytesIO()
        with archive.open(member) as stream:
            while True:
                self.check("timeout_s", time.monotonic() - self.start)
                chunk = stream.read(65536)
                if not chunk:
                    break
                self.check("max_member_bytes", out.tell() + len(chunk))
                self.check("max_expanded_bytes", self.coverage["expanded_bytes"] + len(chunk))
                self.coverage["expanded_bytes"] += len(chunk)
                out.write(chunk)
        if out.tell() != member.file_size:
            raise ValueError("member size")
        return out.getvalue()

    def pdf(self, data, entry):
        from pypdf import PdfReader
        from pypdf.generic import IndirectObject

        reader = PdfReader(io.BytesIO(data), strict=True)
        if reader.is_encrypted:
            self.error("encrypted_pdf", entry)
            return

        # Walk reachable objects, never interpret scripts, render pages,
        # decompress embedded files or dereference links outside the document.
        pending, seen, labels = [reader.root_object], set(), set()
        while pending:
            self.check("timeout_s", time.monotonic() - self.start)
            obj = pending.pop()
            if isinstance(obj, IndirectObject):
                ref = (obj.idnum, obj.generation)
                if ref in seen:
                    continue
                seen.add(ref)
                obj = obj.get_object()
            if isinstance(obj, list):
                pending.extend(obj)
            elif isinstance(obj, dict):
                if self.extract and obj.get("/S") == "/URI":
                    self.text(obj.get("/URI"), entry, source="document_link")
                if "/JS" in obj or "/JavaScript" in obj or obj.get("/S") == "/JavaScript":
                    labels.add("pdf_script")
                if obj.get("/S") == "/Launch":
                    labels.add("pdf_launch")
                if "/EmbeddedFiles" in obj or "/EF" in obj or obj.get("/Type") == "/EmbeddedFile":
                    labels.add("pdf_embedded_file")
                pending.extend(obj.values())
        for label in sorted(labels):
            self.flag(label, entry)
        if self.extract:
            if "pdf_embedded_file" in labels:
                self.error("pdf_attachment_not_extracted", entry)
            for number, page in enumerate(reader.pages, 1):
                self.pages += 1
                self.check("max_document_pages", self.pages)
                self.check("timeout_s", time.monotonic() - self.start)
                self.text(page.extract_text(), entry, number)
                for image in page.images:
                    self.image(image.data, entry, number)
                    self.check("timeout_s", time.monotonic() - self.start)


def main():
    limits = FileLimits(**json.loads(sys.argv[1]))
    if sys.platform.startswith("linux"):
        import resource

        maximum = 768 * 1024 * 1024
        current, _ = resource.getrlimit(resource.RLIMIT_AS)
        if current == resource.RLIM_INFINITY or current > maximum:
            resource.setrlimit(resource.RLIMIT_AS, (maximum, maximum))
    inspector = _Inspector(limits, extract=sys.argv[2] == "1")
    try:
        inspector.inspect(sys.stdin.buffer.read(limits.max_input_bytes + 1))
    except _LimitReached:
        pass
    print(json.dumps((inspector.coverage, inspector.findings, inspector.parts)))


if __name__ == "__main__":
    main()
