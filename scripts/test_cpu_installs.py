"""Exercise a built wheel in fresh environments, with no network during scans.

Install uv and put ffmpeg and ffprobe on PATH. Use a prefetched Small cache,
a card with readable writing and a short video that has sound and visible text.

    PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/test_cpu_installs.py \
        --wheel dist/notsosafety-*.whl --cache-dir ~/.cache/notsosafety \
        --image card.png --video clip.mp4

Use --offline to also prohibit uv downloads, or --extras base files text to
run a subset. The malware case injects a test provider and needs no daemon.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import wave
import zipfile
from pathlib import Path

EXTRAS = (
    "base",
    "files",
    "files,malware",
    "links",
    "text",
    "audio",
    "vision",
    "hazards",
    "video",
    "ocr",
    "standard",
)
ML = {"PIL", "numpy", "onnxruntime", "rapidocr", "cv2", "tokenizers"}


def _no_network(*args, **kwargs):
    raise AssertionError("Unexpected network access during an offline check")


def _payload(extra, image, video):
    options = {}
    text = value = None
    selection = extra
    if extra == "base":
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr("sample.txt", "Hello")
        selection, value = "file_safety", buf.getvalue()
    elif extra == "files":
        from pypdf import PdfWriter

        buf = io.BytesIO()
        doc = PdfWriter()
        doc.add_blank_page(100, 100)
        doc.write(buf)
        selection, value = "file_safety", buf.getvalue()
    elif extra == "files,malware":
        selection, value = "malware", b"example"
        options["malware_provider"] = lambda data: {"verdict": "clean"}
    elif extra == "links":
        text = "https://example.test/private"
        options["link_provider"] = {"example.test": "malicious"}
    elif extra == "text":
        text = "A walk in the park."
    elif extra == "audio":
        buf = io.BytesIO()
        with wave.open(buf, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes(bytes(16000 * 2 * 5))
        selection, value = "audio_events", buf.getvalue()
    elif extra == "video":
        selection, value = "client_crasher", video
    elif extra in {"vision", "ocr", "hazards"}:
        value = image
    elif extra == "standard":
        selection, value = None, video
    return selection, value, text, options


def _check(extra, cache_dir, image, video):
    socket.getaddrinfo = socket.create_connection = socket.socket.connect = _no_network
    import notsosafety
    from notsosafety import Checks, Scanner

    assert Path(notsosafety.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    assert ML.isdisjoint(sys.modules), "A plain import loaded an optional runtime"
    selection, value, text, options = _payload(extra, image, video)
    if selection:
        options["checks"] = Checks.only(selection)
    with Scanner.from_pretrained(
        "small", cache_dir=cache_dir, device="cpu", network="connected" if extra == "files,malware" else "offline", **options
    ) as scanner:
        scanner.prefetch()
        result = scanner.scan(value, text=text)
        ran = {k for k, v in result.coverage.items() if v["status"] == "ran"}
        print(f"{extra}: {result.decision} ({', '.join(sorted(ran))})", flush=True)
        assert result.decision != "incomplete" and not result.errors, result.errors
        if extra == "standard":
            assert {"audio_events", "vision", "ocr", "text", "file_safety"} <= ran
        elif extra == "hazards":
            assert {"client_crasher", "qr_code"} <= ran
        else:
            assert selection in ran
        if extra == "links":
            assert result.decision == "block"
        if extra in {"base", "files", "files,malware", "links"}:
            assert ML.isdisjoint(sys.modules), "A standalone check loaded an optional runtime"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--python", default="3.12")
    parser.add_argument("--extras", choices=EXTRAS, nargs="+", default=EXTRAS)
    parser.add_argument("--offline", action="store_true", help="Disable downloads by uv during installation")
    args = parser.parse_args()
    paths = [p.resolve(strict=True) for p in (args.cache_dir, args.image, args.video)]
    wheel = args.wheel.resolve(strict=True).as_uri()
    uv = ["uv", "--no-config", "--quiet"]
    if args.offline:
        uv.append("--offline")
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", UV_COMPILE_BYTECODE="0")
    for extra in args.extras:
        with tempfile.TemporaryDirectory(prefix="sdk-install-") as temporary:
            env = Path(temporary) / "env"
            scripts = env / ("Scripts" if os.name == "nt" else "bin")
            python = scripts / ("python.exe" if os.name == "nt" else "python")
            cli = scripts / ("notsosafety.exe" if os.name == "nt" else "notsosafety")

            def run(*command):
                return subprocess.run(command, cwd=temporary, check=True, stdout=subprocess.PIPE).stdout

            run(*uv, "venv", "--python", args.python, env)
            suffix = "" if extra == "base" else f"[{extra}]"
            run(*uv, "pip", "install", "--python", python, f"notsosafety{suffix} @ {wheel}")
            plan = json.loads(run(cli, "plan", "--offline", "--only", "file_safety"))
            assert plan["checks"] == ["file_safety"]
            subprocess.run(
                [python, "-I", "-B", Path(__file__).resolve(), "--check", extra, *paths],
                cwd=temporary,
                check=True,
            )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check"]:
        _check(sys.argv[2], *map(Path, sys.argv[3:]))
    else:
        main()
