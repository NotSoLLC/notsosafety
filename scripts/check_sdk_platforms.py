"""Resolve SDK dependencies for supported CPython targets without installing or running drivers."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON_PROJECT = ROOT / "sdk/python" if (ROOT / "sdk/python/pyproject.toml").is_file() else ROOT

TARGETS = {
    "x86_64-manylinux_2_28": ("cuda", "onnxruntime-gpu"),
    "x86_64-pc-windows-msvc": ("directml", "onnxruntime-directml"),
    "aarch64-apple-darwin": ("coreml", "onnxruntime"),
}


def resolve(platform, python, extra, runtime):
    env = dict(os.environ, UV_COMPILE_BYTECODE="0", PYTHONDONTWRITEBYTECODE="1")
    if platform.endswith("-darwin"):
        env["MACOSX_DEPLOYMENT_TARGET"] = "14.0"
    requirements = subprocess.run(
        [
            "uv",
            "pip",
            "compile",
            "pyproject.toml",
            "--no-python-downloads",
            "--python-platform",
            platform,
            "--python-version",
            python,
            "--only-binary",
            ":all:",
            "--extra",
            extra,
            "--extra",
            "server",
        ],
        cwd=PYTHON_PROJECT,
        env=env,
        timeout=180,
        text=True,
        check=False,
        capture_output=True,
    )
    if requirements.returncode:
        raise RuntimeError(f"Could not resolve {platform} {python} {extra} with uv")
    packages = dict(re.findall(r"^([\w.-]+)==(\S+)", requirements.stdout, re.MULTILINE))
    providers = {name for name in packages if name.startswith("onnxruntime")}
    if providers != {runtime}:
        raise ValueError(f"Unexpected provider set {providers} for {platform} {python} {extra}")
    return {
        "target": platform,
        "python": python,
        "extra": extra,
        "runtime": runtime,
        "version": packages[runtime],
        "qr_decoder": packages["zxing-cpp"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    reports = []
    for platform, (extra, runtime) in TARGETS.items():
        for python in ("3.10", "3.11", "3.12", "3.13"):
            reports.append(resolve(platform, python, "standard", "onnxruntime"))
            if extra != "coreml" or python != "3.10":
                reports.append(resolve(platform, python, extra, runtime))
    result = {
        "method": "uv wheel-only dependency resolution with server extra",
        "hardware_tested": False,
        "macos_target": "14.0",
        "resolutions": reports,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
