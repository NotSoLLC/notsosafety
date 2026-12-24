"""Build Python and Node.js distributions locally from the SDK source archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON_SDK = ROOT / "sdk/python"
TYPESCRIPT_SDK = ROOT / "sdk/typescript"
# Exact bytes of https://www.apache.org/licenses/LICENSE-2.0.txt
APACHE_LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"


def run(*args, cwd=ROOT):
    subprocess.run(
        args,
        cwd=cwd,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "UV_COMPILE_BYTECODE": "0"},
        check=True,
    )


def verify_install(artifact, folder, version):
    """Test the artifact outside the source tree without installing any ML extras."""
    venv = folder / "env"
    folder.mkdir()
    run("uv", "venv", "--python", sys.executable, venv, cwd=folder)
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run(
        "uv",
        "pip",
        "install",
        "--python",
        python,
        artifact,
        "pytest",
        "jsonschema",
        cwd=folder,
    )
    run("uv", "pip", "check", "--python", python, cwd=folder)
    run(
        python,
        "-I",
        "-B",
        "-c",
        "from importlib.metadata import version; from importlib.util import find_spec; "
        "import sys; assert version('notsosafety') == sys.argv[1]; "
        "assert not any(find_spec(name) for name in ('torch', 'onnxruntime', 'tokenizers'))",
        version,
        cwd=folder,
    )
    run(
        python,
        "-I",
        "-B",
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        PYTHON_SDK / "tests/test_remote.py",
        PYTHON_SDK / "tests/test_sdk_schema.py",
        cwd=folder,
    )


def verify_tarball(npm, package, node, consumer):
    """Exercise the installed client and its types without registry access."""
    consumer.mkdir()
    (consumer / "package.json").write_text('{"private":true,"type":"module"}', encoding="utf-8")
    for path in (
        node / "tests/client.test.mjs",
        node / "tests/comparison.test.ts",
        *node.glob("tests/*.json"),
        TYPESCRIPT_SDK / "examples/quickstart.ts",
    ):
        shutil.copyfile(path, consumer / path.name)
    run(npm, "install", "--offline", "--ignore-scripts", "--no-audit", "--no-fund", package, cwd=consumer)
    run("node", "--test", "client.test.mjs", cwd=consumer)
    run(
        "node",
        node / "node_modules/typescript/bin/tsc",
        "--strict",
        "--noEmit",
        "--module",
        "NodeNext",
        "--target",
        "ES2022",
        "--typeRoots",
        node / "node_modules/@types",
        "quickstart.ts",
        "comparison.test.ts",
        cwd=consumer,
    )


def build(destination):
    destination = Path(destination).resolve()
    metadata = PYTHON_SDK / "pyproject.toml"
    if not metadata.is_file() or not (TYPESCRIPT_SDK / "package-lock.json").is_file():
        raise ValueError("Run from the standalone NotSoSafety SDK source archive")
    if destination.exists():
        raise FileExistsError("Choose a new output directory")
    npm = shutil.which("npm")
    if not npm:
        raise RuntimeError("Install Node.js and npm before building")
    package = json.loads((TYPESCRIPT_SDK / "package.json").read_text(encoding="utf-8"))
    lock = json.loads((TYPESCRIPT_SDK / "package-lock.json").read_text(encoding="utf-8"))
    if (
        package["name"] != "notsosafety"
        or not package["version"] == lock["version"] == lock["packages"][""]["version"]
    ):
        raise ValueError("Check package metadata and lock file")
    if hashlib.sha256((ROOT / "LICENSE").read_bytes()).hexdigest() != APACHE_LICENSE_SHA256:
        raise ValueError("Use the original Apache License 2.0 text with LF line endings")
    for name in ("LICENSE", "NOTICE"):
        original = (ROOT / name).read_bytes()
        if any((sdk / name).read_bytes() != original for sdk in (PYTHON_SDK, TYPESCRIPT_SDK)):
            raise ValueError(f"Conflicting {name} files")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        folder = Path(work)
        out = folder / "artifacts"
        run("uv", "build", "--out-dir", out, cwd=PYTHON_SDK)
        (wheel,) = out.glob("notsosafety-*.whl")
        (sdist,) = out.glob("notsosafety-*.tar.gz")
        run(sys.executable, "-B", "-m", "twine", "check", "--strict", wheel, sdist)
        version = re.search(r'^version = "([^"]+)"', metadata.read_text(encoding="utf-8"), re.MULTILINE)[1]
        verify_install(wheel, folder / "wheel", version)
        verify_install(sdist, folder / "source", version)

        node = folder / "typescript"
        node.mkdir()
        for item in (
            "package.json",
            "package-lock.json",
            "tsconfig.json",
            "LICENSE",
            "NOTICE",
            "README.md",
        ):
            shutil.copyfile(TYPESCRIPT_SDK / item, node / item)
        for item in ("src", "tests"):
            shutil.copytree(TYPESCRIPT_SDK / item, node / item)
        run(npm, "ci", "--ignore-scripts", "--no-audit", "--no-fund", cwd=node)
        run(npm, "test", cwd=node)
        run(npm, "pack", "--ignore-scripts", "--pack-destination", out, cwd=node)
        tarball = out / f"notsosafety-{package['version']}.tgz"
        verify_tarball(npm, tarball, node, folder / "consumer")
        release = folder / "release"
        release.mkdir()
        checksums = []
        for path in sorted((wheel, sdist, tarball)):
            checksums.append(
                f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
            )
            shutil.move(path, release / path.name)
        (release / "SHA256SUMS").write_text(
            "".join(checksums), encoding="utf-8", newline="\n"
        )
        release.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="New directory for the verified files",
    )
    build(parser.parse_args().output)
