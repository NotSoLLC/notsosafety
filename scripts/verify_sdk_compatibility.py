"""Replay both sets of installed Python and Node.js clients against both CPU services."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path

REPLAY = Path(__file__).with_name("verify_sdk_clients.py").resolve()
RESULT_FIELDS = ("bundle", "full_http_results_compared", "png_digests_compared", "full_sha256")


@dataclass(frozen=True)
class Release:
    service: Path
    client: Path
    package: Path
    python_version: str
    node_version: str


def run(*args, cwd):
    subprocess.run(
        args,
        cwd=cwd,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "UV_COMPILE_BYTECODE": "0"},
        check=True,
    )


def install(directory, workspace):
    (wheel,) = directory.glob("notsosafety-*.whl")
    (package,) = directory.glob("notsosafety-*.tgz")
    checksums = (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for path in (wheel, package):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if f"{digest}  {path.name}" not in checksums:
            raise ValueError(f"Missing or incorrect checksum for {path.name}")
    with tarfile.open(package, "r:gz") as archive:
        metadata = json.load(archive.extractfile("package/package.json"))
    if (
        metadata["name"] != "notsosafety"
        or package.name != f"notsosafety-{metadata['version']}.tgz"
    ):
        raise ValueError(f"Unexpected npm package {package.name}")

    workspace.mkdir()

    def environment(name, *requirements):
        prefix = workspace / name
        python = prefix / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        run("uv", "venv", "--python", sys.executable, prefix, cwd=workspace)
        run("uv", "pip", "install", "--python", python, *requirements, cwd=workspace)
        run("uv", "pip", "check", "--python", python, cwd=workspace)
        return python

    return Release(
        environment("server", f"{wheel}[standard,server]", "jsonschema"),
        environment("client", wheel),
        package,
        wheel.name.split("-")[1],
        metadata["version"],
    )


def matrix(args, workspace):
    cache = args.cache_dir.resolve(strict=True)
    releases = [
        install(directory.resolve(strict=True), workspace / name)
        for name, directory in (("baseline", args.baseline), ("candidate", args.candidate))
    ]
    baseline, candidate = releases
    if (
        baseline.python_version == candidate.python_version
        or baseline.node_version == candidate.node_version
    ):
        raise ValueError("Supply two distinct Python and Node.js releases")

    rows = []
    reference = workspace / "0.json"
    for server in releases:
        for client in releases:
            report = workspace / f"{len(rows)}.json"
            run(
                server.service,
                "-I",
                "-B",
                REPLAY,
                "--local-server",
                "--cache-dir",
                cache,
                "--package",
                client.package,
                "--remote-python",
                client.client,
                "--validate-schema",
                "--bundles",
                *args.bundles,
                "--output",
                report,
                *(["--compare", reference] if rows else []),
                cwd=workspace,
            )
            result = json.loads(report.read_text(encoding="utf-8"))
            results = result if isinstance(result, list) else [result]
            if [item["bundle"] for item in results] != args.bundles:
                raise ValueError("Missing or unexpected bundle in replay")
            for item in results:
                if (
                    item["local_python_version"] != server.python_version
                    or item["remote_python_version"] != client.python_version
                    or not item["schema_validated"]
                    or item["full_http_results_compared"] != 17
                    or item["png_digests_compared"] != 2
                ):
                    raise ValueError("Unexpected installation or incomplete replay")
            rows.append(
                {
                    "server": server.python_version,
                    "python": client.python_version,
                    "node": client.node_version,
                    "results": [{key: item[key] for key in RESULT_FIELDS} for item in results],
                }
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache/notsosafety")
    parser.add_argument("--bundles", nargs="+", choices=("nano", "small", "large"), default=["small"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        result = json.dumps(matrix(args, Path(directory)), indent=2)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)
