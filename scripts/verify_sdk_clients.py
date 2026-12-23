"""Verify an installed SDK wheel and packed Node client against a local CPU service."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import runpy
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import wave
import zipfile
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "sdk"
PYTHON_PROJECT = SOURCE / "python" if (SOURCE / "python/pyproject.toml").is_file() else ROOT
REMOTE_SMOKE = PYTHON_PROJECT / "tests/remote_smoke.py"


def make_extras(workspace):
    from PIL import Image

    with wave.open(str(workspace / "tone.wav"), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x00\x10\x00\xf0" * 8000)
    frames = [Image.new("RGB", (128, 96), color) for color in ("navy", "green")]
    frames[0].save(
        workspace / "slides.gif",
        save_all=True,
        append_images=frames[1:],
        duration=500,
        loop=0,
    )
    with zipfile.ZipFile(workspace / "notes.zip", "w") as archive:
        archive.writestr("notes.txt", "Example document")
    (workspace / "photo.png").write_bytes(b"MZ")
    (workspace / "unknown.bin").write_bytes(b"\x00\xff")
    target = workspace / "scan-inputs-v1.json"
    shutil.copyfile(SOURCE / "typescript/tests/scan-inputs-v1.json", target)
    return target


def fingerprint(results):
    encoded = json.dumps(
        results, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def compare_replays(previous, current):
    """Compare complete responses on the same host, excluding only scan durations."""

    def indexed(reports):
        rows = reports if isinstance(reports, list) else [reports]
        by_bundle = {row["bundle"]: row for row in rows}
        if len(by_bundle) != len(rows) or not rows:
            raise ValueError("Expected one replay per bundle")
        return by_bundle

    before, after = indexed(previous), indexed(current)
    if before.keys() != after.keys():
        raise ValueError("Different bundles in replay")
    for bundle, report in after.items():
        if (
            not report["full_http_results_compared"]
            or not report["full_sha256"]
            or any(
                report.get(key) != before[bundle].get(key)
                for key in (
                    "full_sha256",
                    "full_http_results_compared",
                    "png_digests_compared",
                    "masking_format",
                )
            )
        ):
            raise ValueError(f"Changed responses for {bundle}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--image", help="An existing local CPU Docker image tag")
    target.add_argument(
        "--local-server",
        action="store_true",
        help="Start the installed API on loopback without Docker",
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path.home() / ".cache" / "notsosafety"
    )
    parser.add_argument(
        "--censor-dir",
        type=Path,
        help="Optionally include matching local CPU span packs",
    )
    parser.add_argument(
        "--bundles", choices=("nano", "small", "large"), nargs="+", default=["small"]
    )
    parser.add_argument(
        "--remote-python", type=Path, help="Also run in a base-only Python install"
    )
    parser.add_argument(
        "--compare",
        type=Path,
        help="Require identical response and PNG digests to a previous run on this host",
    )
    parser.add_argument(
        "--validate-schema",
        action="store_true",
        help="Check the HTTP fixture with jsonschema",
    )
    parser.add_argument(
        "--linux-clients",
        nargs="+",
        metavar="NODE_IMAGE",
        help="Replay HTTP inside the installed Linux image and each listed local Node.js image",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.linux_clients:
        if not args.image:
            parser.error("--linux-clients needs a local server --image")
        if len(set(args.linux_clients)) != len(args.linux_clients):
            parser.error("Use distinct local Node.js images")
    if args.compare and args.output and args.output.resolve() == args.compare.resolve():
        parser.error("Choose a separate output for the new replay")
    reports = [verify(args, bundle) for bundle in args.bundles]
    if args.compare:
        compare_replays(json.loads(args.compare.read_text(encoding="utf-8")), reports)
    result = json.dumps(
        reports[0] if len(reports) == 1 else reports, indent=2, allow_nan=False
    )
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)


@contextmanager
def local_server(
    bundle, cache=None, censor_dir=None, *, api_key=None, allow_overrides=False
):
    """Serve an offline wheel on a free loopback port and release it after use."""
    import socket
    import threading

    import uvicorn

    from notsosafety import Batching, Scanner
    from notsosafety.omni.server import create_app

    with (
        Scanner.from_pretrained(
            bundle,
            device="cpu",
            cache_dir=cache,
            local_files_only=True,
            censor_dir=censor_dir,
            batching=Batching(max_wait_ms=2),
        ) as scanner,
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock,
    ):
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        app = create_app(
            scanner,
            api_key=api_key,
            allow_overrides=allow_overrides or bool(api_key),
            allow_frames=bool(api_key),
        )
        config = uvicorn.Config(app, log_level="error", access_log=False, ws="none")
        server = uvicorn.Server(config)
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [sock]}, daemon=True
        )
        thread.start()
        try:
            limit = time.monotonic() + 15
            while not server.started:
                if time.monotonic() >= limit or not thread.is_alive():
                    raise RuntimeError("Local API unavailable")
                time.sleep(0.025)
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            thread.join(timeout=15)
            if thread.is_alive():
                raise RuntimeError("Local API failed to exit")


@contextmanager
def docker_server(run, args, cache, mount, server, bundle):
    container = run(
        "docker",
        "run",
        "--pull=never",
        "--rm",
        "-d",
        "-e",
        "NOTSOSAFETY_API_KEY",
        "-p",
        "127.0.0.1::8080",
        "-v",
        f"{cache}:/models:ro",
        *mount,
        args.image,
        *server,
        "--model",
        bundle,
        "--cache-dir",
        "/models",
        "--offline",
        "--device",
        "cpu",
        "--allow-overrides",
        "--allow-frames",
        "--batch-wait-ms",
        "2",
    )
    try:
        yield "http://" + run("docker", "port", container, "8080/tcp"), container
    finally:
        run("docker", "stop", "-t", "10", container)


def linux_clients(
    run,
    container,
    server_image,
    node_images,
    workspace,
    bundle,
    image,
    video,
    neural,
    reference,
):
    """Use the existing server network namespace and only generated read-only fixtures."""
    shutil.copyfile(REMOTE_SMOKE, workspace / "remote_smoke.py")
    endpoint = "http://127.0.0.1:8080"
    common = [endpoint, image.name, video.name, "--extra"]
    uid = workspace.stat().st_uid

    def invoke(tag, entrypoint, args):
        command = [
            "docker",
            "run",
            "--pull=never",
            "--rm",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--network",
            f"container:{container}",
            "--user",
            str(uid),
            "-w",
            "/fixtures",
            "-v",
            f"{workspace}:/fixtures:ro",
            "-e",
            "NOTSOSAFETY_API_KEY",
            "-e",
            "COMPARE_FULL_RESULTS",
            "--entrypoint",
            entrypoint,
            tag,
            *args,
        ]
        return run(*command, timeout=300)

    clients = []
    for i, tag in enumerate([server_image, *node_images]):
        # The Python HTTP fixture uses --censor-dir as a capability switch.
        # Clients never receive the server's weights or its model cache.
        if i == 0:
            executable = "python"
            params = [
                "-I",
                "-B",
                "remote_smoke.py",
                *common,
                "scan-inputs-v1.json",
                "--model",
                bundle,
            ]
            if neural:
                params.extend(["--censor-dir", "server-side"])
        else:
            executable = "node"
            params = ["smoke.mjs", *common]
            if neural:
                params.append("--neural")
        version_text = invoke(tag, executable, ["--version"])
        row = json.loads(invoke(tag, executable, params))
        if row != reference:
            raise RuntimeError(f"Linux HTTP results differ in {tag}")
        clients.append(
            {
                "image": tag,
                "runtime": version_text,
                "full_sha256": fingerprint(row["full"]),
            }
        )
    return clients


def verify(args, bundle):
    cache = args.cache_dir.resolve(strict=True)
    package = args.package.resolve(strict=True)
    environment = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "COMPARE_FULL_RESULTS": "1",
        "NOTSOSAFETY_API_KEY": secrets.token_hex(24),
    }
    with tempfile.TemporaryDirectory() as temporary:
        workspace = Path(temporary)

        def run(*command, timeout=60):
            return subprocess.run(
                command,
                cwd=workspace,
                check=True,
                timeout=timeout,
                env=environment,
                stdout=subprocess.PIPE,
                text=True,
            ).stdout.strip()

        (workspace / "package.json").write_text(
            '{"private":true,"type":"module"}', encoding="utf-8"
        )
        shutil.copyfile(
            SOURCE / "typescript/examples/smoke.mjs", workspace / "smoke.mjs"
        )
        run(
            "npm",
            "install",
            "--offline",
            "--ignore-scripts",
            "--no-audit",
            "--no-fund",
            str(package),
        )
        fixtures = runpy.run_path(str(ROOT / "scripts/benchmark_cpu_preview.py"))[
            "fixtures"
        ]
        image, video = fixtures(workspace)
        target = make_extras(workspace)
        mount, server, python_args, node_args = (
            [],
            [],
            ["--model", bundle, "--extra", target],
            ["--extra"],
        )
        if args.censor_dir:
            pack = args.censor_dir.resolve(strict=True)
            size = "base" if bundle == "large" else "small"
            files = ["encoder.onnx", "classifier.onnx", "censor.json"]
            config = json.loads(
                (pack / size / "censor.json").read_text(encoding="utf-8")
            )
            if config.get("format") == "notsosafety-text-censor/2":
                files.append("verifier.onnx")
            elif config.get("format") == "notsosafety-text-censor/3":
                files.append("exclusions.json")
            for name in files:
                source = (pack / size / name).resolve(strict=True)
                mount.extend(["-v", f"{source}:/censor/{size}/{name}:ro"])
            server = ["--censor-dir", "/censor"]
            python_args.extend(["--censor-dir", str(pack)])
            node_args.append("--neural")
        if args.local_server:
            service = local_server(
                bundle,
                cache,
                args.censor_dir,
                api_key=environment["NOTSOSAFETY_API_KEY"],
            )
        else:
            service = docker_server(run, args, cache, mount, server, bundle)
        with service as address:
            if args.local_server:
                url = address
            else:
                url, container = address
            with httpx.Client(base_url=url, trust_env=False, timeout=2) as client:
                for _ in range(60):
                    try:
                        if client.get("/health").status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(0.5)
                else:
                    raise RuntimeError("Test service did not start")
                if client.post("/v1/plan", json={}).status_code != 401:
                    raise RuntimeError("Missing API key was accepted")
            python = run(
                sys.executable,
                "-I",
                "-B",
                REMOTE_SMOKE,
                url,
                image,
                video,
                "--local",
                *(["--validate-schema"] if args.validate_schema else []),
                "--cache-dir",
                cache,
                *python_args,
                timeout=420,
            )
            node = run("node", "smoke.mjs", url, image, video, *node_args, timeout=180)
            if json.loads(python) != json.loads(node):
                raise RuntimeError("Node.js and Python results differ")
            report = json.loads(python)
            if args.remote_python:
                executable = args.remote_python.absolute()
                remote_version = run(
                    executable,
                    "-I",
                    "-B",
                    "-c",
                    "import importlib.util as u; from importlib.metadata import version; "
                    "assert all(u.find_spec(n) is None for n in ('numpy','onnxruntime','torch','PIL','tokenizers')); "
                    "print(version('notsosafety'))",
                )
                base = run(
                    executable,
                    "-I",
                    "-B",
                    REMOTE_SMOKE,
                    url,
                    image,
                    video,
                    *python_args,
                    timeout=300,
                )
                if json.loads(base) != report:
                    raise RuntimeError("Base-only Python client differs")
            extra_clients = {}
            if args.linux_clients:
                extra_clients["linux_http_clients"] = linux_clients(
                    run,
                    container,
                    args.image,
                    args.linux_clients,
                    workspace,
                    bundle,
                    image,
                    video,
                    args.censor_dir is not None,
                    report,
                )
            return {
                **extra_clients,
                "server": "installed" if args.local_server else "docker",
                "local_python_version": version("notsosafety"),
                **(
                    {"remote_python_version": remote_version}
                    if args.remote_python
                    else {}
                ),
                "full_sha256": fingerprint(report["full"]),
                "schema_validated": args.validate_schema,
                "base_only_python": bool(args.remote_python),
                "full_http_results_compared": len(report["full"]),
                "png_digests_compared": sum(len(r["png"]) for r in report["full"]),
                "neural_pack": bool(args.censor_dir),
                **({"masking_format": config["format"]} if args.censor_dir else {}),
                **report["summary"],
            }


if __name__ == "__main__":
    main()
