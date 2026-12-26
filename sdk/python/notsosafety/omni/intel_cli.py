"""Local tools for signing, serving and installing reputation snapshots."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

from .intelligence import OFFICIAL_FEED_URL, OFFICIAL_PUBLIC_KEY


def add_commands(parent):
    group = parent.add_parser(
        "intelligence", help="Publish and install signed reputation updates"
    )
    operations = group.add_subparsers(dest="operation", required=True)
    keygen = operations.add_parser(
        "keygen", help="Create an owner-only signing key and print the public pin"
    )
    keygen.add_argument("--private-key", type=Path, required=True)
    publish = operations.add_parser(
        "publish", help="Build a signed release in a dedicated directory"
    )
    publish.add_argument("--private-key", type=Path, required=True)
    publish.add_argument("--curated", type=Path, required=True)
    publish.add_argument("--output", type=Path, required=True)
    source = publish.add_mutually_exclusive_group(required=True)
    source.add_argument("--phishdestroy-file", type=Path)
    source.add_argument(
        "--phishdestroy",
        action="store_true",
        help="Download the primary list in connected mode",
    )
    publish.add_argument(
        "--approve-change",
        action="store_true",
        help="Accept an unusual count for one supervised release",
    )
    serve = operations.add_parser(
        "serve", help="Read-only distribution server. Terminate TLS at your proxy"
    )
    serve.add_argument("--directory", type=Path, required=True)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8090)
    sync = operations.add_parser("sync", help="Verify and install a signed release")
    source = sync.add_mutually_exclusive_group(required=False)
    source.add_argument("--directory", type=Path)
    source.add_argument(
        "--url",
        help=f"Trusted HTTPS service base URL (default: {OFFICIAL_FEED_URL})",
    )
    verify = operations.add_parser(
        "verify", help="Check the installed database against its signature offline"
    )
    for command in (verify, sync):
        command.add_argument("--reputation-db", type=Path)
        command.add_argument("--cache-dir", type=Path)
    for command in (sync, serve, verify):
        command.add_argument(
            "--public-key",
            help="Pinned Ed25519 public key in hexadecimal (defaults to NOTSOSAFETY_INTEL_PUBLIC_KEY or built-in official pin)",
        )
    for command in (publish, sync):
        command.add_argument(
            "--network", choices=("offline", "local", "connected"), default="local"
        )
        command.add_argument(
            "--interval",
            type=int,
            help="Repeat in foreground every 300 to 43200 seconds",
        )


def create_distribution(directory, public_key):
    """Serve only the signed manifest, attribution and digest-addressed public data."""
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse, Response

    from .intelligence import MANIFEST_LIMIT, checksum, read_limited, verify_manifest

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    folder = Path(directory).resolve()

    def release():
        try:
            data = read_limited(folder / "manifest.json", MANIFEST_LIMIT)
            doc = verify_manifest(data, public_key)
            return data, doc
        except Exception:  # noqa: BLE001 - do not return paths or untrusted content
            raise HTTPException(503, "Release unavailable") from None

    def checked_chunk(digest):
        path = folder / (digest + ".bin")
        if path.is_symlink() or not path.is_file():
            raise HTTPException(404)
        try:
            data = read_limited(path, 32_000_000)
            if checksum(data) == digest:
                return data
        except (ValueError, OSError):
            pass
        raise HTTPException(503, "Corrupt data")

    @app.get("/ready")
    def ready():
        _, doc = release()
        try:
            for digest, _ in [*doc["parts"], (doc["curated"], 0)]:
                checked_chunk(digest)
        except HTTPException:
            raise HTTPException(503, "Release incomplete") from None
        return JSONResponse(
            {"ready": True, "issued": doc["issued"], "expires": doc["expires"]}
        )

    @app.get("/manifest.json")
    def manifest():
        return Response(
            release()[0],
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/LICENSE")
    def license_text():
        return Response(release()[1]["license"], media_type="text/plain")

    @app.get("/{filename}")
    def chunk(filename: str):
        if not re.fullmatch(r"[a-f0-9]{64}\.bin", filename):
            raise HTTPException(404)
        return Response(
            checked_chunk(filename[:-4]),
            media_type="application/octet-stream",
            headers={"Cache-Control": "public, max-age=86400, immutable"},
        )

    return app


def _resolve_pin(args):
    pin = getattr(args, "public_key", None)
    if pin is None:
        pin = os.environ.get("NOTSOSAFETY_INTEL_PUBLIC_KEY") or OFFICIAL_PUBLIC_KEY
    return pin


def _once(args):
    if args.operation == "keygen":
        from .intel_publisher import generate_key

        return {"public_key": generate_key(args.private_key)}
    pin = _resolve_pin(args)
    if args.operation == "serve":
        import uvicorn

        uvicorn.run(
            create_distribution(args.directory, pin),
            host=args.host,
            port=args.port,
            access_log=False,
        )
        return None
    if args.operation == "publish":
        from .intel_publisher import publish

        return publish(
            output=args.output,
            private_key=args.private_key,
            curated=args.curated,
            phishdestroy_file=args.phishdestroy_file,
            network=args.network,
            approve_change=args.approve_change,
        )
    from .intelligence import synchronize, verify_database
    from .reputation import ReputationDatabase, database_path

    database = ReputationDatabase(args.reputation_db or database_path(args.cache_dir))
    if args.operation == "verify":
        return verify_database(database, pin)
    url = args.url if args.directory is None else None
    if args.directory is None and url is None:
        url = OFFICIAL_FEED_URL
    return synchronize(
        database,
        public_key=pin,
        network=args.network,
        directory=args.directory,
        url=url,
    )


def run(args):
    interval = getattr(args, "interval", None)
    pin = _resolve_pin(args) if hasattr(args, "public_key") else None
    uses_url = (
        args.operation == "sync" and args.directory is None
    ) or bool(getattr(args, "url", None))
    if (
        interval is not None
        and (not 300 <= interval <= 43200 or getattr(args, "approve_change", False))
        or (getattr(args, "phishdestroy", False) and args.network != "connected")
        or (uses_url and args.network == "offline")
        or (
            hasattr(args, "public_key")
            and (not isinstance(pin, str) or not re.fullmatch("[0-9a-f]{64}", pin))
        )
    ):
        print(
            "Invalid update settings. Check mode, public pin and interval.",
            file=sys.stderr,
        )
        return 2
    try:
        while True:
            try:
                report = _once(args)
                if report is not None:
                    print(json.dumps(report), flush=True)
                code = 0
            except ImportError:
                print(
                    "Install the links extra and the server extra if serving.",
                    file=sys.stderr,
                )
                return 2
            except Exception as exc:  # noqa: BLE001 - redact credentials, provider responses and private paths
                print(
                    f"Intelligence {args.operation} failed ({type(exc).__name__})",
                    file=sys.stderr,
                    flush=True,
                )
                code = 1
            if interval is None:
                return code
            time.sleep(interval)
    except KeyboardInterrupt:
        return 0
