"""Build a signed NotSoSafety reputation release and publish it atomically to R2.

Uploads new content-addressed <sha256>.bin chunks first, LICENSE next, and
manifest.json last so concurrent sync clients never observe missing chunks.
Prunes unreferenced .bin chunks older than --prune-hours afterwards.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import json
import os
import re
import sys
import tempfile
from pathlib import Path

from notsosafety.omni.intel_publisher import LICENSE, publish

_CHUNK_RE = re.compile(r"^[a-f0-9]{64}\.bin$")


def _load_private_key(path_arg: Path | None, env_name: str) -> bytes:
    if path_arg is not None:
        raw = path_arg.read_bytes()
    else:
        raw_text = os.environ.get(env_name, "").strip()
        if not raw_text:
            raise ValueError(f"Set --private-key or environment variable {env_name}")
        if re.fullmatch(r"[0-9a-fA-F]{64}", raw_text):
            raw = bytes.fromhex(raw_text)
        else:
            raw = base64.b64decode(raw_text, validate=True)
    if len(raw) != 32:
        raise ValueError("Expected a 32-byte raw Ed25519 private key")
    return raw


def _existing_objects(client, bucket: str) -> dict[str, datetime.datetime]:
    existing: dict[str, datetime.datetime] = {}
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket):
        for item in page.get("Contents", ()):
            existing[item["Key"]] = item["LastModified"]
    return existing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curated", type=Path, required=True)
    parser.add_argument("--private-key", type=Path, help="Path to 32-byte raw Ed25519 private key")
    parser.add_argument(
        "--private-key-env",
        default="NSS_INTEL_PRIVATE_KEY",
        help="Environment variable with hex or base64 32-byte Ed25519 private key",
    )
    parser.add_argument("--phishdestroy-file", type=Path, help="Optional local PhishDestroy list instead of download")
    parser.add_argument("--approve-change", action="store_true")
    parser.add_argument("--prune-hours", type=float, default=24.0)
    parser.add_argument("--dry-run", action="store_true", help="Build and verify locally without uploading to R2")
    args = parser.parse_args(argv)

    key_bytes = _load_private_key(args.private_key, args.private_key_env)
    with tempfile.TemporaryDirectory(prefix="nss-feed-") as tmp:
        root = Path(tmp)
        key_path = root / "signing.key"
        with os.fdopen(os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
            handle.write(key_bytes)
        out_dir = root / "catalog"
        report = publish(
            output=out_dir,
            private_key=key_path,
            curated=args.curated,
            phishdestroy_file=args.phishdestroy_file,
            network="offline" if args.phishdestroy_file else "connected",
            approve_change=args.approve_change,
        )
        key_path.unlink(missing_ok=True)

        manifest_bytes = (out_dir / "manifest.json").read_bytes()
        manifest = json.loads(manifest_bytes.decode("utf-8"))["signed"]
        referenced = {f"{digest}.bin" for digest, _ in manifest["parts"]}
        referenced.add(f"{manifest['curated']}.bin")

        if args.dry_run:
            print(json.dumps({"dry_run": True, "chunks": len(referenced), **report}), flush=True)
            return 0

        import boto3

        endpoint = os.environ["R2_ENDPOINT"]
        bucket = os.environ["R2_BUCKET"]
        client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
            aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
            region_name="auto",
        )

        existing = _existing_objects(client, bucket)
        uploaded = 0
        for name in sorted(referenced):
            if name in existing:
                continue
            client.put_object(
                Bucket=bucket,
                Key=name,
                Body=(out_dir / name).read_bytes(),
                ContentType="application/octet-stream",
                CacheControl="public, max-age=31536000, immutable, no-transform",
            )
            uploaded += 1

        client.put_object(
            Bucket=bucket,
            Key="LICENSE",
            Body=LICENSE.encode("utf-8"),
            ContentType="text/plain; charset=utf-8",
            CacheControl="public, max-age=3600, no-transform",
        )
        client.put_object(
            Bucket=bucket,
            Key="manifest.json",
            Body=manifest_bytes,
            ContentType="application/json",
            CacheControl="no-store, no-transform",
        )

        cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=args.prune_hours)
        pruned = 0
        for key, modified in existing.items():
            if _CHUNK_RE.fullmatch(key) and key not in referenced and modified < cutoff:
                client.delete_object(Bucket=bucket, Key=key)
                pruned += 1

        print(
            json.dumps({"uploaded_chunks": uploaded, "pruned_chunks": pruned, "chunks": len(referenced), **report}),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
