"""Run against a test server with overrides and frames enabled. Compare with examples/smoke.mjs."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path

from notsosafety import AsyncScanner, Policy, ScanInput, Scanner

MESSAGE = "A walk in the park."
CAPTION = "A picture."
# Exercise the frame transport even on a harmless test video.
POLICIES = [
    "relaxed",
    "strict",
    Policy("frames", thresholds={"vision/violence/gore": 0}),
]
FRAMES = {
    "policies": POLICIES,
    "min_frames": 1,
    "max_frames": 2,
    "return_flagged_frames": True,
}


MASK = {
    "text": "Contact hello@example.org from 192.0.2.23",
    "censor": ["ip_address"],
    "rescan_censored": True,
}
ITEMS = [
    ScanInput(text=MESSAGE, policy="relaxed"),
    ScanInput(text="Second message.", policy="strict"),
]


def inputs(args):
    rows = [*ITEMS, args.image.read_bytes()]
    if args.extra:
        data = json.loads(args.extra.read_text(encoding="utf-8"))
        for item in data["items"]:
            if isinstance(item.get("policy"), dict):
                item["policy"] = Policy(**item["policy"])
            if name := item.get("filename"):
                if name not in {
                    "tone.wav",
                    "slides.gif",
                    "notes.zip",
                    "photo.png",
                    "unknown.bin",
                }:
                    raise ValueError("Expected a generated attachment")
                item["value"] = (args.image.parent / name).read_bytes()
            rows.append(ScanInput(**item))
    return rows


def full(result):
    value = result.to_dict()
    value.pop("timings")
    return {
        "result": value,
        "png": [hashlib.sha256(f.buffer).hexdigest() for f in result.flagged_frames],
    }


def disabled_prompt(plan):
    # Security checks can inspect prompts independently of the text classifier.
    checks = {"text", "secrets", "impersonation", "links"}
    return {"text": "Disabled check", "disable": sorted(checks.intersection(plan["checks"]))}


def summary(result):
    if result.errors:
        assert (
            result.decision == "incomplete"
            and result.errors[0].reason == "unsupported_format"
        )
    for frame in result.flagged_frames:
        assert frame.buffer.startswith(b"\x89PNG\r\n\x1a\n")
        assert all(hit.frame == frame.frame for hit in frame.flagged)
    return {
        "decision": result.decision,
        "policy": result.settings.policy,
        "kind": result.media.kind,
        "errors": [e.reason for e in result.errors],
        "sources": sorted(result.by_source),
        "revision": result.settings.policy_revision,
        "ran": sorted(k for k, v in result.coverage.items() if v.status == "ran"),
        "flags": sorted({hit.label for hit in result.flagged}),
        "frames": [
            [f.frame, f.timestamp_s, f.flagged_indices] for f in result.flagged_frames
        ],
    }


def normalized(plan, single, batch, policies, masked, incomplete):
    if len(batch) > 3:
        assert len(batch) == 11
        assert (
            batch[4].decision == "review"
            and batch[4].flagged[0].threshold_origin == "source"
        )
        assert (
            batch[5].decision == "block"
            and batch[5].flagged[0].threshold_origin == "request"
        )
        assert (
            batch[6].coverage.audio_events.status == "ran"
            and batch[6].coverage.audio_jumpscare.status == "disabled"
        )
        assert (
            batch[7].media.kind == "animation"
            and batch[7].coverage.vision.status == "ran"
        )
        assert batch[8].coverage.file_safety.verdict == "clean"
        assert (
            batch[9].decision == "block"
            and batch[9].coverage.file_safety.verdict == "suspicious"
        )
        assert (
            batch[10].decision == "incomplete"
            and batch[10].coverage.text.status == "ran"
        )
    assert policies["frames"].flagged_frames, "Expected at least one flagged frame"
    assert (
        masked.coverage.censor.status == "ran"
        and "192.0.2.23" not in masked.censored_text
    )
    assert masked.rescan.status == "ran"
    assert incomplete.decision == "incomplete"
    assert incomplete.errors == [{"stage": "scan", "reason": "no_applicable_checks"}]
    assert all(item.status != "ran" for item in incomplete.coverage.values())
    return {
        "full": [
            full(r) for r in [single, *batch, *policies.values(), masked, incomplete]
        ],
        "summary": {
            "bundle": plan["bundle"],
            "mask": sorted(masked.censorship.censored),
            "incomplete": incomplete.decision,
            "checks": sorted(plan["checks"]),
            "single": summary(single),
            "batch": [summary(item) for item in batch],
            "policies": {name: summary(item) for name, item in policies.items()},
        },
    }


def sync_scan(scanner, args):
    with scanner:
        plan = scanner.plan()
        return normalized(
            plan,
            scanner.scan(args.image, text=CAPTION),
            scanner.scan_batch(inputs(args), policy="standard"),
            scanner.scan_policies(args.video, **FRAMES),
            scanner.scan(**MASK),
            scanner.scan(**disabled_prompt(plan)),
        )


async def async_scan(scanner, args):
    async with scanner:
        plan = await scanner.plan()
        return normalized(
            plan,
            await scanner.scan(args.image, text=CAPTION),
            await scanner.scan_batch(inputs(args), policy="standard"),
            await scanner.scan_policies(args.video, **FRAMES),
            await scanner.scan(**MASK),
            await scanner.scan(**disabled_prompt(plan)),
        )


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("image", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("--censor-dir", type=Path)
    parser.add_argument("--extra", type=Path, help="Generated fixture manifest")
    parser.add_argument(
        "--validate-schema",
        action="store_true",
        help="Validate API results with jsonschema",
    )
    parser.add_argument(
        "--local", action="store_true", help="Compare both local Python clients too"
    )
    parser.add_argument("--model", default="small")
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    remote = {
        "base_url": args.url,
        "api_key": os.environ.get("NOTSOSAFETY_API_KEY"),
        "timeout": 180.0,
    }
    if args.censor_dir:
        MASK["censor"].append("email")
    expected = sync_scan(Scanner.remote(**remote), args)
    assert expected["summary"]["bundle"] == args.model
    if args.validate_schema:
        from jsonschema import Draft202012Validator

        project = Path(__file__).resolve().parents[1]
        source = project.parents[1] if project.parts[-2:] == ("sdk", "python") else project / "sdk"
        schema = json.loads(
            (source / "schema/scan-result-v1.json").read_text(encoding="utf-8")
        )
        validator = Draft202012Validator(schema)
        for item in expected["full"]:
            validator.validate({**item["result"], "timings": {"total_ms": 0}})
    assert await async_scan(AsyncScanner.remote(**remote), args) == expected, (
        "Async HTTP mismatch"
    )
    if args.local:
        opts = {
            "cache_dir": args.cache_dir,
            "censor_dir": args.censor_dir,
            "device": "cpu",
            "local_files_only": True,
        }
        reference = sync_scan(Scanner.from_pretrained(args.model, **opts), args)
        assert reference["summary"] == expected["summary"], "Local mismatch"
        local = await AsyncScanner.from_pretrained(args.model, **opts)
        assert await async_scan(local, args) == reference, "Async local mismatch"
    print(
        json.dumps(
            expected if os.environ.get("COMPARE_FULL_RESULTS") else expected["summary"],
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
