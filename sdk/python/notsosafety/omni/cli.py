"""Local scanner. Emit a single JSON record per input when requested."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from notsosafety import AntivirusSocket, Checks, ClamAV, PDQ, PhotoDNA, ReputationDatabase, Scanner, WebRisk

from .devices import Devices
from .reputation import FORMATS, database_path, update_feed


def _device(value):
    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError("Duplicate device key")
        return dict(items)

    try:
        if value.lstrip().startswith("{"):
            value = json.loads(value, object_pairs_hook=unique)
        # Syntax only here. Scanner checks provider support for enabled stages.
        return Devices(value, ()).requested
    except (ValueError, RecursionError):
        raise argparse.ArgumentTypeError("Expected a device name or JSON device map") from None


def device_argument(parser):
    parser.add_argument(
        "--coreml-cache-dir", type=Path, help="Private local directory for compiled Small Vision partitions"
    )
    parser.add_argument(
        "--coreml-specialize",
        action="store_true",
        help="Reuse stable input shapes for Audio and OCR on explicitly selected Core ML stages",
    )
    parser.add_argument(
        "--device",
        type=_device,
        default=os.environ.get("NOTSOSAFETY_DEVICE", "auto"),
        help='auto, cpu, cuda, directml, coreml or a JSON map such as {"vision":"auto","text":"cpu"}. '
        "Overrides NOTSOSAFETY_DEVICE.",
    )


def censor_arguments(parser):
    parser.add_argument("--censor-dir", type=Path, help="Local span model pack for the selected Text model")
    parser.add_argument("--censor", help="language, privacy, all, or comma-separated masking kinds")
    parser.add_argument("--censor-word", action="append", default=[], help="Add a literal word to mask")
    parser.add_argument("--rescan-censored", action="store_true", help="Also score the masked display copy")


def censor_options(args):
    selection = args.censor
    if selection is not None and selection not in {"language", "privacy", "all"}:
        selection = [item.strip() for item in selection.split(",")]
    if selection is None and args.censor_word:
        selection = ["custom"]
    return {
        "censor_dir": args.censor_dir,
        "censor": selection if selection is not None else False,
        "censor_words": args.censor_word,
        "rescan_censored": args.rescan_censored,
    }


def security_arguments(parser):
    parser.add_argument("--network", choices=("local", "offline", "connected"), default="local")
    parser.add_argument("--malware", action="store_true", help="Enable antivirus (legacy default: ClamAV)")
    antivirus = parser.add_mutually_exclusive_group()
    antivirus.add_argument("--clamav", action="store_true", help="Enable the local ClamAV daemon")
    antivirus.add_argument("--clamav-socket", type=Path, help="Connect to ClamAV on this Unix socket")
    antivirus.add_argument("--antivirus-socket", type=Path, help="Connect to a local antivirus adapter")
    parser.add_argument("--clamav-max-bytes", type=int, help="Maximum file size in bytes sent to ClamAV")
    parser.add_argument("--clamav-timeout", type=float, help="Timeout in seconds for each ClamAV scan")
    parser.add_argument("--antivirus-timeout", type=float, help="Timeout in seconds for each antivirus socket scan")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--link-list", type=Path, help="Enable local JSON hostname verdicts")
    sources.add_argument("--web-risk", action="store_true", help="Send hostnames to Google Web Risk using NOTSOSAFETY_WEB_RISK_KEY in connected mode")
    sources.add_argument("--reputation-db", type=Path, help="Enable a local reputation database")
    parser.add_argument("--pdq-list", type=Path, help="Enable local PDQ matching with one 64-hex fingerprint per line")
    parser.add_argument("--pdq-distance", type=int, help="Maximum PDQ Hamming distance from 0 to 256")
    parser.add_argument("--pdq-quality", type=int, help="Minimum PDQ image quality from 0 to 100")
    parser.add_argument(
        "--photodna-endpoint",
        help="Enable PhotoDNA matching in connected mode using NOTSOSAFETY_PHOTODNA_KEY",
    )
    parser.add_argument("--only", action="append", default=[], metavar="CHECKS",
                        help="Run only the named checks, separated by commas")


def security_options(args):
    names = [name.strip() for group in args.only for name in group.split(",")]
    options = {"network": args.network, "local_files_only": args.offline}
    if args.link_list:
        entries = json.loads(args.link_list.read_text(encoding="utf-8"))
        if not isinstance(entries, dict):
            raise ValueError("Expected a hostname mapping")
        options["link_provider"] = entries
    if args.web_risk:
        options["link_provider"] = WebRisk(os.environ.get("NOTSOSAFETY_WEB_RISK_KEY", ""))
    if args.reputation_db:
        options["link_provider"] = ReputationDatabase(args.reputation_db)
    malware = bool(args.malware or args.clamav or args.clamav_socket or args.antivirus_socket)
    clamav_max_bytes = getattr(args, "clamav_max_bytes", None)
    clamav_timeout = getattr(args, "clamav_timeout", None)
    antivirus_timeout = getattr(args, "antivirus_timeout", None)
    if (clamav_max_bytes is not None or clamav_timeout is not None) and (
        args.antivirus_socket or not malware
    ):
        raise ValueError("ClamAV options require --clamav or --clamav-socket")
    if antivirus_timeout is not None and not args.antivirus_socket:
        raise ValueError("--antivirus-timeout requires --antivirus-socket")
    if args.antivirus_socket:
        av_kwargs = {} if antivirus_timeout is None else {"timeout_s": antivirus_timeout}
        options["malware_provider"] = AntivirusSocket(str(args.antivirus_socket), **av_kwargs)
    elif args.clamav_socket or args.clamav or args.malware:
        clam_kwargs = {}
        if args.clamav_socket:
            clam_kwargs["socket_path"] = str(args.clamav_socket)
        if clamav_max_bytes is not None:
            clam_kwargs["max_bytes"] = clamav_max_bytes
        if clamav_timeout is not None:
            clam_kwargs["timeout_s"] = clamav_timeout
        options["malware_provider"] = ClamAV(**clam_kwargs)
    pdq_list = getattr(args, "pdq_list", None)
    pdq_distance = getattr(args, "pdq_distance", None)
    pdq_quality = getattr(args, "pdq_quality", None)
    photodna_endpoint = getattr(args, "photodna_endpoint", None)
    if (pdq_distance is not None or pdq_quality is not None) and pdq_list is None:
        raise ValueError("--pdq-distance and --pdq-quality require --pdq-list")
    matchers = {}
    if pdq_list is not None:
        if pdq_distance is None or pdq_quality is None:
            raise ValueError("--pdq-list requires both --pdq-distance and --pdq-quality")
        matchers["pdq"] = PDQ(
            pdq_list.read_text(encoding="utf-8").splitlines(),
            max_distance=pdq_distance,
            min_quality=pdq_quality,
        )
    if photodna_endpoint is not None:
        matchers["photodna"] = PhotoDNA(photodna_endpoint, os.environ.get("NOTSOSAFETY_PHOTODNA_KEY", ""))
    if matchers:
        options["image_matchers"] = matchers
    if names and malware and "malware" not in names:
        raise ValueError("Include malware in --only")
    if names and matchers and "image_matching" not in names:
        raise ValueError("Include image_matching in --only")
    options["checks"] = Checks.only(*names) if names else Checks(
        malware=malware, links="link_provider" in options, image_matching=bool(matchers)
    )
    return options


def _reputation(args):
    interval = getattr(args, "interval", None)
    if interval is None:
        return _reputation_once(args)
    # An updater is a separate foreground process. Scans never start a scheduler.
    if (not args.url_env or args.network != "connected" or interval < 300 or
            interval >= args.ttl or args.sha256 or args.signature or args.format == "json"):
        print("Use a connected provider feed with an interval of at least 300 seconds below its TTL.",
              file=sys.stderr)
        return 2
    try:
        while True:
            _reputation_once(args)
            time.sleep(interval)
    except KeyboardInterrupt:
        return 0


def _reputation_once(args):
    db = ReputationDatabase(args.reputation_db or database_path(args.cache_dir))
    try:
        if args.operation == "update":
            url = os.environ[args.url_env] if args.url_env else None
            report = update_feed(db, path=args.file, url=url, network=args.network,
                                 public_key=args.public_key, signature=args.signature,
                                 sha256=args.sha256, fmt=args.format, source=args.source, ttl=args.ttl)
        elif args.operation == "rollback":
            report = db.rollback(args.source)
        else:
            report = db.status(verify=args.operation == "verify")
    except Exception as error:  # noqa: BLE001
        # Never render signed feed URLs, file paths, provider responses or invalid entries.
        print(f"Reputation {args.operation} failed ({type(error).__name__})", file=sys.stderr)
        return 1
    _json(report)
    return int(not report["ready"])


def _parser():
    parser = argparse.ArgumentParser(prog="notsosafety", description="NotSoSafety SDK scanner")
    commands = parser.add_subparsers(dest="command", required=True)
    from .intel_cli import add_commands

    add_commands(commands)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default="small", choices=("nano", "small", "large"))
    common.add_argument("--vision", choices=("nano", "small", "large"))
    common.add_argument("--text-model", choices=("small", "base", "large"))
    common.add_argument("--audio-events", choices=("small", "base", "large"))
    device_argument(common)
    common.add_argument("--device-profile", type=Path)
    common.add_argument(
        "--threads", type=int, default=2, help="Inference threads per session. Match the device profile."
    )
    common.add_argument("--cache-dir", type=Path, help="Directory for verified model files")
    common.add_argument("--offline", action="store_true", help="Never download missing models")
    security_arguments(common)
    censor_arguments(common)
    commands.add_parser("ready", parents=[common], help="Check configured local security services")
    rep = commands.add_parser("reputation", help="Manage the local reputation database")
    operations = rep.add_subparsers(dest="operation", required=True)
    for name in ("status", "update", "verify", "rollback"):
        task = operations.add_parser(name)
        task.add_argument("--reputation-db", type=Path)
        task.add_argument("--cache-dir", type=Path)
        if name in ("update", "rollback"):
            task.add_argument("--source", default="local")
        if name == "update":
            group = task.add_mutually_exclusive_group(required=True)
            group.add_argument("--file", type=Path)
            group.add_argument("--url-env", help="Name of the environment variable holding the HTTPS URL")
            task.add_argument("--network", choices=("offline", "local", "connected"), default="local")
            task.add_argument("--format", choices=FORMATS, default="json")
            task.add_argument("--sha256")
            task.add_argument("--public-key")
            task.add_argument("--signature")
            task.add_argument("--ttl", type=int, default=86400)
            task.add_argument("--interval", type=int, help="Refresh a provider feed every N seconds until stopped")
    commands.add_parser("plan", parents=[common], help="Print the resolved settings as JSON")
    commands.add_parser("prefetch", parents=[common], help="Provision selected models for offline scans")
    commands.add_parser(
        "warmup", parents=[common], help="Load selected models and prepare reviewed partitions"
    )
    scan = commands.add_parser("scan", parents=[common], help="Scan files, directories or a message")
    scan.add_argument("paths", nargs="*", type=Path)
    scan.add_argument("--text", help="Message or caption to send with each input")
    scan.add_argument("--policy", choices=("relaxed", "standard", "strict"), default="standard")
    scan.add_argument("--json", action="store_true", help="Write one JSON result per input")
    return parser


def _paths(paths):
    if not paths:
        yield None
    for path in paths:
        if not path.is_dir():
            yield path
            continue

        errors = []
        for directory, dirs, files in os.walk(path, onerror=errors.append):
            yield from errors
            errors.clear()
            dirs.sort()
            for filename in sorted(files):
                candidate = Path(directory) / filename
                if not candidate.is_symlink() and candidate.is_file():
                    yield candidate
        yield from errors


def _json(value):
    # Escapes keep output portable to redirected Windows streams and preserve
    # exactly one line per result, including text with Unicode line separators.
    print(json.dumps(value, allow_nan=False), flush=True)


def _scan(scanner, args):
    failed = False
    count = 0
    for count, path in enumerate(_paths(args.paths), 1):
        try:
            if isinstance(path, OSError):
                raise path
            result = scanner.scan(path, text=args.text, policy=args.policy).to_dict()
        except (OSError, ValueError) as error:
            reason = type(error).__name__
            print(f"Input {count} could not be scanned ({reason})", file=sys.stderr)
            from .engine import Evidence
            from .result import assemble

            enabled = scanner.checks.enabled
            evidence = Evidence(scanner, enabled)
            evidence.media = {"kind": "unknown"}
            evidence.coverage["input"] = {"status": "error", "reason": reason}
            settings = scanner._settings(enabled)
            settings.update(devices={}, artifacts={})
            result = assemble(evidence.coverage, evidence, settings, scanner._rules(args.policy), 0).to_dict()
        if result["decision"] == "incomplete":
            failed = True
        if args.json:
            _json(result)
        else:
            print(f"{count}\t{result['decision']}")
    if count == 0:
        print("No regular files found.", file=sys.stderr)
        return 1
    return int(failed)


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "scan" and not args.paths and args.text is None:
        parser.error("scan requires a path or --text")
    if args.command == "intelligence":
        from .intel_cli import run

        return run(args)
    if args.command == "reputation":
        return _reputation(args)
    try:
        options = {**censor_options(args), **security_options(args)}
        with Scanner.from_pretrained(
            args.model,
            device=args.device,
            device_profile=args.device_profile,
            threads=args.threads,
            coreml_specialize=args.coreml_specialize,
            coreml_cache_dir=args.coreml_cache_dir,
            vision=args.vision,
            text=args.text_model,
            audio_events=args.audio_events,
            cache_dir=args.cache_dir,
            **options,
        ) as scanner:
            if args.command == "ready":
                report = scanner.readiness()
                _json(report)
                return int(not report["ready"])
            if args.command == "scan":
                return _scan(scanner, args)
            if args.command == "warmup":
                scanner.warmup()
                _json(scanner.plan())
            else:
                _json(scanner.plan() if args.command == "plan" else scanner.prefetch())
    except (ValueError, TypeError, ImportError) as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2
    except (OSError, RuntimeError) as error:
        print(f"Unable to {args.command} ({type(error).__name__})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
