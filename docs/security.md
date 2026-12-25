# Security and privacy

The [Python SDK](../sdk/python/README.md) scans locally by default. The scanner can download missing model files from pinned Hugging Face revisions. It runs inference on your machine. No threat service, feed subscription or antivirus daemon is enabled by installing the package.

## Python and untrusted uploads

**Use Python 3.11 or newer with an up-to-date Pillow 13 or newer on the machine that decodes untrusted media.** This includes images, animations, video and documents containing images. Keep FFmpeg and ffprobe patched separately. Run the scanner as an unprivileged user with limits on memory, CPU and temporary storage. Give it access only to the files and network services it needs.

Python 3.10 remains available for the HTTP client and trusted local inputs. It cannot install [Pillow 13](https://pypi.org/project/pillow/13.0.0/). Pillow 12.3.0 has known issues in [GIF parsing](https://osv.dev/vulnerability/GHSA-74r2-7ff9-mjj2) and [APNG decoding](https://osv.dev/vulnerability/GHSA-5xm2-6676-qcp9). The SDK's size and time limits cannot replace decoder updates. To keep a Python 3.10 application, send uploads over authenticated HTTPS to a [self-hosted server](../server/README.md) running a newer Python.

On Python 3.10, some model dependencies also install [filelock 4.1.0](https://pypi.org/pypi/filelock/4.1.0/json), which has [known locking issues](https://osv.dev/vulnerability/GHSA-2g95-wg33-c5x2). Keep model caches private to the scanner account. On newer Python versions, update filelock to at least 4.3.0 if installed. Pillow 13.0.0 has a separate [ImageMath advisory](https://osv.dev/vulnerability/GHSA-rr9w-vmjp-9cg9). The SDK does not use those operations. Review any custom image processing and keep your deployment's dependency lock up to date.

## Network modes

| Python or CLI setting | Behavior |
| --- | --- |
| `network="offline"` | Require cached models. Allow local reputation data, PDQ reference lists and explicitly configured antivirus sockets. Reject remote feeds and arbitrary callbacks. |
| `network="local"` (default) | Also allow missing models to download. An enabled antivirus socket receives upload bytes. |
| `network="connected"` | Permit explicitly configured providers. No provider is selected automatically. |

Use `--network offline`, `--network local` or `--network connected` with the scanner and server. The legacy `local_files_only=True` and `--offline` select offline mode and conflict with connected mode. Preload the models with `notsosafety prefetch --model small` before going offline. A missing model produces an error or incomplete coverage.

The server operator selects the mode. A call to `Scanner.remote()` explicitly sends the selected inputs to your server, even when that server runs offline. The setting controls the scanner's own behavior. Use host or container network isolation when you need an operating system boundary. Keep configured caches, providers, socket paths and mounted directories under operator control.

## Local checks

Standard scans include `secrets`, `impersonation` and `documents` alongside the existing checks. Reputation and malware require local data or a service, so enable them explicitly. The following example works without model downloads.

```python
from notsosafety import Checks, Scanner

with Scanner(
    network="offline",
    checks=Checks.only("secrets", "impersonation", "documents", "file_safety", "links"),
    link_provider={"bad.test": "malicious"},
) as scanner:
    result = scanner.scan(b"See bad.test/example", filename="note.txt")
    print(result.decision, result.flagged[0].source)  # block document_text
```

- **Secrets.** Check API keys, access key identifiers, bearer and bot tokens, webhook URLs, private key headers, credentials in URLs, assignments and labeled recovery phrases. Strong format matches block. Ambiguous assignments and access key IDs go to review. Rules detect patterns without contacting issuers. Findings contain the kind, source and character offsets. A detected secret in a message withholds the optional censored copy, and affected video frames are withheld from previews. Treat all returned media and text as sensitive. This check cannot guarantee complete redaction.
- **Impersonation.** Look for brand lookalikes, mixed-script substitutions, misleading subdomains and Markdown links whose displayed and actual hosts differ. These signals go to review. Legitimate third-party services may also trigger them. The brand list and character substitutions cover common cases only.
- **Documents.** A bounded worker extracts UTF-8 text, PDF text and URI actions, supported Office Open XML text and external relationships, and ZIP members. Enabled checks also inspect supported embedded still images with Vision, OCR and QR. Text scoring uses overlapping chunks. `Checks.only("documents")` isolates extraction. Select `text`, `vision`, `ocr`, `qr_text`, `links`, `impersonation` or `secrets` for the corresponding analysis. Results identify a part, entry, page or image without including document contents or filenames.
- **Limits.** The worker shares the existing ZIP limits and a five-second timeout. Defaults cap documents at 64 pages, 64,000 characters, 12 images, 12 MiB of encoded images and 12 million image pixels. Use `FileLimits` to tune them. Extraction does not run macros, visit links or render complete pages. Legacy Office binaries, encrypted content, PDF file attachments and embedded animations have limited or unsupported coverage. Withhold uploads when required checks fail or are incomplete.

## Local URL reputation

For the maintained primary feed and curated rules, see [Signed reputation updates](intelligence.md). The signed updater runs separately from the scanner. You can also maintain your own sources in the same database.

Create a local JSON feed with one indicator per row. A simple hostname-to-verdict object is also accepted.

```json
[
  {"host": "bad.test", "verdict": "malware"},
  {"subdomains": "bad.test", "verdict": "malicious"},
  {"url": "https://shared.test/one-page", "verdict": "phishing"},
  {"prefix": "https://shared.test/one-account/", "verdict": "scam"}
]
```

Save this as `feed.json` and run the following commands in your own directory.

```sh
notsosafety reputation update --network offline --file feed.json --source community --reputation-db reputation.db
notsosafety reputation status --reputation-db reputation.db
notsosafety reputation verify --reputation-db reputation.db
notsosafety scan --network offline --only links,impersonation --reputation-db reputation.db --text 'bad.test' --json
```

For Python, use `Checks(links=True)` and `link_provider=ReputationDatabase("reputation.db")` after importing `ReputationDatabase` from `notsosafety`. Omitting the provider or passing `"local"` selects `reputation.sqlite3` in the model cache. A missing or stale database produces incomplete link coverage. A valid database can return an unknown destination. Read `coverage.links.unknown` before interpreting a clear decision.

- `host` matches an exact hostname or IP. `subdomains` matches descendants only. Scope broad rules to domains you control or have reviewed. Avoid blanket rules for shared hosting.
- `url` matches a normalized authority, path and query. `prefix` matches a directory ending in a slash. The scanner retains path case and query order, folds international hostnames to ASCII, removes the scheme, credentials, default port and fragment, and uses a slash for an empty path. A `sha256` row accepts a hex digest of that UTF-8 URL form. The scanner never resolves or visits the destination. Shortened links remain unexpanded.
- Database verdicts `malware`, `malicious`, `credential_theft` and verified `phishing` block. `scam` and `unwanted_software` go to review. `clean` supplies a known negative without overriding a conflicting threat. A direct hostname mapping or callback returns review for `phishing`. Source confidence matters, so use trusted feeds only.
- Each source update replaces that source in one transaction. A failed import leaves the previous snapshot in service. Use `reputation rollback --source community --reputation-db reputation.db` to restore the previous generation. The default lifetime is 86,400 seconds. Set `--ttl` in seconds and optionally set an earlier `expires_at` Unix timestamp per indicator. SQLite stores digests of indicators. Protect the file, since common domains can still be guessed.
- Use `--sha256` to pin a feed checksum. Install the `links` extra for detached Ed25519 verification with `--public-key` and `--signature`, both hexadecimal over the original bytes. Obtain the public key through a trusted channel. Local `verify` checks database consistency and content digests. It cannot establish publisher identity.

### Separate feed updater

The updater accepts uncompressed `urlhaus` CSV, `phishtank` CSV, `openphish` URLs, `domains` (one hostname per line) and `json` feeds. Each import is limited to 64 MiB and one million rows. The URLhaus parser uses online records. PhishTank requires online and verified records. The domain list routes to review. Review provider access, usage limits, and redistribution terms before enabling any feed.

To opt in, set `MY_FEED_URL` to an authorized HTTPS endpoint in the updater environment. The scanner does not need this variable. Run the updater separately, with write access to the database. Give the scanner read access only.

```sh
notsosafety reputation update --network connected --source phishing --format phishtank \
  --url-env MY_FEED_URL --interval 3600 --reputation-db reputation.db
```

Omit `--interval` to update once. Periodic updates run in the foreground until stopped. Use at least 300 seconds and less than the feed lifetime. HTTPS redirects and environment proxies are disabled. Remote JSON requires a pinned digest or signature, so schedule individually verified imports for changing JSON. No scan initiates an update.

## Optional connected providers

To use Google Web Risk instead of the database, explicitly set `network="connected"`, `checks=Checks(links=True)` and `link_provider=WebRisk(api_key)`. The CLI equivalent is `--network connected --web-risk` with `NOTSOSAFETY_WEB_RISK_KEY` in the environment. The [Lookup API](https://docs.cloud.google.com/web-risk/docs/lookup-api) receives the normalized host as an HTTPS root. This can incur charges and disclose hostnames. It omits the original path and query, so it cannot check a specific page. A missing match remains unknown.

Custom hostname callbacks, malware adapters and transcribers require connected mode. They receive normalized hosts, original file bytes and audio samples respectively. Enforce timeouts inside your callbacks. The scanner limits hostname checks to 128 distinct keys and checks a two-second budget between calls. A detected credential prevents third-party hostname lookups on that input, even when credential findings are disabled.

## Local antivirus

Malware scanning is off by default. Select a provider when enabling it. No antivirus installation or subscription is required for other checks. A confirmed detection stops parsing and produces a block finding. If the antivirus check fails, the SDK stops processing the file before decoding it or sending images to a matcher. The caller controls quarantine and deletion. Missing, stale, failed and partial inspections produce incomplete coverage. Check `coverage.malware` separately from structural checks in `coverage.file_safety`.

### Integrating another engine

Use a callable or an object implementing `MalwareProvider.scan(data)` for in-memory inputs. For large uploads implement `StreamingMalwareProvider.scan_stream(chunks, *, size)`. Both return a mapping with a `verdict` of `clean`, `malicious` or `incomplete`. Set an optional `matches` list of signature identifiers on detections. Avoid including private data in metadata. A provider may implement `readiness()` returning `{"ready": True}` or `{"ready": False}`.

```python
from notsosafety import Checks, Scanner


def make_scanner(engine):
    class Adapter:
        def scan_stream(self, chunks, *, size):
            # Use the vendor's streaming session. Check that it processed the entire input.
            with engine.open_scan() as session:
                for chunk in chunks:
                    session.write(chunk)
                result = session.finish()
            if result.detected:
                return {"verdict": "malicious"}
            if result.complete and result.bytes_scanned == size:
                return {"verdict": "clean"}
            return {"verdict": "incomplete"}

    return Scanner(checks=Checks(malware=True), malware_provider=Adapter(), network="connected")
```

Replace the session methods above with those of your chosen engine. In-process callbacks require `network="connected"` because the SDK cannot restrict their I/O. The permission does not initiate a provider connection. Set deadlines in your adapter. If both methods exist, the scanner uses the stream method. It passes a single-use iterator of byte chunks up to 64 KiB and the total byte count. Returning clean after a partial read is an error. A byte-only adapter cannot inspect a disk-backed upload. The SDK never treats the file header as the complete input. There is no automatic vendor fallback.

### Offline socket adapter

For a separately managed local scanner, use `malware_provider=AntivirusSocket("/run/antivirus/scan.sock")` or `--antivirus-socket /run/antivirus/scan.sock`. The socket must implement the following adapter protocol. Use a private directory and control outbound traffic from the adapter separately.

- One connection per request. The client writes one UTF-8 JSON line followed, for a scan, by exactly the specified number of raw bytes. The adapter reads that length without waiting for EOF. No client path or original filename is sent.
- For `{"operation":"ready"}`, reply with a single newline-terminated JSON object such as `{"ready":true}`.
- For `{"operation":"scan","size":123}`, consume 123 bytes and send one JSON line such as `{"verdict":"clean","scanned":123}`. The adapter must count bytes inspected by the engine. A mismatch or missing count invalidates a clean result. Malicious and incomplete verdicts use the same fields as the Python adapter.
- A response is at most 8192 bytes including the newline. The default scan deadline is 60 seconds. Readiness probes wait at most two seconds. Both the adapter and the engine need suitable size limits, deadlines and fresh detection data.

### ClamAV

Use `malware_provider=ClamAV()`, `--clamav` or `--clamav-socket /run/clamav/clamd.ctl`. ClamAV uses its native protocol. The Python shorthand `Checks(malware=True)` without a provider still selects ClamAV for compatibility and is deprecated. `--malware` alone retains the legacy ClamAV default. An explicit socket takes precedence. The default 128 MiB input limit, ten-second timeout and 48-hour signature age limit are independent of daemon limits. Configure the daemon to report encryption and exceeded limits.

Use `scanner.readiness()`, `notsosafety ready --malware --reputation-db reputation.db` or the server's `GET /ready` to check local dependencies. A valid model cache and external provider availability must be verified separately. See the [antivirus container setup](../server/README.md#local-antivirus) for offline operation and optional signature updates.

## Matching reference images

Image matching is opt-in. Supply `Checks(image_matching=True)` with a mapping of short operator-defined names to objects implementing `ImageMatcher.match(image)`. Each receives an RGB Pillow image for each sampled frame or selected document image. A provider returns `match`, `no_match`, `unmatchable` or `incomplete`. A match requests review. A provider error or unmatchable input leaves coverage incomplete. Inspect each provider's counts in `coverage.image_matching.providers`. Sampled frames do not establish coverage of every frame.

For local matching, install the optional `pdq` extra and provide your own trusted references. `pdq_fingerprint(image)` returns a hexadecimal fingerprint and its quality. The following example chooses a distance and quality explicitly. Calibrate these for your own reference set. Results omit fingerprints.

```python
from notsosafety import Checks, PDQ, Scanner

def local_scanner(reference_hashes):
    return Scanner(
        network="offline",
        checks=Checks(image_matching=True),
        image_matchers={"local": PDQ(reference_hashes, max_distance=20, min_quality=50)},
    )
```

Custom providers and the experimental `PhotoDNA(endpoint, api_key)` adapter require connected mode. PhotoDNA sends resized JPEGs to the configured HTTPS endpoint. Only enable this with authorization to transmit images, [Microsoft approval](https://www.microsoft.com/en-us/photodna/faq) and a verified subscriber API contract. The adapter has been tested with simulated responses only. Confirm the success code, match field and service limits before relying on it. Keep provider credentials on the server. The generic review finding does not replace product-specific reporting or evidence handling.
