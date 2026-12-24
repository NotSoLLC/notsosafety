# Security and privacy

The [Python SDK](../sdk/python/README.md) scans locally by default. The scanner can download missing model files from pinned Hugging Face revisions. It runs inference on your machine. No threat service, feed subscription or antivirus daemon is enabled by installing the package.

## Python and untrusted uploads

**Use Python 3.11 or newer with an up-to-date Pillow 13 or newer on the machine that decodes untrusted media.** This includes images, animations, video and documents containing images. Keep FFmpeg and ffprobe patched separately. Run the scanner as an unprivileged user with limits on memory, CPU and temporary storage. Give it access only to the files and network services it needs.

Python 3.10 remains available for the HTTP client and trusted local inputs. It cannot install [Pillow 13](https://pypi.org/project/pillow/13.0.0/). Pillow 12.3.0 has known issues in [GIF parsing](https://osv.dev/vulnerability/GHSA-74r2-7ff9-mjj2) and [APNG decoding](https://osv.dev/vulnerability/GHSA-5xm2-6676-qcp9). The SDK's size and time limits cannot replace decoder updates. To keep a Python 3.10 application, send uploads over authenticated HTTPS to a [self-hosted server](../server/README.md) running a newer Python.

On Python 3.10, some model dependencies also install [filelock 4.1.0](https://pypi.org/pypi/filelock/4.1.0/json), which has [known locking issues](https://osv.dev/vulnerability/GHSA-2g95-wg33-c5x2). Keep model caches private to the scanner account. On newer Python versions, update filelock to at least 4.3.0 if installed. Pillow 13.0.0 has a separate [ImageMath advisory](https://osv.dev/vulnerability/GHSA-rr9w-vmjp-9cg9). The SDK does not use those operations. Review any custom image processing and keep your deployment's dependency lock up to date.

## Network modes

| Python or CLI setting | Behavior |
| --- | --- |
| `network="offline"` | Require cached models. Allow local reputation data and a local ClamAV Unix socket. Reject remote feeds and custom providers. |
| `network="local"` (default) | Also allow missing models to download. No provider receives scan inputs. |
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

Enable `Checks(malware=True)` or pass `--malware`. The default Unix socket is `/run/clamav/clamd.ctl`. To override it, use `ClamAV(socket_path=...)` as the malware provider or pass `--clamav-socket`. The scanner streams an upload once before opening documents or decoding media. A confirmed match blocks. There is no automatic deletion or quarantine. The default 128 MiB input limit, ten-second timeout and 48-hour signature age limit are independent of ClamAV's internal limits. Configure the daemon to report encryption and exceeded limits. Check `coverage.malware` separately from structural file coverage.

Use `scanner.readiness()`, `notsosafety ready --malware --reputation-db reputation.db` or the server's `GET /ready` to check local dependencies. A valid model cache and external provider availability must be verified separately. See the [antivirus container setup](../server/README.md#local-antivirus) for offline operation and optional signature updates.
