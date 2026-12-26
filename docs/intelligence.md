# Signed reputation updates

Use a signed static feed to keep local SQLite reputation lookups up to date without sending submitted URLs over the network. The scanner only reads SQLite. Installing the SDK starts no downloads or background jobs.

## Sync from the official feed

Once the official feed at `https://feeds.notsosafety.com` is live, sync directly into SQLite with one command (using the main `ghcr.io/notsollc/notsosafety` image or `notsosafety[links]`):

```sh
notsosafety intelligence sync --reputation-db reputation.sqlite3 --interval 300
```

Set `NOTSOSAFETY_INTEL_PUBLIC_KEY` (or pass `--public-key`) to override or supply a pinned 64-hex Ed25519 public key, and pass `--url` to point at your own signed static feed.

## Self-host your own publisher

You can also run your own publisher to convert [PhishDestroy's curated primary list](https://github.com/phishdestroy/destroylist) and [your reviewed entries](../server/intelligence/curated.json) into a signed release. The installer updates SQLite separately.

## What goes over the network

- The publisher explicitly opts into the PhishDestroy text download from GitHub. The provider sees the publisher's IP and scheduled requests. It receives no scan data.
- An installer running next to the publisher can read the release from disk with networking disabled. A remote installer explicitly opts into a trusted first-party HTTPS origin. It fetches a manifest and files identified by release digests. Requests depend only on the release and installed feed data. The service can see the installer's IP and timing. Keep reverse proxy logs to a minimum.
- A scanner can stay in offline mode with no outbound network access. Provision model files first if needed. It never checks for updates or expands, resolves or visits a submitted link. Unknown links stay unknown. No live lookup service is configured by this setup.

Keep uploaded files, scan logs, chat data and API credentials out of the update containers. Give scanners read-only access to the database directory, including SQLite sidecar files. Use local storage with working SQLite file locks. Mount the directory instead of a single database file.

## Run the services with Docker

Use a reviewed Python wheel that includes the intelligence command. From the repository root, set `WHEEL` to its absolute path. You can [build the wheel locally](../README.md#build-the-packages-from-source). The build context contains only the SDK wheel and Dockerfile.

```sh
context="$(mktemp -d)"
cp "$WHEEL" server/intelligence/Dockerfile "$context/"
docker build -t notsosafety:intelligence "$context"
cd server/intelligence
docker compose -p nss-intel --profile setup run --rm keygen
```

Save the printed public key in trusted configuration as `NSS_INTEL_PIN`. The key generator creates the private key once in the project's keys volume. Only the publisher needs it after setup. Keep an encrypted backup and restrict access to Docker. The installer and distribution service must each get the public pin through a trusted channel.

```sh
export NSS_INTEL_PIN='replace-with-64-hexadecimal-characters'
docker compose -p nss-intel --profile publish up -d --wait
curl --fail http://127.0.0.1:8090/ready
docker compose -p nss-intel --profile publish exec -T installer \
  notsosafety intelligence verify --public-key "$NSS_INTEL_PIN" \
  --reputation-db /database/reputation.sqlite3
```

The publisher fetches the primary list every 15 minutes. The installer runs with its network disabled and checks the signed directory every 5 minutes. The API listens on host loopback port 8090. For remote installations, put a TLS reverse proxy in front of it, keep the manifest uncached and disable response compression for these routes. Only GET requests for `/manifest.json`, digest-named binary chunks, `/LICENSE` and `/ready` are needed. There is no lookup or submission endpoint.

Mount the volume `nss-intel_database` at `/database:ro` on a scanner. Enable the database with `--reputation-db /database/reputation.sqlite3` or the Python API. To stop the services, use `docker compose -p nss-intel --profile publish down`. Preserve the volumes, especially the signing key and installed version history.

## Run without Docker

Run the examples from the repository root. Install the `links` extra for the publisher and installer. The HTTP server also needs `server`. A scanner with an existing database needs neither extra for local reputation lookups. Use a dedicated output directory. Keep the private key and curated source file outside it. On Unix, only the owner may access the private key.

```sh
notsosafety intelligence keygen --private-key signing.key
notsosafety intelligence publish --private-key signing.key --output public \
  --curated server/intelligence/curated.json --phishdestroy --network connected --interval 900
```

Use `--phishdestroy-file list.txt --network offline` in place of the connected download for a recent local copy. Its modification time limits the release lifetime. Omit `--interval` for a single run. Scheduled jobs run in the foreground until stopped. Run each in a separate supervised process. Intervals range from 300 to 43,200 seconds.

```sh
notsosafety intelligence serve --directory public --public-key "$NSS_INTEL_PIN"
notsosafety intelligence sync --directory public --network offline \
  --public-key "$NSS_INTEL_PIN" --reputation-db reputation.sqlite3 --interval 300
```

Remote installations can replace `--directory public --network offline` with `--url https://updates.example.org/ --network local` using their explicitly selected service. HTTP, credentials in the URL, query parameters, redirects, cookies between requests and environment proxies are disabled. Keep the trusted public key independent of the download server.

```python
import os
from notsosafety import Checks, ReputationDatabase, Scanner

pin = os.environ["NSS_INTEL_PIN"]
database = ReputationDatabase("reputation.sqlite3")
# Use sync_signed in an installer process only.
database.sync_signed(directory="public", network="offline", public_key=pin)
database.verify_signed(pin)

with Scanner(network="offline", checks=Checks.only("links"), link_provider=database) as scanner:
    assert scanner.scan(text="https://notsosafety.test/check/phishing").decision == "block"
```

Here `pin` is the hexadecimal public key from trusted configuration. Use `Checks(links=True)` to retain all standard checks. An already open scanner reads the new snapshot on its next scan. The installer preserves independent local sources in the same database.

## Curate the feed

The starter file contains two reserved test URLs. One produces a phishing block and the other produces a scam review. No real-world NotSoSafety reports are included. Review evidence before adding real entries. Never copy credentials, private signed links or user identifiers into the file. Even hashes of common domains are guessable.

```json
{
  "indicators": [
    {"url": "https://shared.test/path", "verdict": "phishing"},
    {"host": "fraud.test", "verdict": "scam"},
    {"prefix": "https://shared.test/folder/", "verdict": "malware"}
  ],
  "remove_hosts": ["incorrect.test"]
}
```

Use the [local reputation rules](security.md#local-url-reputation) for supported scopes and normalization. A Unix-seconds `expires_at` can shorten an indicator's validity. PhishDestroy matches apply to exact hosts and go to review. Scope confirmed blocks to an exact URL on shared services. Use `remove_hosts` to exclude an exact PhishDestroy hostname. To remove a curated finding, delete its own entry. An empty curated array is valid. There are no blanket clean overrides. Publish a new release for emergency corrections and update installers immediately. Recreate the publisher after replacing a Docker bind-mounted file if the editor changes its inode.

## Verification and recovery

- Each release carries an [Ed25519 signature](https://cryptography.io/en/latest/hazmat/primitives/asymmetric/ed25519/), issuance time, expiration, counts, attribution and SHA-256 digests for 32 host chunks and one curated file. The installer verifies the manifest with its pinned key before requesting chunks. It rebuilds unchanged chunks from local indicators, verifies all digests and commits both sources and the accepted timestamp together. It never executes a downloaded database or SQL.
- The publisher rejects fewer than 100,000 distinct primary hosts, more than one million rows, or more than one rejected row per thousand valid hosts. Compared to the previous release, it stops on a drop over 20%, growth over 50% or loss of over 20% of previous hosts. Investigate rejected changes. A supervised one-time `--approve-change` permits unusual changes against the previous release while retaining the minimum size and validation checks.
- Releases expire within 24 hours. A failed update retains the last valid data. Scheduled jobs retry on the next interval. Monitor update failure logs, the release's `expires` time and both readiness endpoints. Expired entries cannot match. An expired database reports incomplete link coverage. Update timestamps rely on accurate clocks.
- The installer rejects older releases and conflicting releases with the same timestamp. Keep the database's version history intact. Use `notsosafety intelligence verify --reputation-db reputation.sqlite3 --public-key "$NSS_INTEL_PIN"` to compare the installed rules against the signed release offline. Run `sync` to repair damaged rows from a verified release. Correct a bad signed release by publishing a newer one. Unsigned imports and manual rollbacks cannot modify the two managed sources.
- For key replacement, generate a fresh key outside the public directory, publish into a new directory with a later timestamp and distribute the replacement pin independently. Switch the service and clients together. A signature authenticates the publisher and the data. Individual reports still need review. The upstream text list is obtained over HTTPS and is subject to publisher validation.

PhishDestroy's [MIT license](https://github.com/phishdestroy/destroylist/blob/main/LICENSE) is included in the signed manifest, installed catalog and release directory. Retain the notice with copies. The aggregated community lists are excluded.
