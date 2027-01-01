# SDK and HTTP v1 compatibility

You can upgrade either client or the self-hosted service first from the versions below. The service ships in the Python wheel. Both releases use the same four HTTP v1 endpoints and scan result schema. Pin the package versions separately.

| Release | Python client and service | Node.js client |
| --- | --- | --- |
| Previous alpha | `0.1.0a15` | `0.1.0-alpha.7` |
| Release candidate | `0.1.0rc2` | `0.1.0-rc.2` |
| Stable 1.0 | `1.0.0` | `1.0.0` |

**TypeScript change in RC1.** Omit `stopOnFlag` from `scanPolicies()`. Complete comparisons require every policy to finish. The previous declarations accepted `true` even though the service rejected it. Remove the property from shared options and input objects before comparing policies. Python calls this option `stop_on_flag`.

Both server versions reject an explicit override with HTTP 403 by default, even when its value is `false`. A server configured with `--allow-overrides` accepts `false` on comparisons and allows either value on a single scan. A comparison with `true` on that server returns HTTP 422.

## Public client API

RC1 preserves the [Python](../sdk/python/README.md) package's top-level exports and the [Node.js](../sdk/typescript/README.md) package's root exports, with the type correction above. Use the documented entry points. Internal modules and build paths can change independently.

Use [Python 3.11 or newer for untrusted uploads](security.md#python-and-untrusted-uploads). Python 3.10 remains available for trusted local inputs and HTTP clients. For local inference, use `Scanner.from_pretrained()` and `await AsyncScanner.from_pretrained()`. For HTTP, use `Scanner.remote()` or `AsyncScanner.remote()` in Python and `Scanner.remote()` in Node.js 20.3 or newer. Node.js runs the client only.

| Python | Node.js | HTTP POST | Result |
| --- | --- | --- | --- |
| `plan()` | `plan()` | `/v1/plan` | Enabled checks, policy and service capabilities |
| `scan(text="Hello")` | `scan({ text: 'Hello' })` | `/v1/scan` | One scan result |
| `scan_batch(inputs)` | `scanBatch(inputs)` | `/v1/scan/batch` | One result per input in order, 1 to 32 inputs |
| `scan_policies(file, policies=names)` | `scanPolicies(file, { policies: names })` | `/v1/scan/policies` | Results keyed by 1 to 16 unique policy names |

- A positional string identifies a file path. Use the `text` option for a message or a caption. Python accepts `ScanInput` for structured batch entries. Node.js accepts plain objects.
- Python and HTTP use snake_case. Node.js uses camelCase for client options and result accessors such as `returnFlaggedFrames` and `bySource`. Plan fields and nested records such as `settings.policy_revision` keep their HTTP names.
- The remote client defaults to 16 connections and a 60-second deadline. Python takes `timeout` in seconds. Node.js takes `timeoutMs` in milliseconds. Use a Python context manager or call `await scanner.close()` in Node.js.

## HTTP v1 guarantees and limits

Use [the request schema](../schema/scan-request-v1.json) with the endpoint's definition under `$defs`. Send JSON for text or a multipart upload with JSON in the `options` field. Use `file` for one attachment and `file_0`, `file_1` and so on for the corresponding zero-based batch indexes. Schema validation alone cannot check attachment presence, operator permissions or model-specific restrictions. Inspect `scanner.plan()["capabilities"]` on a synchronous Python HTTP client or `(await scanner.plan()).capabilities` in Node.js before enabling overrides, custom policies or binary output.

Each scan result has `schema_version: 1` and follows [the result schema](../schema/scan-result-v1.json). The decision is `clear`, `review`, `block` or `incomplete`. Read `coverage` and `errors` even on HTTP 200. A failed HTTP request raises `RemoteError` with `status_code` in Python or `statusCode` in Node.js. A transport failure can lack an HTTP status.

When the service returns media, the first part of the multipart response contains JSON. Each `part_id` refers to a binary part by Content-ID. Read bytes from the SDK object's `buffer`. Python's `to_dict()` and Node.js's `toJSON()` omit binary payloads and transport identifiers. See [the HTTP contract](../server/README.md#http-contract) for output budgets and permissions.

When extending HTTP v1, keep existing field names, types, required inputs and decision meanings compatible. Put incompatible changes under a new API version. Announce client API changes and migration instructions in the release notes. An older client may reject unknown fields, so check both upgrade orders before sending new output to it.

The tested combinations cover the two releases listed here. Check service capabilities and the [release notes](../CHANGELOG.md) before upgrading from an earlier version. Model revisions, devices, thresholds and enabled checks can change scores and decisions. Compare your own inputs under the same policy before moving traffic.

## Reproduce the compatibility check

Use Python, uv, Node.js, npm, FFmpeg and ffprobe on one machine. Put each release's wheel, npm tarball and trusted `SHA256SUMS` in separate directories. Use the [package builder](../README.md#build-the-packages-from-source) for the candidate. Prefetch the selected CPU models, including OCR, with the [server setup](../server/README.md#start-on-loopback). From the repository root, run the following command with your directories.

```sh
python -I -B scripts/verify_sdk_compatibility.py \
  --baseline ./alpha --candidate ./release \
  --bundles nano small large --output compatibility.json
```

The default is Small. Pass `--cache-dir` for a custom model cache. Set `UV_OFFLINE=1` if all Python dependencies are already cached. The script verifies package checksums, creates isolated environments and runs both client releases against each service on loopback. The services use CPU inference with model downloads disabled. The Node.js clients install from the local tarballs.

Each pairing compares synchronous and asynchronous Python clients with Node.js across all four endpoints. The fixtures cover text, uploads, mixed batches, policies, masked text, incomplete scans and flagged frames. The check validates the scan result schema and compares 17 serialized results and two PNG digests per bundle. It excludes scan durations. Exact agreement on these fixtures is a regression check for this upgrade. It does not establish model accuracy or performance on other machines.
