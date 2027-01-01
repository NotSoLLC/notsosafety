# NotSoSafety SDK release notes

## Python 1.0.0 and Node.js 1.0.0

[Download 1.0.0](https://github.com/NotSoLLC/notsosafety/releases/tag/v1.0.0) or install `notsosafety==1.0.0` from PyPI and `notsosafety@1.0.0` from npm.

- Updated all pinned Vision (`s1-v5.3.1` Large, Small and Nano), Text (`text-v2.7` Base and Small with 30-language neural adult-vs-minor and counterspeech contrast calibration plus 17-language single-pass censoring exports) and Audio (`audio-v1.1` Base and Small with `valid_frames` short-clip masking and WASM-compatible `nbits` INT8 weights) checkpoints to `v1.0.0`.
- Added language-agnostic paragraph-preserving per-window prompt evaluation (`1,024`-character windows) so unrelated safe youth and adult passages in long multi-paragraph documents do not cross-pollinate, and added multi-frame (`>= 4` frames) single-outlier video/GIF temporal persistence (`nss-v1.7`).
- Added clothed white-liquid `vision/sexual/semen`-only look-alike suppression (after photo chest-contour and low-confidence anatomy suppression) and clinical medical context `vision/violence/gore` thresholds across Python and TypeScript (`notsosafety/onnx`).
- Exported zero-`node:*`-dependency browser/WASM and Node.js local ONNX helpers under `notsosafety/onnx` (64-bin HTK Log-Mel audio frontend, WAV decoder, bicubic letterbox & `> 2.5:1` aspect vision tiling, monotone 30-logit calibrator, 17-language censor span decoding and `splitLongTextWindows`).

## Python 0.1.0rc2 and Node.js 0.1.0-rc.2

[Download RC2](https://github.com/NotSoLLC/notsosafety/releases/tag/v0.1.0rc2) and review your policies on representative inputs before upgrading.

- The Python scanner now checks overlapping sections of messages longer than 280 characters and keeps context scores from the full message. Compatible ONNX packs can classify and mask text in one pass.
- The built-in policies now report `text/sexual/suggestive` as a score without taking action on that label alone. Child safety rules still use the score. Set an explicit action or threshold if your policy requires one.
- Video scans consider evidence across sampled frames and report clip scores under `video_temporal`. Audio scans pass the number of valid frames in each window to models that support it. Older audio models still work.
- On Linux x86-64, the CPU and automatic routes score unrelated INT8 images separately to keep results consistent across batches.
- Text Small and Base now fetch their ONNX metadata from the model's root `config.json` on Hugging Face. The weights, tokenizer, checksums and offline cache paths are unchanged.
- Fixed handling of Unix socket paths in the Windows CLI.

## Python 0.1.0rc1 and Node.js 0.1.0-rc.1

- Updated the pinned Vision checkpoints (`vision-nano`, `vision-small` and `vision-large`) to `v0.11-preview` (`b18fef08e4c0de8ec87cf0e3e38a2af0a2799f76`, `ada246be334c88ed68efa75c2552ac2f244753dd` and `86a6f4642c308c362d2944102d020da25fd759d0`), updated the pinned Small and Base Text checkpoints to `v0.12-preview` (`61a32a90eb5c8296c059de5dbc71fb0ead941b17` and `8c9f4319b2c4438679ee054e227440ede8457298`), added the `v0.12-preview` tapped encoder digests while preserving compatibility with `v0.10-preview` and `v0.11-preview` local masking packs, and refreshed all Vision and Text policy preset tables (`sdk-1-d947c911e2df9bfb`).
- Switched the default `vision-nano` bundle graph from static `int8` to `fp16` (`13 ms` CPU latency, eliminating ConvNeXt static-INT8 score drift).
- Fixed a vision semantic-guard edge case where co-firing `vision/sexual/act` and `vision/animal/sex_act` on photos without confirming anatomy bypassed both sole-label guards.
- Added streaming antivirus adapters and a local socket interface for third-party engines. Byte callbacks remain supported. Select the provider explicitly when enabling malware checks. Implicit ClamAV selection is deprecated. See the [provider guide](docs/security.md#local-antivirus) for coverage, privacy and failure behavior.
- Added optional image matching for sampled frames and extracted images. Local PDQ matching uses the optional `pdq` extra. The experimental PhotoDNA connector requires separate approval and verification.
- Both HTTP clients use the [version 1 API](server/README.md#http-contract). Check the [compatibility guide](docs/compatibility.md) and inspect `plan()` for server capabilities before requesting optional output.
- RC1 raises minimum dependency versions. Use Python 3.11 or newer for [untrusted uploads](docs/security.md#python-and-untrusted-uploads). Python 3.10 remains available for the HTTP client and trusted local inputs.
- TypeScript now rejects `stopOnFlag: true` in `scanPolicies()` because comparisons require complete scoring. Omit the option on comparisons. Explicit values require a server with overrides enabled, even for `false`. Single scans still accept `true` when overrides are enabled.
- CPU remains the default for local scans and the server. Treat Core ML, CUDA and DirectML as experimental. Forced CUDA has changed decisions compared with CPU. See the [runtime support matrix](README.md#runtime-support) and [device benchmarks](docs/python-device-benchmarks.md).
- When upgrading from an earlier preview, compare decisions and coverage on representative inputs, especially near custom thresholds. Review the [changes to standard checks and custom callbacks](#before-upgrading).

## Python 0.1.0a15

- Fixed video resizing with FFmpeg 9. The encoder preserves frame timing with the option supported by the installed FFmpeg build.
- Fixed WebM resizing with FFmpeg 8.0 when a valid Opus track triggers a parser error at the end of the file.
- Fixed ClamAV readiness on platforms without Unix domain sockets. The local adapter reports the daemon as unavailable and malware scans remain incomplete.

## Python 0.1.0a14 and Node.js 0.1.0-alpha.7

The [Python package](sdk/python/README.md) now lives in `sdk/python` and the [Node.js package](sdk/typescript/README.md) in `sdk/typescript`. Run package-specific commands in the corresponding directory. Run [build and verification scripts](README.md#build-the-packages-from-source) from the repository root. The [server](server/README.md) and HTTP schemas remain at the top level.

These versions change the source layout and documentation. The scanner, client APIs and policy defaults are unchanged.

## Python 0.1.0a13 and Node.js 0.1.0-alpha.6

The packages include the original Apache License 2.0 text and retain the project copyright notice. The build checks the license before creating release files.

Both server images start on CPU. The NVIDIA image includes the CUDA runtime for explicit testing. Forced CUDA can change moderation decisions. Use the CPU result as the reference when testing your policies.

### Before upgrading

On x86-64 Linux, INT8 Text scores each message individually within a collected batch. This preserves the exact scores of isolated requests at custom cutoffs. Check throughput on your hardware if you process many prompts at once.

Standard scans now check document contents, exposed credentials and domain impersonation. Review decisions on a sample of your own inputs before switching traffic. Sensitive findings can also withhold previews.

Custom hostname, antivirus and speech callbacks now require `network="connected"`. The default `local` mode allows model downloads. Use `network="offline"` after provisioning the models to prevent downloads. See [Security and privacy](docs/security.md).

### Optional services

- Added a local reputation database with scoped rules, expiry, verification and rollback, an optional feed updater and an opt-in Google Web Risk hostname adapter.
- Added an opt-in signed reputation service with PhishDestroy and operator-curated rules. A separate updater downloads changed chunks and verifies the signed release before installing both sources together. See [Signed reputation updates](docs/intelligence.md).
- Added ClamAV container configuration, a readiness endpoint and an antivirus input limit of 128 MiB by default. Confirmed malware stops decoding.

### Resized media

Upgrade the [self-hosted server](server/README.md) before requesting resized media. Operators can enable image output with `--allow-frames` and video output with `--allow-video`. Both are off by default.

- Use `return_downscaled_media=True` in Python or `returnDownscaledMedia: true` in Node.js to request a resized image or video. Set `downscale` limits on the scanner or per call for resolution, byte budgets, video duration and frame rate. Server limits take priority.
- Resized still images support JPEG, WebP and PNG. Set `image_format` and `image_quality` in Python or `imageFormat` and `imageQuality` in Node.js. Both default to `"passthrough"`. Uploads that already fit return no copy.
- Added animation-preserving resizing for GIF, WebP and APNG under the existing image settings. The SDK verifies playback timing, frame count and looping and rechecks the encoded copy.
- Added a separate `oversized_image` check for decodable still images over 36 million pixels within the decoder limits. It reports the original dimensions and caps analysis at 4,096 pixels on the longest side. Malformed media, unsafe dimensions and oversized animations or video frames still trigger `client_crasher`.
- Single scans and policy comparisons can return a resized image when oversize is the only finding and the selected checks succeed. Set `return_downscaled_image=True` in Python or `returnDownscaledImage: true` in Node.js. The original decision stays unchanged and JSON omits image bytes.
- Added optional MP4, WebM, MOV and MKV output for larger videos. Set `video_format` and `video_quality` in Python or `videoFormat` and `videoQuality` in Node.js. Both default to `"passthrough"`. Resizing keeps supported containers and uses the source video bitrate as a quality guide. The SDK rechecks the encoded copy before returning it.

## Python 0.1.0a11

- The API releases queued requests when clients disconnect or time out. Shutdown waits for active work to finish before closing the scanner. Waiting scan groups keep their place in the media and prompt queues when checking for cancellation.
- Added an offline Linux image check for explicit CPU, automatic selection and the behavior of forced CUDA on a worker without a GPU. The hardware verifier checks the operating system and architecture against the recorded provider and validates labelled inputs before a strict run.
- Apple silicon users can measure updated Small and Base Text partitions. Automatic placement requires measurements against ordinary and fixed-shape CPU inference for the requested shape.
- Small and Base both accept version 3 local masking packs with verified whole-word exclusions for the optional insult label. No masking weights or vocabulary are included.

## Python 0.1.0a10

- Added examples comparing the relaxed, standard and strict presets with a custom policy that sends promotional messages to review.
- A cancelled async scan now frees its queue budget immediately if its worker has not started. Running calls keep their reservation until the worker exits. A cancelled adapter no longer strands other callers in its batch.
- On Apple silicon, Small Vision can share a single compiled Core ML program across one to eight tiles. The partition benchmark compares this route with both dynamic and fixed-shape CPU inference. Each tile count requires its own measurement.
- The standalone builder installs the wheel and source distribution in separate environments and checks the HTTP client and protocol examples before writing packages. The manual CI check compares the checksums from two clean builds.
- The client verifier can compare complete responses across SDK upgrades with `--compare`. Strict hardware checks now recompute parity and latency from the reports and apply a default score tolerance of 0.01.

## Python 0.1.0a9

- Added optional Core ML partitions for single-tile Large Vision and unpadded Base Text at 59, 62, 64 and 65 tokens. Nano can reuse sessions across tile counts. All three Vision sizes support a private compiled program cache.
- Added `scripts/benchmark_coreml_requests.py` to compare local requests including preprocessing. Automatic selection checks recorded request results and rejects ambiguous shapes and stale calibration.
- Compatible earlier masking packs retain their own encoder. The current Text checkpoint supplies all moderation results. Check `censor_model.separate_encoder` in the local plan to budget for the extra CPU work.
- Experimental version 3 Base masking packs support integrity-checked whole-word exclusions for the optional insult label. No masking weights or exclusion lists are distributed with the SDK.
- Updated the pinned Small and Base Text checkpoints to `v0.11-preview` (`17bb1b283f7d96abe9a0a1518a5a144222f17bee` and `66b3b2af743c1a792fc1991328b712ba2b80750c`) and refreshed all three Text policy preset tables from the 39,215-row validation split.
- Added the `v0.11-preview` tapped encoder digests so compatible local token-masking packs match the updated Text graphs while keeping earlier pack digests recognized.
- Updated the staged Nano, Small and Large bundle manifests with the new Text revisions, file sizes, SHA-256 digests and policy threshold checksums.

## Python 0.1.0a8

- Closing an async local scanner waits for cancelled workers to release their pending items and input bytes.
- On Apple silicon, Small Vision can use a new graph layout that reduces first-use compilation. Nano and Small Vision support reviewed profiles for 1, 2, 4 or 8 tiles. Small Text adds unpadded lengths of 8, 15, 16, 24 and 31 tokens. Existing 32-token profiles still work.
- The local Python clients, CLI and self-hosted server accept an optional directory for compiled Small Vision programs. The SDK checks cached files before reuse. Keep this directory private to the account that runs inference.
- Use `notsosafety warmup`, `scanner.warmup()` or the server's `--warmup` flag to prepare the selected models and reviewed partitions. Inspect the plan for preparation failures. A failure at one shape leaves other measured partitions available.

## Python 0.1.0a7

- Both local clients support reviewed Core ML profiles for three exact input shapes. Small Vision and Small Text keep their early layers on CPU. Nano Vision overlaps CPU and Core ML work across two groups of four tiles. These options require the `coreml` extra. No profile is enabled by default.
- Use `scripts/benchmark_coreml_partitions.py` in the source archive to compare against the original CPU model. Results include first use, warm median, p95, maximum score difference and changes in findings and decisions for all three presets.
- Optional local masking packs can require agreement from a second classifier before reporting an insult. Existing packs still work. The SDK includes no masking weights.

## Python 0.1.0a6

- Apple silicon users can opt into compiling and reusing exact input shapes for Core ML Audio Small, OCR detection and OCR recognition. In this mode Audio Base processes one window per native call. Compilation increases first-request time and memory use. The cache limits apply separately to each scanner.
- Automatic placement uses a specialized session only for an explicitly qualified profile row with matching dimensions. Existing dynamic profiles keep their original behavior. Pass `--threads` on the CLI to match the profile.
- Device benchmarks can capture shapes from the mixed workload, alternate CPU and accelerator trials and verify a local device profile. Every result is checked against CPU, including untimed warmups.

## Python 0.1.0a5 and Node.js 0.1.0-alpha.4

- On Apple silicon, Core ML now uses the same INT8 Vision and FP32 Audio files as the default CPU runtime. Some operations run on CPU. Expect different performance and remeasure placement before approving new profiles. The scanner ignores incompatible profiles from earlier exports.
- Large Vision processes one tile at a time on Core ML to limit memory use for videos, wide images and batches. Results retain the input order.
- The CLI and self-hosted service accept per-model and per-stage device maps in `--device` or `NOTSOSAFETY_DEVICE`. An explicit flag takes precedence. Only the operator controls placement on a server.
- The hardware checks now measure score changes across warmups, timed calls, individual video frames and sources. Use `--cpu-stages` with the mixed benchmark to evaluate split placement separately.
- Both HTTP clients enforce shared PNG budgets and check frame identities and decision consistency. Uploads and frame responses use bounded chunks. The client verification script can start the installed API on a temporary loopback port with `--local-server`.

## Python 0.1.0a4 and Node.js 0.1.0-alpha.3

These are preview packages for local evaluation. Python requires 3.10 or later. Node.js requires 20.3 or later and a self-hosted API. This release uses version 1 of the HTTP protocol.

- Short messages can make progress while another call decodes media. Pending requests share item and byte limits. Back off when the scanner reports a full queue.
- Cancelling a local or remote request signals the worker between processing steps. An active decoder or inference call can finish before the worker releases its slot.
- The API has separate upload and scan deadlines. Python and TypeScript reject inconsistent clear results. The request and result schemas and cross-client fixtures ship with this source archive.
- Video policy comparisons share one count and byte limit for PNGs. An image that affects several policies consumes the budget once. See each result's frame summary for truncation.
- Policy revisions now include calibration values. Refresh any caches that use these identifiers.
- Optional matching can complete phone numbers and street addresses identified in part by a compatible neural mask. No neural masking weights are included. Always review masked content before sharing.

CPU is the default for unqualified model and input combinations. Test accelerator placement on the target machine before relying on it. See the device benchmarks and load measurements in the `docs` directory.
