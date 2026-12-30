# Self-hosted NotSoSafety API

The server accepts text and attachments on the operator's infrastructure. Use the [Python](../sdk/python/README.md#call-the-self-hosted-api) or [Node.js](../sdk/typescript/README.md) client to connect.

## Start on loopback

For [untrusted uploads](../docs/security.md#python-and-untrusted-uploads), use Python 3.11 or newer and a current Pillow release in a virtual environment. Restrict Python 3.10 to trusted inputs. Install FFmpeg and ffprobe for video and compressed audio. To try RC2 on CPU, run the following commands from the repository root.

```sh
python -B -m pip install --no-compile './sdk/python[standard,server]'
notsosafety prefetch --model small
notsosafety-server --model small --offline --warmup
```

If you downloaded the [RC2 wheel](https://github.com/NotSoLLC/notsosafety/releases/tag/v0.1.0rc2), run `python -B -m pip install --no-compile './notsosafety-0.1.0rc2-py3-none-any.whl[standard,server]'` from its directory in place of the first command.

The service keeps one scanner open per worker. Set `NOTSOSAFETY_API_KEY` to a nonempty bearer token of printable ASCII characters without spaces if you require authentication. Use TLS, request limits and authentication before accepting network traffic. Keep access logs free of credentials and request bodies.

## Native Large vision

The optional Python backend runs the Large model in process. It verifies the model, calibration report and optional temporal weights against pinned checksums. Supply the matching model directories and the offline cache for your other checks. This example targets Linux with Python 3.12, CUDA 13, CUDA-enabled PyTorch and a driver with NVDEC support. FFmpeg and ffprobe are still required for the general file scanner.

Install the additional dependencies in a dedicated environment. For the optional hybrid decoder, use Rust 1.89 or newer and build the bundled video extension for the active Python installation. The example uses a temporary build directory.

```sh
export PYTHONDONTWRITEBYTECODE=1
python -B -m pip install --no-compile './sdk/python[standard,server,native,nvdec]'
gpu="$(python -B -c 'import pathlib,notsosafety.gpu as g; print(pathlib.Path(g.__file__).parent)')"
target="$(mktemp -d)"
PYO3_NO_PYTHON=1 cargo build --manifest-path "$gpu/native/Cargo.toml" --target-dir "$target" --locked --release --features pyo3/extension-module,pyo3/abi3-py310,video-avx512
install -m 755 "$target/release/lib_video_native.so" "$gpu/_video_native.abi3.so"
cargo clean --manifest-path "$gpu/native/Cargo.toml" --target-dir "$target"
export NOTSOSAFETY_HYBRID_WORKERS=1 NOTSOSAFETY_NVDEC_WORKERS=2
```

You can also run the Native Large backend directly from `notsosafety-server` without a custom wrapper script:

```sh
export NOTSOSAFETY_API_KEY="replace-with-your-token"
notsosafety-server --model small --vision large --offline --cache-dir "$MODEL_CACHE" \
  --native-vision-dir "$VISION_MODEL_DIR" --temporal-model-dir "$VIDEO_MODEL_DIR" \
  --require-acceleration --spool-dir "$UPLOAD_DIR" --warmup
```

Set `NOTSOSAFETY_VISION_API_KEY` to a second distinct bearer token to also enable the `/score`, `/score-animation`, `/decode-video`, `/metrics` and `/diagnostics/timings` routes alongside `/v1/*`.

Or create one backend per GPU process from Python. Give the two route groups independent secrets. Keep the service on a private interface and run one ASGI process per model instance.

```python
import os
from notsosafety import Scanner
from notsosafety.gpu import NativeVision
from notsosafety.gpu.server import create_app

vision = NativeVision(
    os.environ["VISION_MODEL_DIR"], temporal_dir=os.environ["VIDEO_MODEL_DIR"],
    device="cuda", require_acceleration=True,
)
scanner = Scanner(bundle="small", vision="large", vision_backend=vision,
                  network="offline", cache_dir=os.environ["MODEL_CACHE"], device="cpu")
app = create_app(scanner, api_key=os.environ["FILE_KEY"], vision_api_key=os.environ["VISION_KEY"],
                 spool_dir=os.environ["UPLOAD_DIR"], warmup=True)
```

`require_acceleration=True` checks BF16, CUDA graph capture, NVDEC, CUDA frame analysis and the fused hybrid decoder at startup. Omit it for hardware without all of those features. An explicit CUDA request still requires CUDA. The optional `NOTSOSAFETY_GPU_FREE_MIB` setting configures allocator headroom. Set `NOTSOSAFETY_GPU_PRESSURE_DIR` to a private directory shared with cooperating GPU processes for cache release notifications.

- Call `vision.score(buffers)` with encoded stills. Results retain their original positions. An undecodable image has a null result.
- Call `vision.score_animation(frames, timestamps_s)` with composited samples from one animation. Supply nondecreasing timestamps in seconds.
- Call `vision.decode_video(data, score=True, compact=True, temporal=True)` for an encoded clip. The temporal policy adds evidence to the first scored frame. Check frame coverage and flashing hazards separately.
- The vision key authorizes `/score`, `/score-animation`, `/decode-video`, `/metrics` and `/diagnostics/timings`. Supply `video_policy="large-video-1"` for temporal results and request compact scoring for video. The encoded clip endpoint defaults to 64 MiB.
- The file key authorizes the general SDK routes. Use `/v1/scan/file` for streaming up to 5,000,000,000 bytes. The file scanner uses its own sampling and coverage rules and shares calibrated frame inference with the clip endpoints. Its other checks run on CPU in the example.

The ASGI lifespan closes the scanner and model. If using the backend directly, call `vision.close()` once requests have finished.

## Run a prebuilt container

Prebuilt images are published to GitHub Container Registry from the reviewed Python wheel, without model weights bundled:

| Image tag | Platforms | Contents |
| --- | --- | --- |
| `ghcr.io/notsollc/notsosafety:0.1.0rc2` (`-cpu`) | `linux/amd64`, `linux/arm64` | Default CPU ONNX Runtime server with FFmpeg |
| `ghcr.io/notsollc/notsosafety:0.1.0rc2-cuda` | `linux/amd64` | ONNX Runtime CUDA server (starts on CPU; opt in with `NOTSOSAFETY_DEVICE=cuda`) |
| `ghcr.io/notsollc/notsosafety:0.1.0rc2-native` | `linux/amd64` | PyTorch CUDA 13 + NVDEC + compiled Rust hybrid video decoder |

Start the CPU server on loopback with a persistent model cache volume:

```sh
docker run --rm -p 127.0.0.1:8080:8080 \
  -e NOTSOSAFETY_API_KEY \
  -v notsosafety-cache:/srv/scanner/.cache/notsosafety \
  ghcr.io/notsollc/notsosafety:0.1.0rc2 --model small --warmup
```

Or run the hardened [Compose configuration](compose.yaml) (`read_only`, dropped capabilities, health check):

```sh
cd server
NOTSOSAFETY_API_KEY="replace-with-your-token" docker compose up -d
```

For offline use, populate the selected model cache first, then mount it read-only at `/models` and add `--offline --cache-dir /models`. The container runs as UID 10001 and needs read access. Match the model precision and device used for provisioning.

Each published manifest includes an SBOM and GitHub build provenance attestation:

```sh
gh attestation verify oci://ghcr.io/notsollc/notsosafety:0.1.0rc2 --owner NotSoLLC
```

## Build a container from source

From the repository root, build a single wheel in a fresh directory and copy in the [server Dockerfile](Dockerfile). The CPU image includes FFmpeg. Model weights download on demand into the scanner user's cache.

```sh
context="$(mktemp -d)"
python -B -m pip install --no-compile build
python -B -m build --wheel --outdir "$context" sdk/python
cp server/Dockerfile "$context/"
docker build --target cpu -t notsosafety:cpu "$context"
docker run --rm -p 127.0.0.1:8080:8080 -e NOTSOSAFETY_API_KEY \
  -v notsosafety-cache:/srv/scanner/.cache/notsosafety notsosafety:cpu --model small
```

Use `--target cuda --platform linux/amd64` for the ONNX Runtime NVIDIA image, or `--target native --platform linux/amd64` for the PyTorch CUDA 13 + NVDEC + Rust hybrid video image (add `--build-arg INCLUDE_PDQ=1` if you want local PDQ matching). Both `cpu` and `cuda` images start on CPU. To test ONNX CUDA on a compatible host, pass `--gpus all -e NOTSOSAFETY_DEVICE=cuda` to Docker. Forced CUDA can change moderation decisions. Compare scores, findings and decisions against the CPU reference with your own policies and inspect `settings.devices` before selecting a device.

### Verify a Linux image offline

Run from the repository root. Set `models` to an absolute directory containing the prefetched CPU checkpoints. Include both Text sizes and the OCR files. The following check uses a read-only root filesystem and an in-memory scratch directory. It compares explicit CPU and unprofiled automatic selection on text, audio, a rotated image and a captioned video. It checks actual provider placement, OCR text and boxes, frame pixels, scores, coverage, findings and decisions. Use `--expect-no-gpu` only when no GPU is visible.

```sh
models="$HOME/.cache/notsosafety"
docker run --rm --pull=never --network none --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=256m \
  -v "$models:/models:ro" -v "$PWD/scripts:/checks:ro" \
  --entrypoint python notsosafety:cpu -I -B /checks/verify_linux_image.py \
  --cache-dir /models --bundles nano small large --expect-no-gpu
```

For the NVIDIA image, replace `notsosafety:cpu` with your CUDA image tag and use `--platform linux/amd64`. Include the CUDA exports in the cache even for the no-GPU test. The runtime may need the Small Text FP16 graph before it can attempt to open a CUDA session. A missing file fails the test.

To exercise a real GPU, add `--gpus all` to the Docker options and replace `--expect-no-gpu` with `--expect-cuda`. The comparison requires CUDA compute on all six stages, unchanged decisions and OCR results, and a maximum score difference of 0.01 from CPU. A listed provider alone does not qualify a device. Run the labelled checks below before approving any automatic routes.

On a Linux x86-64 host with a compatible NVIDIA driver, build the CUDA target from the same wheel. Populate CPU and CUDA cache entries for all three bundles. Set `evaluation` to the absolute path of your labelled Text JSON Lines file as described in the [hardware checks](../docs/python-device-benchmarks.md#local-hardware-checks). The example runs under the invoking non-root user's numeric identity so it can write its reports. Provide a new empty report directory for each run.

```sh
docker build --platform linux/amd64 --target cuda -t notsosafety:cuda "$context"
reports="$(mktemp -d)"
docker run --rm --pull=never --network none --gpus all --read-only \
  --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,nosuid,size=512m \
  -v "$models:/models:ro" -v "$PWD/scripts:/checks:ro" \
  -v "$evaluation:/evaluation.jsonl:ro" -v "$reports:/reports" \
  --entrypoint python notsosafety:cuda -I -B /checks/check_hardware.py \
  --cache-dir /models --output /reports --device cuda --strict \
  --text-eval /evaluation.jsonl --runs 21
```

The strict check requires both allow and block examples, inputs close to each policy cutoff, actual compute on the selected provider, parity and better median and p95 latency. Review the reports before enabling an automatic profile. A failed placement check or a missing report leaves acceleration unqualified.

## HTTP contract

### Streaming a single large attachment

For a private deployment, pass an existing, dedicated disk directory as `spool_dir` and an API key to `create_app`. This enables `POST /v1/scan/file`. The default maximum is 5,000,000,000 bytes. Reduce it with `max_stream_bytes`. Keep enough free disk space for one upload per process and set `stream_timeout` in seconds to cover the transfer. The scan deadline is separate.

Send raw bytes with `Content-Type: application/octet-stream`, a positive `Content-Length` and bearer authentication. No multipart envelope, URL, server path or client policy overrides are accepted. The Python remote clients have a `scan_file(path)` method that streams the file and verifies the returned byte count and SHA-256. Set the client timeout to include both upload and scan time. Discover the enabled limit through `/v1/plan` under `capabilities.max_stream_bytes`.

The server permits one streaming request per worker and removes the temporary file after processing. The decoder can seek across a completed media file without buffering it in memory. Large non-media containers beyond the normal inspection budget and checks that require a byte-only malware provider return incomplete coverage. Check the decision, errors and coverage before release. Existing multipart and batch limits still apply to their respective routes.

### Using an existing inference engine

An operator may supply a `vision_backend` to `Scanner`. The backend provides `size`, `device`, `precision`, `revision`, `ready()`, `vision_batch(images)` and `close()`. The size must match the selected vision model. Return one dictionary of calibrated label probabilities per image, in input order. Incompatible or missing results mark the check as failed. The scanner records the actual provider and revision and skips local vision weight loading.

### Standard requests

`GET /health` reports that the service is running. All four versioned endpoints accept POST and optional `Authorization: Bearer <token>`. Send JSON for text-only requests. For an upload, use multipart form data with an `options` field containing a JSON object and one or more file fields.

| Path | Body | Response |
| --- | --- | --- |
| `/v1/plan` | `{}` or an optional `kind` and `has_audio` | Models, device choices, checks, policy, thresholds and operator capabilities |
| `/v1/scan` | `text`, a `file` part, or both | One result |
| `/v1/scan/batch` | `items` array of up to 32 inputs. Attachments use zero-based `file_0`, `file_1` and so on for each corresponding item index. | An ordered array of results |
| `/v1/scan/policies` | One scan with up to 16 distinct `policies` | Results keyed by policy name |

```sh
curl -fsS -H 'Content-Type: application/json' -d '{"kind":"text"}' http://127.0.0.1:8080/v1/plan
curl -fsS -F 'file=@photo.jpg' -F 'options={"text":"An image"}' http://127.0.0.1:8080/v1/scan
```

A successful JSON scan has `schema_version: 1`. A completed scan can report partial coverage and a decision of `incomplete`. Inspect `coverage` and `errors` before acting on a result. If requested and permitted, returned PNGs use a `multipart/mixed` response. The first part contains JSON with frame metadata. Each `part_id` identifies a PNG by its MIME Content-ID. Policies that flag the same sample share one image part. Different samples have distinct parts even when the pixels match.

The scanner returns up to 16 flagged frames by default when frame output is enabled. Use `max_flagged_frames` (up to 32) and `max_flagged_bytes` (up to 16 MiB) for the whole comparison. The combined response limit is 64 MiB. Check each policy’s `frame_summary` for truncation.

Clients can request `return_downscaled_media: true` on a single scan or policy comparison. Permissions follow the uploaded bytes. Use `--allow-frames` for resized images and flagged frames and `--allow-video` for resized videos. The server requires an explicit request even if local scanner defaults enable output. The type-specific request flags take precedence.

Set host limits using `--max-image-side`, `--max-image-bytes`, `--max-video-long-side`, `--max-video-short-side`, `--max-video-bytes`, `--max-video-seconds` and `--max-video-fps`. Inspect `capabilities.downscale` for the configured values. Clients can tighten these limits with a `downscale` object such as `{"max_image_side": 1024, "max_video_bytes": 8388608}`. The response reports effective limits in `settings.downscale`.

Check `capabilities.return_downscaled_image` before requesting resized images. The `downscaled_image` field describes a separate multipart part with ID `downscaled-image` and MIME type `image/jpeg`, `image/webp`, `image/gif` or `image/png`. Eligible policies share one part. The image has a separate 16 MiB limit and a maximum side of 4,096 pixels. Oversized originals stay blocked. Stricter output limits can also yield a smaller copy of a clear image.

Animated GIF, WebP and APNG use `--allow-frames` and the image limits. An animation response has `media.kind` set to `animation` and includes `media.frame_count`. Pass-through and JPEG preferences retain the original format. WebP and PNG preferences request animated WebP and APNG respectively. The original and resized animation must both pass with `client_crasher` enabled. The server withholds copies that exceed the conversion budgets or fail playback checks.

Set image defaults with `--image-format webp --image-quality 85`. Clients can override either setting in `downscale`, for example `{"image_format": "jpeg", "image_quality": 90}`. Both default to `"passthrough"`. Resizes keep JPEG, WebP or PNG where available and use PNG for other stills. JPEG reuses compatible source settings or uses quality 90 and flattens transparency on white. WebP defaults to lossless. Set quality from 1 to 100 for lossy JPEG or WebP. PNG is always lossless. Format and quality alone never trigger a copy. Flagged frames remain PNG.

Enable `--allow-video` separately for `return_downscaled_video: true`. Check `capabilities.return_downscaled_video`. Eligible videos can return a part with ID `downscaled-video` and MIME type `video/mp4`, `video/webm`, `video/quicktime` or `video/x-matroska`.

Set video defaults with `--video-format webm --video-quality 80`. Clients can override either in `downscale`, for example `{"video_format": "mp4", "video_quality": 85}`. Both default to `"passthrough"`. Resizing keeps MP4, WebM, MOV or MKV and uses MP4 for other containers. Pass-through quality uses the measured source video bitrate as a guide during re-encoding. Numeric quality ranges from 1 to 100. Higher settings request higher quality within the byte limit. A clip that already fits returns no copy.

FFmpeg needs libvpx-vp9 and libopus for WebM, or libx264 and AAC for MP4, MOV and MKV. Allow time for a full transcode and a second scan. The server accepts clips up to 120 seconds and 60 fps for conversion and limits each output to 32 MiB. Each policy must pass both scans to receive a reference to the shared part.

The default combined upload limit is 128 MiB including multipart boundaries and metadata. JSON bodies and multipart options are limited to 1 MiB. Each file must also fit the scanner’s input limit. Each multipart field allows up to 16 KiB of header names and values. Returned images are limited to 16 MiB in total. The service rejects invalid options before scanning. Status 401 indicates authentication failure, 403 a disallowed option, 413 an exceeded byte limit, 422 an invalid request and 503 a busy or unavailable service.

## Deadlines and cancellation

The default upload deadline is 60 seconds. The scan deadline starts after the upload finishes and defaults to 120 seconds. Set positive seconds with `--upload-timeout` and `--scan-timeout` or pass `upload_timeout` and `scan_timeout` to `create_app`. A slow upload returns 408. A scan that exceeds its deadline returns 504. Inspect `plan()["capabilities"]` for the active deadlines, byte limits and admission limit.

If the connection drops, the service closes unfinished uploads and signals any running scan to stop. A native operation can finish before cancellation takes effect. The worker keeps its admission slot until that work ends. Other scans sharing the same batch can continue.

Both Python clients accept `timeout` in seconds, defaulting to 60, and `max_connections`, defaulting to 16. The client deadline covers waiting for a slot, reading paths, sending the request and receiving the result. Choose a timeout that leaves room for the upload and the model’s first run. Client timeouts raise `RemoteError`. Server errors include `status_code`. Neither failure is a completed scan.

Cancel an async request with `task.cancel()`. In blocking code pass a `threading.Event` as `cancel_event` on an individual call and set it from another thread. The call raises `concurrent.futures.CancelledError`. Use a context manager or close the client when finished to cancel outstanding requests and release the pool. Closing more than once is safe.

## Operator controls

- `--policy` selects the default preset. Repeat `--allow-policy` to restrict explicit presets and the base preset for custom policies, or pass `--no-allow-policies` to reject all client policy overrides. By default the standard scanner offers all three built-in presets. Setting a stricter default or custom client thresholds locks out replacement policies unless enabled.
- `--spool-dir`, `--max-stream-bytes` and `--stream-timeout` enable streamed `POST /v1/scan/file` uploads (requires `NOTSOSAFETY_API_KEY` and an existing private directory).
- `--native-vision-dir`, `--temporal-model-dir`, `--require-acceleration`, `--vision-device`, `--vision-batch-size`, `--vision-video-decode` and `--no-cuda-graphs` configure the in-process PyTorch Large vision backend. Set `NOTSOSAFETY_VISION_API_KEY` to a separate token to also expose the native clip routes.
- `--allow-overrides` enables custom policies, masking and request-specific thresholds, sampling and check exclusions. Use it only for trusted clients. `--allow-frames` separately permits image output.
- `--censor ip_address,financial` enables structured masking for messages and captions. Repeat `--censor-word` to add literal words. `--rescan-censored` scores the display copy separately. Only operators can supply `--censor-dir` for a compatible local CPU span pack. A pack with its own encoder uses an extra CPU session per worker when neural masking is requested. Clients can check `plan().capabilities.censor_kinds` for available overrides.
- `--max-pending` controls admission and `--max-request-bytes` limits the combined request. `--batch-wait-ms` optionally combines concurrent scans. Explicit batches dispatch immediately. A full queue returns 503 with a `Retry-After` header.
- `--device`, `--threads` and `--device-profile` apply to the whole worker. Use `create_app(scanner, ...)` from `notsosafety.omni.server` to supply a custom scanner with opt-in checks or local adapters.

### Choose devices for each model

Both `notsosafety` and `notsosafety-server` accept a device name or a JSON object through `--device` or `NOTSOSAFETY_DEVICE`. A command-line flag overrides the environment variable. Device selection stays with the operator. The HTTP API rejects device overrides.

```sh
notsosafety plan --device '{"vision":"auto","text":"cpu","ocr":{"orientation":"cpu"}}'
NOTSOSAFETY_DEVICE='{"vision":"cpu","text":"cpu","audio_events":"coreml","ocr":{"detection":"coreml","orientation":"cpu","recognition":"coreml"}}' notsosafety-server --model small --threads 4 --coreml-specialize
```

The second command requires a compatible Apple silicon installation with Core ML. It compiles recurring Audio Small and OCR input shapes on first use. Each worker can cache two Audio Small shapes, two detection shapes and four recognition shapes. Audio Base processes one window per native call to avoid switching batch sizes. Budget extra memory and time for compilation, including when new image widths arrive. For short-lived workers, omit `--coreml-specialize` or use CPU. Clients cannot set this flag. You can set `ocr` as a whole or choose `detection`, `orientation` and `recognition` independently. Omitted stages use `auto`, which stays on CPU without a qualified profile for that input. An unavailable forced device raises an error for an enabled stage. Inspect `requested_device` in the plan and `settings.devices` after a scan.

### Prepare reviewed Vision programs

After measuring and reviewing a version 2 profile on the deployment host, use a private directory owned by the service account. These options also work with a server running outside Docker on Apple silicon.

```sh
notsosafety-server --model small --device auto --device-profile reviewed.json --threads 4 --coreml-cache-dir "$HOME/.cache/notsosafety/coreml" --warmup --offline
```

Warmup takes place before the API accepts requests. Inspect `devices` in the plan and scan settings to check the selected routes. Small can share a compiled program across tile counts when the streaming route has been measured and approved for each count. Nano shares the program for one and two tiles. Large supports one tile per call on this route. A missing or untrusted cache entry that fails integrity checks leaves the affected route on CPU. Stop all workers using the cache before clearing its `notsosafety-coreml-v1` subdirectory. The server accepts cache paths only from its operator.

## Verify the clients offline

After building the image and installing the Python wheel with the standard extra, prefetch the requested CPU bundles. Use Node.js, npm, Docker, FFmpeg and ffprobe on the test machine. Run from the repository root. This example uses the npm package from the [local build](../README.md#build-the-packages-from-source).

```sh
python -I -B scripts/verify_sdk_clients.py --image notsosafety:cpu --package ./release/notsosafety-0.1.0-rc.2.tgz --bundles nano small large
```

With Docker, add `--linux-clients node:22-slim` to repeat the comparison with both Python HTTP clients inside the server image and the packed TypeScript client in the named Linux Node.js image. Supply one or more locally available, trusted image tags. The test containers share the service network namespace and use its loopback address. They receive a temporary key and a read-only directory of generated test inputs and client code. The local model cache stays with the server.

For an installed Python service, replace `--image notsosafety:cpu` with `--local-server`. This uses the wheel with the `standard,server` extras, generates a temporary API key and binds a loopback port selected by the operating system. Each report identifies the server used.

The script generates a card, a one-second clip, a tone, an animated image, an archive and file safety examples. It starts a temporary loopback server with a random key, read-only model cache, overrides and PNG output enabled. The test checks authentication, single scans, ordered batches and three policies. A test-only cutoff of zero exercises the frame transport on harmless input. The script compares decisions, executed checks, policy revisions, flagged labels and frame references across five clients. It also checks masking, rescoring and incomplete results. For the three HTTP clients it compares the full result except timings, including SHA-256 digests of the PNGs. Optionally add `--censor-dir` to exercise compatible CPU packs, `--validate-schema` with jsonschema installed to validate result bodies, or `--remote-python` with a separate Python executable to check a base-only install. It stops the container after the comparison.

The [request definitions](../schema/scan-request-v1.json) cover the JSON body or multipart options. Select `#/$defs/plan`, `#/$defs/scan`, `#/$defs/batch` or `#/$defs/policies` for the target route. The server also enforces the presence of uploads, supported labels and permissions.

The shared [result schema](../schema/scan-result-v1.json) describes individual results. The first JSON part of a multipart response adds a `part_id` to each returned frame. Python and Node.js remove that transport identifier when serializing client results.

### Image checks without model files

For a quick check in CI, use the source archive with the installed image. This verifies the non-root runtime, FFmpeg tools, ONNX Runtime import and actual file scanning on a generated ZIP and a file with a misleading name. The cache-based test above is still needed to verify model execution.

```sh
docker run --rm --pull=never --network none --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=128m \
  -v "$PWD/scripts:/checks:ro" --entrypoint python notsosafety:cpu \
  -I -B /checks/verify_linux_image.py --runtime-only
```

## Local antivirus

Use a [local antivirus adapter](../docs/security.md#offline-socket-adapter) with `--antivirus-socket` or pass a custom scanner to `create_app`. The optional Compose example below uses ClamAV. An HTTP client cannot select a provider or send provider credentials.

The [Compose configuration](antivirus/compose.yaml) defaults to the prebuilt CPU image (`NOTSOSAFETY_IMAGE`) and shares a Unix socket with a network-isolated ClamAV daemon. Set `NSS_MODELS` to the directory of prefetched models readable by UID 10001 and set `NOTSOSAFETY_API_KEY` for authentication. The API binds only to loopback on the host.

The daemon needs an initial database. For an offline installation, provision current, trusted ClamAV databases in the Compose `signatures` volume before starting the service. To explicitly download official definitions and opt into ongoing updates instead, run the following from the SDK source directory. Only the definitions service needs access to the signature mirror.

```sh
cd server/antivirus
docker compose --profile updates build antivirus definitions
docker compose --profile updates run --rm definitions freshclam
docker compose --profile updates up -d
curl --fail http://127.0.0.1:8080/ready
docker compose --profile updates down
```

With preloaded definitions, omit the first download and run `docker compose up -d --build` without the updates profile. Use `docker compose down` to stop the services. A fresh volume with no definitions cannot start the daemon. Keep the antivirus socket private. See the [ClamAV container guidance](https://docs.clamav.net/manual/Installing/Docker.html) for memory planning.

The server accepts `--network`, `--only`, `--antivirus-socket`, `--antivirus-timeout`, `--clamav`, `--malware`, `--clamav-socket`, `--clamav-max-bytes`, `--clamav-timeout`, `--link-list`, `--reputation-db`, `--web-risk`, `--pdq-list`, `--pdq-distance`, `--pdq-quality` and `--photodna-endpoint` (with `NOTSOSAFETY_PHOTODNA_KEY`) at startup. To add offline reputation checks to the Compose example, mount the database read-only and append `--reputation-db` and the container path to the scanner command. See [Security and privacy](../docs/security.md) for provisioning and feed formats.

`GET /health` tests liveness. `GET /ready` returns 503 if a selected database or local antivirus is missing or stale. It exposes only a boolean. Keep scan overrides disabled for untrusted clients. They cannot change network mode or supply providers through any request.
