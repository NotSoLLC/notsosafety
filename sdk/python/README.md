# NotSoSafety for Python

Use `Scanner` or `AsyncScanner` to run checks locally or [connect to a self-hosted API](#call-the-self-hosted-api). The same clients support text, attachments and captions.

[First scan](#start-with-a-local-scan) · [Policies](#compare-presets-and-a-custom-policy) · [Models](#choose-a-model-and-checks) · [Devices](#choose-a-device) · [Batching](#batching-and-cancellation) · [Results](#interpret-a-result) · [Media output](#return-smaller-images-and-videos) · [Optional checks](#optional-checks)

## Start with a local scan

Use Python 3.11 or newer in a virtual environment for [untrusted uploads](../../docs/security.md#python-and-untrusted-uploads). Python 3.10 supports the HTTP client and trusted local inputs. The `standard` extra runs the models on CPU. Install FFmpeg and ffprobe on your executable search path for video and compressed audio.

To install from source, run this command from the repository root or the top level of the full SDK source archive.

```sh
python -B -m pip install --no-compile './sdk/python[standard]'
```

You can install `"notsosafety[standard]==1.0.0"` from PyPI, or download the wheel and `SHA256SUMS` from the [1.0.0 release](https://github.com/NotSoLLC/notsosafety/releases/tag/v1.0.0). In the download directory, compare the output of `shasum -a 256 notsosafety-1.0.0-py3-none-any.whl` on macOS or `sha256sum notsosafety-1.0.0-py3-none-any.whl` on Linux with the matching entry. Then install the wheel.

```sh
python -B -m pip install --no-compile './notsosafety-1.0.0-py3-none-any.whl[standard]'
```

For text alone, replace `standard` with `text` in your install command. Inspect the plan and scan a message. The first scan downloads missing model files from Hugging Face.

```sh
notsosafety plan --model small --only text
notsosafety scan --model small --only text --text 'Hello world' --json
```

```python
from notsosafety import Checks, Scanner, ScanInput

with Scanner.from_pretrained("small", checks=Checks.only("text"), device="cpu") as scanner:
    result = scanner.scan(text="A walk in the park.")
    print(result.decision, result.coverage.text.status)
    for item in scanner.scan_batch([ScanInput(text="Hello"), ScanInput(text="Good morning")]):
        print(item.decision)
```

For attachments, install `standard` and omit `checks=Checks.only("text")` when creating the scanner. Use `scanner.scan(path, text=caption)` to check a file and its caption. Bytes and in-memory buffers work too. `notsosafety scan ./uploads --json` emits one JSON record per input and writes diagnostics to stderr.

## Compare presets and a custom policy

All three presets retain `text/sexual/suggestive` as a context score. The score can contribute to child safety decisions. On its own it does not flag a message. To flag it independently, set an explicit action such as `Policy("catalog", actions={"text/sexual/suggestive": "review"})`. A custom threshold for this label enables blocking in its configured scope unless you also select another action.

The default preset is `standard`. For a single scan, pass `policy="strict"` to `scanner.scan()` or add `--policy strict` to the CLI. Use `scan_policies()` to compare decisions in one pass.

Suppose a forum lets moderators review promotions. Start from `standard`, set a spam threshold of 0.40 and choose `review` for that label. Other rules still apply and can block the message.

```python
from notsosafety import Checks, Policy, Scanner

spam = "text/scam/spam"
forum = Policy(
    name="forum",
    preset="standard",
    thresholds={spam: 0.40},
    actions={spam: "review"},
)

with Scanner.from_pretrained("small", checks=Checks.only("text")) as scanner:
    results = scanner.scan_policies(
        text="Get 50% off today only!",
        policies=["relaxed", "standard", "strict", forum],
    )
    for name, result in results.items():
        print(name, result.decision)
```

On CPU, Small scored this message at 0.442 for spam. That falls below the relaxed threshold and exceeds the other three.

```text
relaxed clear
standard block
strict block
forum review
```

To use just the custom policy, call `scanner.scan(text="Get 50% off today only!", policy=forum)`. Choose a unique name for each policy and test thresholds on your own messages. A self-hosted server accepts custom policies only with `--allow-overrides`. Enable this only for trusted clients because they can also disable checks.

See [example policies](examples/policies.json) for different thresholds by image type and [upgrade notes](../../CHANGELOG.md#before-upgrading) for changes to standard scans and custom callbacks.

## Choose a model and checks

| Bundle | Vision | Text | Audio |
| --- | --- | --- | --- |
| `nano` | Nano | Small | Small |
| `small` | Small | Small | Small |
| `large` | Large | Base | Base |

Select a different checkpoint for any family, for example `Scanner.from_pretrained("small", text="base", audio_events="base")`. Nano Vision has four labels. Check available labels with `plan()` before defining custom thresholds. Default checks include Vision, messages, OCR, QR content, acoustic events, media hazards, attachment structure, document contents, credential exposure and brand impersonation. Use `checks=Checks.only("text", "vision")` to limit work, or pass `disable={"ocr"}` to an individual scan.

Models download from pinned Hugging Face revisions when first needed. To provision an offline installation, run `notsosafety prefetch --model small` with the same checks and device selection, then use `--offline` or `local_files_only=True`. Artifacts are verified using file sizes and SHA-256 digests. Pass `cache_dir` to choose another cache. Keep this directory writable during provisioning.

For Text Small and Base, the SDK downloads the root `config.json` from a separately pinned revision. It contains the same ONNX metadata as the file in `onnx/` and uses the same cache location. An existing verified cache needs no further downloads.

See [Security and privacy](../../docs/security.md) for details on network modes, local checks and antivirus setup. [Signed reputation updates](../../docs/intelligence.md) explains how to update a local database separately from scans.

## Choose a device

Install one local runtime per environment. The extra `standard` selects CPU, `coreml` targets Apple silicon on macOS 14 or later with Python 3.11 or later, `cuda` targets Linux x86-64 NVIDIA and `directml` targets Windows x86-64. Verify accelerator behavior on your hardware. `device="auto"` uses CPU until a local benchmark profile qualifies an accelerator for the exact model and input shape. A forced device raises an error if it cannot run. Inspect the actual provider and fallback reason in `result.settings.devices`.

Use CPU when you require the same decisions as the default models. Forced CUDA uses different model exports and can change decisions, including allowing a message blocked on CPU. Even a small score difference can change a custom cutoff. Test against your own policies before using any accelerator.

On Apple silicon, this map sends Audio, OCR detection and OCR recognition to Core ML. Vision, Text and OCR orientation stay on CPU. Use the same object as the Python `device` argument, or pass it as JSON to the CLI or server.

```sh
notsosafety plan --threads 4 --coreml-specialize --device '{"vision":"cpu","text":"cpu","audio_events":"coreml","ocr":{"detection":"coreml","orientation":"cpu","recognition":"coreml"}}'
```

For repeated scans in a long-lived process, set `coreml_specialize=True` with this map in either local Python client. The CLI and server accept `--coreml-specialize`. When using a device profile, set `--threads` to the measured thread count. Reusing compiled shapes can reduce warm latency. Allow extra time and memory on first use. A single scan may be faster on CPU.

On Apple silicon the `coreml` extra can split INT8 Vision and Text inference between CPU and Core ML. Use `device="auto"`, a reviewed version 2 `device_profile` and the measured thread count. Supported inputs include 1, 2, 4 or 8 Nano or Small Vision tiles, one Large Vision tile, and one unpadded Text input. Small Text supports 8, 15, 16, 24, 31 or 32 tokens. Base Text supports 59, 62, 64 or 65 tokens. Unmeasured shapes stay on CPU.

For repeated Vision scans, pass `coreml_cache_dir` to either local Python client or `--coreml-cache-dir` to the CLI or server. Use a trusted, private local directory. It stores compiled model weights. Run `notsosafety warmup` with the same options to prepare programs before serving requests. See [Python device benchmarks](../../docs/python-device-benchmarks.md) for measurement, hardware limits and cleanup.

Measurements apply to specific hardware and inputs. A forced Core ML provider can change individual scores and decisions. For sensitive workflows, verify the chosen configuration with the [hardware checks](../../docs/python-device-benchmarks.md#local-hardware-checks). On a server, the operator controls placement.

## Native Large vision inference

Use [the native backend](../../server/README.md#native-large-vision) for calibrated PyTorch inference, fixed batches on CUDA, hardware video decoding and temporal scoring. You can use it directly or share one instance with a scanner. Its optional dependencies load only when you import `notsosafety.gpu`.

## Batching and cancellation

```python
from notsosafety import AsyncScanner, Batching

async def moderate(message):
    async with await AsyncScanner.from_pretrained(
        "small", batching=Batching(max_wait_ms=2), device={"vision": "auto", "text": "cpu"}
    ) as scanner:
        return await scanner.scan(text=message)
```

Explicit batches accept up to 32 inputs. Optional batching collects concurrent scans for a bounded interval. The collector keeps at most 128 requests and 128 MiB of input bytes by default, including groups waiting for inference. Set `max_pending_items` and `max_pending_bytes` in `Batching` to adjust these limits. Handle `BatchFull` by backing off. Results include `queue_ms` from input readiness to collection, `collect_ms` for decoding and other input checks, `batch_score_ms` shared by the group and `total_ms` for that input. Shared times overlap across requests.

Use `python -I -B scripts/benchmark_mixed_batches.py --output mixed.json` from the repository root with a cached Small bundle, FFmpeg and ffprobe to compare serial, batch and concurrent scans. It verifies decisions, coverage, labels and finding positions against a serial reference.

Concurrent short messages can run while a video is decoding. Cancelling a scan stops work between stages, frames and batches. A native operation already in progress may run to completion. See [Scanner load and cancellation](../../docs/sdk-load.md) for the measurements and how to reproduce them.

Video early stopping is opt-in with `stop_on_flag=True`. It stops further Vision classification on a blocking frame while enabled hazard and OCR checks continue. Policy comparisons require complete scoring.

## Interpret a result

`decision` is `clear`, `review`, `block` or `incomplete`. Check `coverage` and `errors` even for a block. A flag remains in force when another check fails. A clear result applies only to the checks that ran. Review scores near your cutoffs on representative data before using a policy in production.

Use `result.to_dict()` for JSON. Raw uploads, extracted text and frame bytes are excluded. If enabled, `return_flagged_frames=True` returns PNG buffers separately. Handle them as sensitive content. Comparisons share one frame count and byte limit across all policies. The earliest matching frames take priority. A frame shared by several policies counts once.

## Return smaller images and videos

Set `return_downscaled_media=True` on the scanner or on a single `scan()` or `scan_policies()` call. Read the optional image or video from `result.downscaled_media`. The original file and its decision stay unchanged. A missing copy means there was no need to resize, the input was ineligible, or a check or conversion failed. Check the decision before sharing any original.

```python
from pathlib import Path
from notsosafety import DownscaleSettings, Scanner

limits = DownscaleSettings(
    max_image_side=2048,
    max_image_bytes=4 * 1024**2,
    image_format="webp",
    image_quality=85,
    max_video_long_side=1280,
    max_video_short_side=720,
    max_video_bytes=8 * 1024**2,
    video_format="webm",
    video_quality=80,
)

with Scanner.from_pretrained("small", return_downscaled_media=True, downscale=limits) as scanner:
    result = scanner.scan("photo.jpg", downscale={"max_image_side": 1024})
    media = result.downscaled_media
    if media is not None:
        extensions = {"video/quicktime": "mov", "video/x-matroska": "mkv"}
        extension = extensions.get(media.mime_type, media.mime_type.split("/")[1])
        Path(f"resized.{extension}").write_bytes(media.buffer)
        print(media.width, media.height, len(media.buffer))
```

A dictionary overrides only the named settings for this call. A `DownscaleSettings` object supplies a complete set. Inspect the effective settings in `result.settings.downscale` when output is requested. Each `max_` setting takes a positive integer up to the default shown below. Remote servers can enforce lower limits.

| Setting | Default | Effect |
| --- | ---: | --- |
| `max_image_side` | 4,096 | Longest image edge in pixels |
| `max_image_bytes` | 16 MiB | Encoded image byte budget |
| `image_format` | `"passthrough"` | Keep JPEG, PNG or WebP, or choose `"jpeg"`, `"png"` or `"webp"` |
| `image_quality` | `"passthrough"` | Preserve quality where possible, or choose an integer from 1 to 100 for JPEG or WebP |
| `max_video_long_side` | 1,920 | Longer video edge in pixels, minimum 2 |
| `max_video_short_side` | 1,080 | Shorter video edge in pixels, minimum 2 |
| `max_video_bytes` | 32 MiB | Video byte budget including audio |
| `max_video_seconds` | 120 | Maximum source duration for conversion |
| `max_video_fps` | 60 | Maximum source frame rate for conversion |
| `video_format` | `"passthrough"` | Keep a supported container, or choose `"mp4"`, `"webm"`, `"mov"` or `"mkv"` |
| `video_quality` | `"passthrough"` | Use the source bitrate as a guide, or choose an integer from 1 to 100 |

The individual switches `return_downscaled_image` and `return_downscaled_video` take precedence over the grouped setting. For example, use `return_downscaled_video=False` to skip transcoding. The individual result fields reference the same copy. JSON includes metadata under `downscaled_image` or `downscaled_video` and omits the bytes. Explicit `scan_batch()` calls omit binary copies.

### Still images

By default only `hazard/oversized_image` triggers a resized image. This means a decodable still above 36 million pixels within the decoder limits. The original remains blocked. A lower custom side or byte limit can also request a copy of a clear still without changing its verdict. Keep the `oversized_image` check enabled. A size-only scan says nothing about content.

Format and quality apply independently and only when a copy is needed. An upload that already fits returns `None` even when you request a different format. To restore both defaults for one call, pass `downscale={"image_format": "passthrough", "image_quality": "passthrough"}`.

* **JPEG** reuses compatible source quantization tables and chroma subsampling. When these are unavailable, including conversions from other formats, the default quality is 90. JPEG composites transparency onto white.
* **WebP** defaults to lossless encoding because the original quality number cannot be recovered. Set a numeric quality for lossy WebP. Both modes preserve transparency.
* **PNG** is lossless, preserves transparency and ignores numeric quality. Other supported still formats convert to PNG by default.

The SDK reuses the analysis pixels and removes source metadata. It reduces dimensions further if necessary to meet the byte budget. It rechecks JPEG, WebP and any further resized PNG before returning the copy. Another finding or failed check prevents delivery. Check `result.errors` and `result.media.get("downscaled_image_error")` for failures.

`hazard/client_crasher` covers malformed media and hard limits. For stills those limits are 67,108,864 pixels, 16,384 pixels per side and a 32:1 aspect ratio. Videos and animations retain a limit of 36 million pixels per frame.

### Animated images

GIF, animated WebP and APNG use the image output switch and image size limits. A clip that already fits returns no copy. The SDK resizes the full sequence, including frames outside the moderation sample. It checks the frame count, delays and loop behavior, then scans the encoded animation again. Both scans must be clear with `client_crasher` enabled.

```python
result = scanner.scan(
    "sticker.gif",
    return_downscaled_media=True,
    downscale={"max_image_side": 512, "max_image_bytes": 2 * 1024**2,
               "image_format": "passthrough"},
)
if result.downscaled_media is not None and result.media.kind == "animation":
    print(result.downscaled_media.mime_type, result.media.frame_count)
```

Pass-through keeps the source format. A JPEG preference also keeps the source format so playback survives. Choose `"webp"` for animated WebP or `"png"` for APNG. WebP honors `image_quality`. GIF and APNG ignore numeric quality. A separate APNG poster is preserved in APNG output and prevents conversion to WebP.

To bound memory and decoding work, conversion accepts up to 600 frames, 120 seconds per play and 536,870,912 total source pixels across all canvases. The SDK may further reduce the dimensions to fit 33,554,432 total output pixels or the byte budget. If it cannot preserve playback within the limits, it withholds the copy. Check `result.media.get("downscaled_image_error")` for the reason.

### Videos

The SDK keeps the source container for MP4, WebM, MOV and MKV and uses MP4 for other supported video inputs. To override both settings for one clip, use `scanner.scan("clip.mov", return_downscaled_media=True, downscale={"video_format": "webm", "video_quality": 80})`. If the clip already fits, the result has no copy. Format and quality alone never trigger conversion.

Resizing requires re-encoding. The original encoder quality is usually unavailable, so pass-through quality uses the measured video bitrate as a guide. Higher numeric settings request higher quality and generally produce larger files. The byte budget always applies. The SDK preserves the aspect ratio and includes the first audio track when present.

| Container | Returned MIME type | Video | Audio |
| --- | --- | --- | --- |
| MP4 | `video/mp4` | H.264 | AAC |
| WebM | `video/webm` | VP9 | Opus |
| MOV | `video/quicktime` | H.264 | AAC |
| MKV | `video/x-matroska` | H.264 | AAC |

The scanner needs FFprobe and FFmpeg with libx264 and AAC for MP4, MOV and MKV, or libvpx-vp9 and libopus for WebM. The original must be clear with `client_crasher` enabled and no detected hazards. The scanner inspects source frames for stream changes, verifies the encoded video and rechecks each copy using the selected checks and sampling settings. Only policies that pass both scans can receive a copy.

Allow extra time for encoding and rescanning. Clips exceeding the configured duration or frame rate, or 7,200 frames, are ineligible. Failed encodes and partial or over-budget files are withheld. Check `result.media.get("downscaled_video_error")` for failures.

## Optional checks

- Use `Checks(whisper=True)` and the `standard,whisper` extras for local speech transcription above the 0.40 speech gate. With `whisper="always"`, transcription can run independently of acoustic events. In connected mode an explicit `transcriber(samples, sample_rate)` adapter may return dictionaries containing `start_s`, `end_s` and `text`. Results include transcript scores and timestamps.
- Select `censor={"ip_address", "custom"}` with `censor_words=["Project Orchid"]` for a masked display copy. The structured kinds are `ip_address`, `government_id`, `financial` and `coordinates`. Optional custom patterns have length, count and execution limits. Neural masking, including `censor=True`, needs a separate compatible local CPU pack in `censor_dir`. No such pack ships with the SDK. A missing or incompatible pack prevents those selections. A masked result can still contain sensitive information. Only display `censored_text` after `coverage.censor.status == "ran"`. The original message determines the verdict.
- Inspect `scanner.plan()["censor_model"]["separate_encoder"]` with a configured local pack. When true, masking uses its own compatible CPU encoder. The scanner loads that session on the first neural masking request. Allow for additional memory and processing time. The current Text model always determines the moderation scores.
- With a version 2 masking pack, an insult must have the same starting character in both classifiers. This can reduce unwanted masks and miss additional insults. The verifier shares the original CPU encoding. The `insult` label remains opt-in.
- Experimental version 3 Small and Base packs can exclude whole words from insult masking. The scanner checks the pack's `exclusions.json` at startup. The plan reports `insult_exclusions_sha256`, and diagnostic scores describe the underlying classifier before exclusions. Keep the list private. Test for missed insults in your languages before using a pack. Exclusions leave all other mask types and moderation decisions unchanged.
- For a compatible neural pack, `censor={"email", "phone", "address"}` with `contact_rules={"email", "phone", "address"}` enables extra matching for the selected kinds. Address completion and less common phone formats require a matching model prediction. Conventional phone and email patterns can also detect missed spans.
- Choose your antivirus with `Checks(malware=True)` and `malware_provider=`. Supply a byte callback, streaming adapter, `AntivirusSocket` or `ClamAV`. Hostname reputation accepts a local mapping, a database or a connected lookup. Optional image matching accepts local PDQ references or approved adapters. See [provider setup and privacy](../../docs/security.md#local-antivirus).

## Call the self-hosted API

Follow the [server setup guide](../../server/README.md) to start a service. For a remote-only application, install the base Python package without any extras. Clients require an explicit URL. Provide the server key as `api_key` or `apiKey` if configured. Clients read paths locally and upload the selected bytes. Use HTTPS for connections outside your machine.

```python
from notsosafety import Scanner, AsyncScanner

url = "http://127.0.0.1:8080"
with Scanner.remote(base_url=url) as scanner:
    print(scanner.plan()["capabilities"])
    print(scanner.scan(text="Hello").decision)

async def moderate_remotely(message):
    async with AsyncScanner.remote(base_url=url) as scanner:
        return await scanner.scan(text=message)
```

For Node.js applications, see the [TypeScript client](../typescript/README.md). The [SDK overview](../../README.md#build-the-packages-from-source) covers building and testing both packages.
