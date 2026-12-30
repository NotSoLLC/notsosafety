# NotSoSafety for Python

Scan messages, images, video, audio and attachments for moderation. Run the models on your own machine or send requests to a NotSoSafety server you control. Both modes support synchronous and asynchronous Python.

[Python guide](https://github.com/NotSoLLC/notsosafety/blob/main/sdk/python/README.md) · [Server setup](https://github.com/NotSoLLC/notsosafety/blob/main/server/README.md) · [Model cards](https://huggingface.co/NotSoCompany)

## Try a local scan

Use Python 3.11 or newer for untrusted uploads. Python 3.10 supports the HTTP client and trusted local inputs. See [Security and privacy](https://github.com/NotSoLLC/notsosafety/blob/main/docs/security.md#python-and-untrusted-uploads) for details.

For a local CPU scan, install the [RC2 wheel](https://github.com/NotSoLLC/notsosafety/releases/tag/v0.1.0rc2) with the `text` extra. The registry commands below apply once RC2 is available on PyPI. To install from the downloaded wheel, replace `notsosafety[text]==0.1.0rc2` with `./notsosafety-0.1.0rc2-py3-none-any.whl[text]` and keep the quotes.

```sh
python -B -m pip install --no-compile "notsosafety[text]==0.1.0rc2"
notsosafety scan --model small --only text --text "A walk in the park." --json
```

The first scan downloads the selected model from Hugging Face and verifies its size and SHA-256 digest. Local scans keep your input on your machine. Reuse a scanner across messages to avoid loading the model on every call.

```python
from notsosafety import Checks, Scanner

with Scanner.from_pretrained("small", checks=Checks.only("text")) as scanner:
    result = scanner.scan(text="A walk in the park.")
    print(result.decision, result.coverage.text.status)
```

The decision is `clear`, `review`, `block` or `incomplete`. Check `result.coverage` and `result.errors` to see which checks ran. A clear result applies only to those checks.

## Security and privacy

Standard scans check for exposed credentials, misleading links and supported document contents. The default network mode, `local`, allows missing model downloads. Use `network="offline"` or `--network offline` to require cached models. Third-party lookups and custom providers require both `connected` mode and an explicit provider. See [Security and privacy](https://github.com/NotSoLLC/notsosafety/blob/main/docs/security.md) for local reputation checks and ClamAV setup.

## Compare presets and a custom policy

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

## Scan media and files

Install the `standard` extra for local CPU inference. For video and compressed audio, install FFmpeg and make sure both `ffmpeg` and `ffprobe` are on your path.

```sh
python -B -m pip install --no-compile "notsosafety[standard]==0.1.0rc2"
notsosafety scan photo.jpg --json
```

Choose `nano`, `small` or `large` with `--model`. CPU is the reference for moderation decisions. Forced CUDA can change decisions. See the [device benchmarks](https://github.com/NotSoLLC/notsosafety/blob/main/docs/python-device-benchmarks.md) before switching devices. To work offline, run `notsosafety prefetch --model small` while connected, then use `--offline` with that model.

The default checks distinguish `hazard/oversized_image` for decodable stills above 36 million pixels within decoder limits from `hazard/client_crasher` for malformed media or hard limits. Both block the original. The scanner uses a smaller copy of oversized stills for analysis and leaves your file unchanged.

Use `return_downscaled_media=True` on the scanner or per scan to request a smaller image or video. Check `result.downscaled_media` for `None` before accessing `buffer`, `mime_type`, `width` and `height`. JSON omits the bytes.

```python
from notsosafety import Scanner, DownscaleSettings

limits = DownscaleSettings(max_image_side=2048, max_image_bytes=4 * 1024**2,
                           image_format="webp", image_quality=85,
                           max_video_long_side=1280, max_video_short_side=720,
                           max_video_bytes=8 * 1024**2, video_format="webm", video_quality=80)
with Scanner.from_pretrained("small", return_downscaled_media=True, downscale=limits) as scanner:
    result = scanner.scan("photo.jpg", downscale={"max_image_side": 1024})
    if result.downscaled_media is not None:
        print(result.downscaled_media.mime_type, len(result.downscaled_media.buffer))
```

By default only oversized stills qualify for a resized copy, up to 4,096 pixels per side and 16 MiB. Lower output limits can also request smaller copies of clear uploads. They leave the original verdict unchanged. Additional findings or failed checks prevent delivery.

Both `image_format` and `image_quality` default to `"passthrough"`. Resizes keep JPEG, PNG or WebP and use PNG for other stills. Choose `"jpeg"`, `"png"` or `"webp"` to force a format. JPEG reuses compatible source settings or defaults to quality 90 and flattens transparency on white. WebP and PNG default to lossless. Use an integer from 1 to 100 for lossy JPEG or WebP. PNG ignores numeric quality. If the upload already fits, format and quality settings alone produce no copy.

GIF, animated WebP and APNG use `max_image_side` and `max_image_bytes`. Resizing preserves the full animation, delays and loop behavior. Pass-through and JPEG preferences keep the source format. Choose `"webp"` for animated WebP or `"png"` for APNG. Both the original and resized animation must pass the selected checks with `client_crasher` enabled. Conversion is limited to 600 frames, 120 seconds and a total pixel budget. Inspect `result.media.kind` and `result.media.frame_count` for animations.

For videos, `video_format` and `video_quality` both default to `"passthrough"`. Resizing keeps MP4, WebM, MOV or MKV and uses MP4 for other video containers. Select `"mp4"`, `"webm"`, `"mov"` or `"mkv"` to force a container. Re-encoding uses the source video bitrate as a quality guide. An explicit quality from 1 to 100 requests a different target. Clips that already fit return no copy.

The original and encoded video must both pass the selected checks with `client_crasher` enabled. This requires FFprobe and FFmpeg with libx264 and AAC for MP4, MOV and MKV, or libvpx-vp9 and libopus for WebM. Clips are limited to two minutes, 60 fps and 36 million pixels per frame. The output limit is 32 MiB.

## Connect to a self-hosted server

On the server, install `notsosafety[standard,server]==0.1.0rc2` and run `notsosafety-server --model small`. On the client, install the base package with `python -B -m pip install --no-compile notsosafety==0.1.0rc2`. The client needs no model downloads.

```python
from notsosafety import Scanner

with Scanner.remote(base_url="http://127.0.0.1:8080") as scanner:
    print(scanner.scan(text="Hello").decision)
```

The remote client sends the selected inputs to the server. Use HTTPS for connections outside your machine.

## License

NotSoCompany distributes the SDK under Apache-2.0. The model weights are separate downloads. See the individual model cards for their licenses and limitations.
