# NotSoSafety SDK for Node.js

Scan text and files with a self-hosted NotSoSafety API. The client runs on Node.js 20.3 or newer and includes TypeScript declarations. The server runs the models. Use a trusted endpoint and HTTPS for connections outside your machine.

[Server setup](https://github.com/NotSoLLC/notsosafety/blob/main/server/README.md) · [TypeScript example](https://github.com/NotSoLLC/notsosafety/blob/main/sdk/typescript/examples/quickstart.ts) · [Release notes](https://github.com/NotSoLLC/notsosafety/blob/main/CHANGELOG.md)

## Install and connect

Version `1.0.0` targets the [version 1 HTTP API](https://github.com/NotSoLLC/notsosafety/blob/main/server/README.md#http-contract) and also ships zero-`node:*`-dependency browser/WASM and Node.js local ONNX helpers under `notsosafety/onnx`. Install from npm (`npm install notsosafety@1.0.0`) or download `notsosafety-1.0.0.tgz` from the [GitHub release](https://github.com/NotSoLLC/notsosafety/releases/tag/v1.0.0):

```sh
npm install notsosafety@1.0.0
```

To build the tarball yourself, run these commands from the repository root and use the resulting file in `sdk/typescript`.

```sh
cd sdk/typescript
npm ci
npm test
npm pack
```

Start the self-hosted server and set `NOTSOSAFETY_API_KEY` if it requires authentication. This ES module reads `photo.jpg` from the current working directory.

```typescript
import { Scanner } from 'notsosafety';

const scanner = Scanner.remote({
  baseURL: 'http://127.0.0.1:8080',
  apiKey: process.env.NOTSOSAFETY_API_KEY,
});

try {
  const plan = await scanner.plan();
  console.log(plan.checks, plan.capabilities);
  const message = await scanner.scan({ text: 'A walk in the park.' });
  const photo = await scanner.scan('photo.jpg', { text: 'A picture.', policy: 'strict' });
  console.log(message.decision, photo.decision, photo.coverage);
} finally {
  await scanner.close();
}
```

Reuse the client across requests. Pass a file path, a `Buffer` or a `Uint8Array`. The client reads paths locally and sends the file bytes and basename. For a byte view, it sends only the selected range. Set `filename` or `mimeType` to give the server optional file hints.

| Operation | Behavior |
| --- | --- |
| `scanner.plan()` | Inspect enabled checks, limits and allowed overrides without uploading content. |
| `scanner.scanBatch([{ text: 'Hello' }, bytes])` | Return one result per input, in order. Pass `{ value: bytes, policy: 'strict' }` for per-item options. |
| `scanner.scanPolicies(bytes, { policies: ['relaxed', 'strict'] })` | Upload once and return results keyed by policy name. |
| `scanner.scan(file, { returnDownscaledMedia: true })` | Read a resized image or video from `result.downscaledMedia?.buffer`. Use `mimeType` to distinguish them. |
| `scanner.scan(video, { returnFlaggedFrames: true })` | When enabled by the operator, read a PNG from each `result.flaggedFrames` entry's `buffer`. The PNGs can contain sensitive pixels. |
| `scanner.scan(photo, { returnDownscaledImage: true })` | Read a resized still or animation from `result.downscaledImage?.buffer`. Its metadata includes `mimeType`, `width` and `height`. |
| `scanner.scan(clip, { returnDownscaledVideo: true })` | Read the resized video from `result.downscaledVideo?.buffer`, with `mimeType`, `width`, `height`, `durationS` and `hasAudio`. |
| `scanner.close()` | Cancel pending requests and release pooled connections. |

Check `result.coverage` and `result.errors` when a scan reports an incomplete result. `JSON.stringify(result)` uses the API's field names and omits binary image data.

### Configure smaller media copies

```typescript
const scanner = Scanner.remote({
  baseURL: 'http://127.0.0.1:8080',
  returnDownscaledMedia: true,
  downscale: {
    maxImageSide: 2048, maxImageBytes: 4 * 1024 ** 2,
    imageFormat: 'webp', imageQuality: 85,
    maxVideoLongSide: 1280, maxVideoShortSide: 720, maxVideoBytes: 8 * 1024 ** 2,
    maxVideoSeconds: 60, maxVideoFps: 30,
    videoFormat: 'webm', videoQuality: 80,
  },
});
try {
  const result = await scanner.scan('photo.jpg', { downscale: { maxImageSide: 1024 } });
  const media = result.downscaledMedia;
  if (media) console.log(media.mimeType, media.width, media.height, media.buffer.length);
} finally {
  await scanner.close();
}
```

Both `scan()` and `scanPolicies()` accept overrides. Each call inherits omitted limits from the scanner. Server limits take priority. Use `returnDownscaledVideo: false` to skip video transcoding while retaining image output.

The server must enable `--allow-frames` for image output. Oversized originals stay blocked. A tighter side or byte limit can also produce a smaller copy of a clear image. If the upload already fits, `downscaledMedia` stays `undefined` even with a format or quality override. Check `result.errors` and `result.media.downscaled_image_error` for failures.

* `imageFormat` defaults to `'passthrough'`. The server keeps JPEG, WebP or PNG on resize and converts other stills to PNG. Choose `'jpeg'`, `'webp'` or `'png'` to force a format.
* `imageQuality` defaults to `'passthrough'`. JPEG reuses compatible compression settings or uses quality 90. WebP defaults to lossless because the original quality number is unavailable. Set an integer from 1 to 100 for lossy JPEG or WebP. PNG always stays lossless.

All copies discard source metadata. JPEG flattens transparency on white. WebP and PNG preserve it. Flagged frames stay PNG.

Animated GIF, WebP and APNG use the same image settings. For example, `scanner.scan('sticker.gif', { returnDownscaledMedia: true, downscale: { maxImageSide: 512, imageFormat: 'passthrough' } })` keeps GIF playback. A JPEG preference also keeps the original animation format. Select `'webp'` for animated WebP or `'png'` for APNG. Only WebP uses numeric quality. The server verifies frame count, delays and looping and rescans the copy. Both scans must pass with `client_crasher` enabled. Inspect `result.media.kind` and `result.media.frame_count` for animations.

The server must enable `--allow-video` for video output. If the upload already fits, `downscaledMedia` stays `undefined` even with a format or quality override.

* `videoFormat` defaults to `'passthrough'`. Resizing keeps MP4, WebM, MOV or MKV and uses MP4 for other video inputs. Select `'mp4'`, `'webm'`, `'mov'` or `'mkv'` to force a container. The corresponding MIME types are `video/mp4`, `video/webm`, `video/quicktime` and `video/x-matroska`.
* `videoQuality` defaults to `'passthrough'`. Resizing requires re-encoding, so the server uses the source video bitrate as a quality guide. Set an integer from 1 to 100 to override it. Higher values request higher quality within the byte budget.

WebM uses VP9 and Opus. The other containers use H.264 and AAC. Both the original and the encoded copy must pass the selected checks with `client_crasher` enabled. The limits are 120 seconds, 60 fps, 36 million pixels per source frame and 32 MiB of output. Allow extra time for encoding and a second scan. Check `result.media.downscaled_video_error` for conversion failures.

For a policy comparison, `maxFlaggedFrames` and `maxFlaggedBytes` apply across all policies. When frame output is enabled, the defaults are 16 frames and 16 MiB. Policies sharing one sample count its PNG once on the wire. Each result has its own mutable buffer. Inspect `frameSummary.truncated` before assuming every flagged sample has an image.

## Compare presets and a custom policy

Use `scanner.scan({ text, policy: 'strict' })` for a single preset. The default is `standard`. To compare several policies, send the message once with `scanPolicies()`.

This forum sends possible spam to a moderator at a score of 0.40 or above. Other labels keep their standard rules. For this example, start a local server with `notsosafety-server --model small --allow-overrides`. Enable overrides only for trusted clients because they can also disable checks. For a default server, omit the custom object from the list.

```typescript
import { Scanner } from 'notsosafety';

const scanner = Scanner.remote({
  baseURL: 'http://127.0.0.1:8080',
  apiKey: process.env.NOTSOSAFETY_API_KEY,
});
try {
  const spam = 'text/scam/spam';
  const results = await scanner.scanPolicies({
    text: 'Get 50% off today only!',
    policies: [
      'relaxed', 'standard', 'strict',
      {
        name: 'forum',
        preset: 'standard',
        thresholds: { [spam]: 0.40 },
        actions: { [spam]: 'review' },
      },
    ],
  });
  for (const [name, result] of Object.entries(results)) {
    console.log(name, result.decision);
  }
} finally {
  await scanner.close();
}
```

On CPU, Small returned `clear` for relaxed, `block` for standard and strict, and `review` for forum. Check your own inputs near the threshold before adopting a rule.

## Limits and cancellation

Set `timeoutMs` and `maxConnections` when creating the client. The defaults are 60,000 ms and 16 connections. Requests wait for a free connection before reading paths. The deadline includes this wait, file reads, upload and response time. Allow enough time for the first model load. The client accepts up to 1 MiB of JSON options, 128 MiB per request including multipart framing and 64 MiB per response. The server may impose smaller limits.

Pass an `AbortSignal` to cancel one operation, including a queued one. Calling `await scanner.close()` aborts all pending calls and releases pooled sockets. Closing more than once is safe.

```typescript
const controller = new AbortController();
const pending = scanner.scan({ text: 'Hello', signal: controller.signal });
controller.abort();
try {
  await pending;
} catch (error) {
  if (error !== controller.signal.reason) throw error;
}
```

Caller cancellation rejects with the signal’s reason. A client deadline rejects with `TimeoutError`. HTTP and protocol failures reject with `RemoteError`. An HTTP error includes `statusCode`, such as 408 for a server upload timeout or 504 for a server scan deadline. Requests do not follow redirects.

## Local ONNX / WebAssembly helpers (`notsosafety/onnx`)

For browser extensions, `onnxruntime-web` (WASM / WebGPU), and standalone `onnxruntime-node` bots running NotSoSafety `.onnx` files directly without a Python server, import `notsosafety/onnx`. This subpath has zero `node:*` imports and zero runtime dependencies:

- **Audio (`notsosafety-audio-onnx/2` & `/1`):** `decodeWavPcm16k`, `resampleMonoPcm`, `computeLogMelSpectrogram` (exact 64-bin HTK Log-Mel dB frontend), `windowLogMel` (emits `valid_frames` so short stickers are never diluted by floor padding), `applyAudioContextGuards`, and `scoreAudioWaveform`.
- **Vision (`notsosafety-vision-onnx/1`):** `computeVisionTiles` (`> 2.5:1` overlap tiling), `preprocessVisionImage` (bicubic `RGB(128,128,128)` letterboxing to `[-1, 1]` NCHW), `evaluateVisionDecision`, `evaluateMonotoneVisionCalibrator`, and `scoreVisionImage`.
- **Text & Neural Censoring (`notsosafety-text-onnx/1`):** `decodeCensorSpans` and `applyCensorSpans` for 17-language neural token redaction.

```typescript
import * as ort from 'onnxruntime-web';
import { decodeWavPcm16k, scoreAudioWaveform } from 'notsosafety/onnx';

const audioSession = await ort.InferenceSession.create('notsosafety-audio-base.int8.onnx', {
  executionProviders: ['wasm'],
});
const audioMeta = await (await fetch('notsosafety-audio-base.json')).json();
const pcm16k = decodeWavPcm16k(wavUint8Array);
const audioRes = await scoreAudioWaveform(
  audioSession,
  (type, data, dims) => new ort.Tensor(type, data, dims),
  pcm16k,
  audioMeta,
);
```
