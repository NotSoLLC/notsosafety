# Python device benchmarks

Run these commands from the repository root with the [Python SDK](../sdk/python/README.md#choose-a-device) installed. See [Local hardware checks](#local-hardware-checks) for provider setup and [Scanner load and cancellation](sdk-load.md) for concurrent traffic.

## Current Core ML configuration

Core ML uses the pinned INT8 Vision and FP32 Audio graphs used for CPU scoring. Forced Core ML Text uses FP16. The optional Small and Base Text partitions below use INT8. OCR uses the same FP32 files on both backends. The CUDA and DirectML classification graphs remain FP16. ONNX Runtime can assign some operations to Core ML and others to CPU within one model. The compute-node count shows provider assignment. Core ML chooses the physical compute device.

Changing the graph can reduce differences from CPU while reducing the number of operations delegated to Core ML. Earlier timings below describe the FP16 exports. Do not transfer an older profile to another graph. The current benchmark compares the first run, warmups and every measured call to the CPU output and records the largest difference. The mixed replay also compares individual returned frames, reports differences by source and checks PNG bytes.

Core ML processes Large Vision tiles individually to limit memory pressure. The SDK keeps the original frame order when it combines predictions. Measure memory and latency under your expected video workloads before selecting this device.

### Split Vision and Text on Apple silicon

Use the `coreml` extra with Python 3.11 or later. Each supported partition verifies the pinned export and builds two graphs in memory. The CPU runs the early layers. Core ML receives the remaining computation, with activation rounding retained for quantized projections. For batches larger than one, Nano overlaps two equal groups of tiles. The benchmark measures the complete model call on preprocessed inputs, excluding file decoding and tokenization.

The `vision-small-int8-v3` layout stores projection weights as batched matrices and precomputes the pooling head’s fixed weight transforms. This avoids an expensive conversion when starting a worker. Programs still use the original pinned INT8 model. The previous `vision-small-int8-v2` layout remains available to older profiles. Rebenchmark for the new layout.

| Partition | Supported input |
| --- | --- |
| `vision-large-int8-v1` | One tile at 384 by 384 pixels |
| `vision-small-stream-v1` | Any exact count from 1 to 8 tiles at 256 by 256 pixels |
| `text-base-blocks-int8-v2`, `text-base-blocks-int8-v1` | One unpadded message of 59, 62, 64 or 65 tokens |
| `vision-small-int8-v3`, `vision-nano-pipeline-v1` | 1, 2, 4 or 8 tiles at 256 by 256 pixels |
| `text-small-mlp-int8-v3` | One unpadded message of 8, 15, 16, 24, 31 or 32 tokens |
| `text-small-mlp-int8-v2` | One unpadded message of 8, 15, 16, 24 or 31 tokens |
| `text-small-mlp-int8-v1` | One unpadded message of 32 tokens |
| `vision-small-int8-v2` | One tile at 256 by 256 pixels |

For varying batch sizes, `vision-small-stream-v1` shares one Small Vision program across all measured counts. While Core ML finishes one tile, the CPU prepares the next. Only one Core ML call is in flight at a time. Predictions retain input order. This uses the same one-tile computation and compiled cache entry as `vision-small-int8-v3`. Each tile count needs its own measurement and approval, even if a different count already uses the same program. A scan without a matching approved count uses CPU.

The `text-small-mlp-int8-v3` and `text-base-blocks-int8-v2` partitions combine the query and key rotations in the CPU layers. Core ML runs the final feed-forward layer and classifier for Small or the last two transformer blocks and classifier for Base. These routes require unpadded inputs at the listed lengths. They share the token embeddings between lengths and validate the mask on every call. Earlier profiles continue to select their original implementations. Measure each new route separately.

The following earlier measurements include the previous Small Vision layout. An Apple M3 Max with ONNX Runtime 1.32.0 produced these results. CPU and split calls alternated order. The first call includes initialization. Times are milliseconds.

| Model and input | CPU threads | Timed pairs | CPU median / p95 | Split median / p95 | First CPU / split | Max score difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small Vision, one tile | 4 | 583 | 64.64 / 73.92 | 58.77 / 65.88 | 170 / 20,061 | 0.005819 |
| Nano Vision, eight tiles | 2 | 32 | 108.87 / 118.15 | 105.47 / 115.97 | 159 / 397 | 0.004954 |
| Small Text, one message of 32 tokens | 4 | 143 | 6.87 / 7.13 | 6.67 / 6.94 | 230 / 611 | 0.000022 |

All three presets agreed on findings and decisions for these samples. Small flagged only one of its 583 images on Standard. Nano flagged none of its 256 images. A second run on 224 different Nano images and 275 more Text messages also passed, with maximum score differences of 0.008800 and 0.000088. The Text sample included 143 messages with exactly 32 tokens including special tokens. Fixed-shape CPU Text alone was competitive. Timing differences this small can disappear under load. The earlier Small Vision layout needed thousands of repeated calls to recoup the compilation cost.

The new Small Vision layout on the same host with four threads reduced warm median latency from 64.18 to 59.22 ms for one tile and from 256.11 to 221.95 ms for four. The maximum score differences were 0.00582 and 0.00597. Nano’s one-tile improvement was small and limited to a single CPU thread in local testing. The compact Text partition shares token embeddings across lengths. A separate fixed-shape CPU control was often faster than either the ordinary CPU export or the split route. Measure the alternatives under the intended load.

Cache the selected models before running the benchmark. Supply folders of representative still images or JSON Lines with a `text` field and optional `input_source`. The benchmark skips multi-tile images, incomplete batches and messages of other lengths. It never pads a message to fit a route.

```sh
python -I -B scripts/benchmark_coreml_partitions.py --partition vision-small-int8-v3 --threads 4 --images images --batch-size 1 --output small.json
python -I -B scripts/benchmark_coreml_partitions.py --partition vision-small-stream-v1 --threads 4 --images images --batch-size 3 --output three.json
python -I -B scripts/benchmark_coreml_partitions.py --partition text-small-mlp-int8-v3 --threads 4 --text-eval messages.jsonl --all-shapes --output lengths.json
python -I -B scripts/benchmark_coreml_partitions.py --partition vision-nano-pipeline-v1 --threads 2 --images images --max-batches 32 --output nano.json
python -I -B scripts/benchmark_coreml_partitions.py --partition text-small-mlp-int8-v1 --threads 4 --text-eval messages.jsonl --output text.json
```

Choose one shape with `--batch-size` for images or `--tokens` for messages, or use `--all-shapes` to report each shape for the selected partition. Supply enough examples for every requested shape. Check each row separately. A failed speed check at one shape does not establish results at other sizes.

Small Vision streams and the two Text partitions with combined rotations include a second CPU measurement with fixed input dimensions. Use `--fixed-cpu` to add it to other partitions. This loads one additional CPU session. The benchmark rotates through all six execution orders and records both CPU timings. The ordinary CPU export remains the reference for score, decision and finding checks. The fixed CPU result must agree with that reference, and Core ML must beat both CPU medians and both p95s. An unqualified result stays on CPU.

The script writes version 2 profiles with every row unqualified. A candidate needs at least 21 timed pairs, verified Core ML compute assignment, faster warm median and p95, no finding or decision changes, and maximum absolute score difference at most 0.01. A stricter profile limit applies when specified. Repeat with representative inputs near the decision thresholds and review memory use and total request latency before [approving a profile](#automatic-selection). A profile cannot supply a graph or change the allowed dimensions.

Use `device="auto"` and a reviewed `device_profile` with the measured thread count. A matching scan reports `coreml_partition` and `prefix_provider` in its device details. CPU handles other shapes and failed compilations. An explicit `device="coreml"` uses the whole-model route. A local neural masking pack keeps Text on CPU.

### Verify complete requests

Measure a candidate before considering it for automatic placement. Use a second set of representative files or messages for request timing. For Vision, provide images that each fit a single tile. For Text, use one JSON object per line with a `text` field. Each message must have the selected token count, including the two special tokens. Unmatched messages are skipped.

```sh
python -I -B scripts/benchmark_coreml_partitions.py --partition vision-large-int8-v1 --threads 4 --images images --output large.json
python -I -B scripts/benchmark_coreml_requests.py --profile large.json --count 1 --side 384 --images review-images --output large-requests.json
python -I -B scripts/benchmark_coreml_requests.py --profile three.json --count 3 --images review-images --output three-requests.json
python -I -B scripts/benchmark_coreml_partitions.py --partition text-base-blocks-int8-v2 --tokens 64 --threads 2 --text-eval messages.jsonl --output base.json
python -I -B scripts/benchmark_coreml_requests.py --profile base.json --count 64 --messages review-messages.jsonl --output base-requests.json
```

The second benchmark uses the local scanner with just the selected stage enabled. It alternates execution order and rotates the three presets. It includes decoding or tokenization, policy evaluation and result creation. File reads and HTTP transport are excluded. The report records warmup separately. Peak memory includes both reference and candidate sessions.

The input report must match the current host. The output contains one unapproved row. When you review that row, retain `request_measurement`. Automatic placement checks its calibration digest, at least 21 timed pairs, verified placement, complete results, lower median and p95, unchanged findings and decisions, and score tolerance. The smaller of the inference and request median savings limits how long a scan waits for a busy accelerator. Duplicate approved routes for the same file and shape are ignored. Use distinct profiles for different thread counts.

### Prepare compiled Vision programs

Set `coreml_cache_dir` in Python or pass `--coreml-cache-dir` to the CLI, server or partition benchmark. Use a private, trusted directory on a local filesystem. The cache contains model weights and compiled programs. It never stores inputs or predictions. The SDK does not enable this cache by default.

```sh
notsosafety warmup --model small --only vision --offline --device auto --threads 4 --device-profile reviewed.json --coreml-cache-dir "$HOME/.cache/notsosafety/coreml"
```

In Python, call `scanner.warmup()` or `await scanner.warmup()` before requests. Read `prepared_partitions` in the corresponding device plan to see assigned nodes, cache status and failures. On the server, `--warmup` prepares the selected profiles before accepting requests. Prefetch alone only verifies model files.

Each program is keyed by the exact graph contents, partition name, input dimensions, thread count, host and runtime. On the tested Mac, allow about 160 MiB per shape for Small, 458 MiB for Large or 56 MiB total for all Nano sizes. Nano shares the CPU prefix across shapes and reuses one compiled suffix for one or two tiles. The first call creates the program. A later worker verifies the cached files before loading it. The device report records `created` or `reused` under `coreml_cache`. A busy compiler, unsafe directory or failed integrity check can leave a shape on CPU with `coreml_cache_unavailable`. Only the affected shape falls back. Retry warmup after the issue is resolved. To clear obsolete or damaged programs, stop workers using the directory and remove its `notsosafety-coreml-v1` subdirectory.

The Small Vision stream needs approximately 160 MiB **total** for its single compiled shape. When a scanner prepares several stream counts, the cache status for each refers to the same program. Preparing all counts does not create eight copies.

### Repeated scans on Apple silicon

The local clients can use Core ML for Audio and two OCR stages while retaining the CPU reference for Vision, Text and OCR orientation. Both `Scanner.from_pretrained` and `AsyncScanner.from_pretrained` accept these arguments.

```python
from notsosafety import Scanner

devices = {
    "vision": "cpu", "text": "cpu", "audio_events": "coreml",
    "ocr": {"detection": "coreml", "orientation": "cpu", "recognition": "coreml"},
}
with Scanner.from_pretrained(
    "small", device=devices, threads=4, coreml_specialize=True, local_files_only=True,
) as scanner:
    print(scanner.plan())
```

With `coreml_specialize=True`, the scanner compiles programs for recurring input dimensions on first use. It keeps the original OCR pixels and audio features. The limit per scanner is two detection shapes, four recognition shapes and two Audio Small batch sizes. Detection accepts one image up to 960 pixels on each side after preprocessing. Recognition accepts up to four crops of height 48 and width up to 1024. Audio Small uses batches of one or two. Audio Base sends one window at a time to the existing dynamic Core ML graph, then recombines results in input order. This avoids the latency of switching batch sizes and the minutes needed to compile additional Audio Base programs.

Each new shape takes extra memory and can add seconds to a request. Failed attempts count toward the limits. For a forced Core ML stage, a full cache, unsupported shape or ordinary compilation error uses the dynamic Core ML session. An explicit device error can still end the scan. Look for `coreml_specialized` in `result.settings.devices` to confirm the scanner used shape specialization, including the single-window Audio Base path. For a short job or strict first-request deadline, use CPU. For a persistent service, measure first-use costs with representative inputs before accepting traffic. Model loading alone does not compile every input shape.

Run each bundle separately with cached models. Paired mode keeps both scanners in memory. It times the first batch separately, discards the requested number of additional warmup pairs from timing, then alternates the order of CPU and hybrid scans. Accuracy checks include every pair. The reported memory high-water mark includes both scanners.

```sh
python -I -B scripts/qualify_devices.py --device coreml --suite mixed --cpu-stages vision text ocr.orientation --coreml-specialize --paired --bundles small --threads 4 --warmups 2 --runs 21 --max-score-drift 0.01 --require-parity --require-faster --output split-small.json
python -I -B scripts/benchmark_devices.py --device coreml --coreml-specialize --mixed-shapes --families ocr audio --threads 4 --runs 21 --warmups 3 --output device-profile.json
```

A split report is marked `hybrid`. Its `gpu` entry describes the entire device map. Each accelerated stage must show actual compute placement. The full-device audit rejects a split report. No test changes the active device profile.

On an Apple M3 Max with ONNX Runtime 1.32.0 and four threads, the following mixed batches used the same generated image, video, tone and message. Each batch scanned the four requests concurrently against four policies. Measurements include preprocessing and decoding. Each bundle ran in a separate process. The timed pairs followed the initial pair and two warmup pairs. Nano and Small each used 21 timed pairs. Large combined ten timed pairs with eleven more from a second session. Both first batches are shown for Large. For each bundle, p95 is the second slowest of all 21 timed batches.

| Bundle | First CPU / hybrid (s) | CPU median / p95 (ms) | Hybrid median / p95 (ms) | Faster hybrid pairs |
| --- | ---: | ---: | ---: | ---: |
| Nano | 1.32 / 10.17 | 377 / 390 | 284 / 302 | 21 of 21 |
| Small | 2.23 / 11.60 | 1,046 / 1,106 | 948 / 985 | 21 of 21 |
| Large | 13.57 / 23.47, 13.09 / 22.57 | 11,091 / 11,534 | 10,800 / 11,316 | 20 of 21 |

The largest difference from a CPU probability was below 0.000001. All 1,200 comparisons preserved decisions, findings, coverage, frame selections and PNG bytes. Recognized text and OCR boxes matched. At those median speeds, recovering the extra first-use cost takes roughly 95 additional Nano batches, 96 Small batches or 33 to 35 Large batches with the same input shapes. The margin on Large was small. Its first ten timed pairs included a 12-second hybrid batch, slower than the slowest CPU batch of 11.55 seconds. These repeated inputs favor reuse. Measure with your own workload before routing real traffic. The measurements do not qualify Vision or Text on Core ML.

For automatic placement, test each candidate row against the intended workload before approving it. A specialized row must include measured p95 and default CPU score differences. Automatic mode uses only the exact measured session type, shape, thread count, host and graph. It returns to CPU when the specialized session is unavailable. To verify a reviewed profile, replace `--coreml-specialize` in the first command with `--auto-profile reviewed.json`. The requested stages specify the expected placement. A mismatch, including a fallback to CPU, fails this check.

## Historical baseline

**Earlier configuration on December 22, 2026.** On one Apple M3 Max, Core ML reduced warm inference latency for all three Vision sizes and both Audio sizes. CPU was faster for short messages, OCR orientation and the tested OCR recognition batch. Initial Core ML setup took up to 8.4 seconds. Applications scanning only a few inputs should measure startup alongside warm throughput.

## Earlier FP16 measurements

The host ran macOS 27.0.1 arm64, Python 3.12.15 and ONNX Runtime 1.32.0 with four CPU threads. Each case used a first run, three more warmups and 21 sequential timed runs. Compare the median and p95 in milliseconds. First run includes session initialization, compilation and one inference call. Model downloads, media decoding, preprocessing, batching across uploads and policy evaluation are outside the timings.

The default CPU exports use INT8 for Vision and Text, FP32 for Audio and the three bundled OCR models. The accelerator runs use FP16 for Vision, Text and Audio and unchanged OCR exports. The matched CPU column reruns the accelerator export on CPU. Speedup divides the default CPU median by the Core ML median. The last two columns give the largest absolute output differences from the matched and default CPU runs. OCR values compare intermediate arrays, while classifier values compare label probabilities.

| Stage | Input shape | Default CPU median / p95 | Matched CPU median | Core ML median / p95 | First Core ML run | Speedup | Matched difference | Default difference |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OCR detection | 1×3×192×640 | 11.73 / 12.32 | 11.73 | 7.16 / 8.20 | 531 | 1.64× | 4.94e-05 | 4.94e-05 |
| OCR orientation | 2×3×48×192 | 1.15 / 1.24 | 1.15 | 2.51 / 2.64 | 215 | 0.46× | 2.12e-16 | 2.12e-16 |
| OCR recognition | 2×3×48×348 | 27.00 / 33.82 | 27.00 | 27.46 / 37.40 | 794 | 0.98× | 2.62e-06 | 2.62e-06 |
| Vision Nano | 1×3×256×256 | 9.38 / 9.80 | 14.28 | 2.15 / 2.75 | 388 | 4.37× | 2.16e-05 | 0.0256 |
| Vision Small | 1×3×256×256 | 63.85 / 65.47 | 128.05 | 50.59 / 51.94 | 2925 | 1.26× | 0.00221 | 0.00277 |
| Vision Large | 1×3×384×384 | 903.84 / 916.63 | 1805.30 | 256.40 / 280.74 | 8383 | 3.53× | 0.00199 | 0.00946 |
| Audio Small | 1×64×1008 | 10.27 / 10.51 | 11.31 | 3.14 / 3.35 | 2104 | 3.27× | 7.19e-05 | 9.07e-05 |
| Audio Base | 1×64×1008 | 121.25 / 123.28 | 125.16 | 48.84 / 51.03 | 3791 | 2.48× | 7.77e-05 | 0.000264 |
| Text Small | 1×11 | 3.33 / 3.52 | 6.28 | 7.94 / 9.46 | 2179 | 0.42× | 2.68e-05 | 0.000184 |
| Text Small | 1×256 | 45.20 / 45.64 | 85.39 | 42.27 / 44.69 | 4191 | 1.07× | 4.12e-05 | 0.000933 |
| Text Base | 1×11 | 5.40 / 5.88 | 12.50 | 11.86 / 12.54 | 3211 | 0.46× | 6.46e-06 | 1.71e-05 |
| Text Base | 1×256 | 89.50 / 91.28 | 179.06 | 64.38 / 65.12 | 6097 | 1.39× | 6.33e-05 | 0.000264 |

The benchmark generated a two-line image, captured actual OCR stage inputs, supplied a tile from the image to Vision, tokenized a repeated multilingual message and generated a one-second 440 Hz tone for Audio. Core ML used ML Program with CPU and GPU allowed. ONNX Runtime recorded assigned convolution or matrix operations on Core ML for all 12 cases. Core ML decides the physical device for those operations. CPU work may remain in a delegated graph.

For Text, the runtime fixes the batch size and rounds the token length up to a power of two, with a minimum of 32. It right-pads IDs and masks with zeros. The table shows the original token count. Changing the input bucket can require recompilation. The OCR smoke test returned the same two lines on CPU, with all stages on Core ML and with orientation on CPU.

## Reproduce the measurements

Use an environment with the SDK, a single compatible ONNX Runtime distribution and cached model files. The benchmark reads only local model files. Choose `--bundles small` or `--families ocr` to limit the run. Run from the repository root.

```sh
PYTHONDONTWRITEBYTECODE=1 python -B scripts/benchmark_devices.py --device coreml --threads 4 --output device-profile.json
```

For Linux NVIDIA use `--device cuda` with the `cuda` extra. The scanner asks ONNX Runtime to preload the NVIDIA libraries installed by pip. For Windows use `--device directml` with the `directml` extra. Install one runtime extra per environment. DirectML still needs hardware verification.

Forced CUDA on a GeForce RTX 5090 changed three strict decisions in a sample of 256 messages. The GPU allowed two messages blocked by the default CPU model. These counts describe a small comparison sample. They do not estimate production error rates. Keep CPU for decisions that require parity. Selecting a different model export can change results even on the same device.

To isolate OCR acceleration, keep all classification and orientation models on CPU. Compare the recognized text, boxes and downstream findings on representative inputs, including rotated and low-contrast text. This command measures an experimental configuration and never enables it automatically.

```sh
python -I -B scripts/qualify_devices.py --suite mixed --device cuda --cpu-stages vision text audio_events ocr.orientation --paired --bundles nano small large --threads 2 --warmups 2 --runs 21 --max-score-drift 0 --require-parity --require-faster --output ocr-cuda.json
```

Dependency resolution for CPython 3.13 on Linux x86-64 (manylinux 2.28) selected ONNX Runtime GPU 1.32.0, CUDA 13.5 and cuDNN 9.29. The same check for Windows x86-64 selected ONNX Runtime DirectML 1.24.4. Neither environment pulled a separate CPU runtime. These resolution checks establish wheel availability only. To repeat them without installing packages, run the following commands in the project directory.

```sh
uv pip compile sdk/python/pyproject.toml --extra cuda --python-version 3.13 --python-platform x86_64-manylinux_2_28 --only-binary :all: --no-python-downloads
uv pip compile sdk/python/pyproject.toml --extra directml --python-version 3.13 --python-platform x86_64-pc-windows-msvc --only-binary :all: --no-python-downloads
```

## Text decision replay

**Both Text sizes failed decision parity.** Compared with the default CPU graph, Core ML changed 18 Small and 46 Base decisions under the standard preset. Six Small and 19 Base messages lost a block. No protected safety hold changed on these inputs.

On the same Mac, 6,000 labelled multilingual messages from two 3,000-row evaluation sets were scored on each backend. The sets together contained 2,100 expected blocks and 3,900 expected allows. Scores were evaluated under all three presets. The replay preserved OCR and QR sources and passed ordinary messages and search queries through the prompt rules. The accuracy percentages measure agreement with the supplied binary labels for this sample. They do not establish production accuracy for any preset.

| Text size | Preset | CPU accuracy | Core ML accuracy | CPU decisions changed | CPU blocks lost | Within 0.01 of a CPU cutoff | Changes in that subset | Matched CPU decisions changed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | Relaxed | 76.87% | 76.88% | 29 | 14 | 10 | 4 | 3 |
| Small | Standard | 77.23% | 77.27% | 18 | 6 | 7 | 2 | 1 |
| Small | Strict | 77.60% | 77.72% | 25 | 13 | 23 | 5 | 4 |
| Base | Relaxed | 78.65% | 78.70% | 33 | 15 | 15 | 6 | 3 |
| Base | Standard | 78.88% | 78.85% | 46 | 19 | 25 | 9 | 10 |
| Base | Strict | 79.02% | 78.87% | 51 | 15 | 22 | 9 | 11 |

Each row compares Core ML with the default INT8 CPU graph, except for the last column which compares against CPU running the same FP16 export. The near-cutoff count includes a message if any actionable CPU score falls within 0.01 of its configured label threshold. A lost CPU block means Core ML cleared a message blocked by CPU. Either decision can disagree with the label.

| Text size | CPU median / p95 | Matched CPU median / p95 | Core ML median / p95 | Largest score difference from CPU | Largest difference from matched CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 5.29 / 11.99 | 10.79 / 21.20 | 9.39 / 18.10 | 0.2984 | 0.0480 |
| Base | 13.00 / 30.55 | 25.95 / 176.34 | 17.31 / 26.66 | 0.2771 | 0.0867 |

Timings are in milliseconds for a single message per call. Tokenization was outside the timer. Messages were sorted by token count to limit Core ML recompilation. This benefits Core ML compared with an unsorted stream. CPU used the unpadded length, so even the matched comparison includes both provider and padding effects. Scores and decisions changed across exports. Even when aggregate accuracy improved, individual messages crossed decision thresholds.

## Mixed workload

Four calls shared one Small scanner. The workload included a captioned two-frame video with a tone and changing text, a short multilingual prompt, a rotated image with text and a 13-second audio clip. A separate OCR comparison included three generated cards. The scanner processed the three presets and one test policy with a zero review threshold to exercise flagged-frame output. Each backend ran one initial batch and three warm batches. Request timing includes queueing at the scanner.

| Execution | Initial batch | Warm median | Warm p95 | Process peak RSS |
| --- | ---: | ---: | ---: | ---: |
| CPU | 3765 ms | 1398 ms | 1605 ms | 2148.9 |
| Core ML | 15291 ms | 2333 ms | 2352 ms | 3259.5 |

All 64 Core ML result comparisons against CPU agreed on decisions, findings, coverage, sources, label sets and flagged-frame indices and times. The OCR text and retained boxes matched. The largest per-source probability difference was 0.0706. Core ML failed the mixed median and p95 speed checks. The RSS column reports the process high-water mark in MiB through that part of the run, with CPU first. It includes native allocations and excludes child processes. It cannot isolate GPU memory. Three timed batches are useful for smoke testing only. Repeat on an idle target host for latency qualification.

## Local hardware checks

Use an isolated environment for each provider. Install the SDK with one runtime extra. From the repository root, use `python -B -m pip install --no-compile "./sdk/python[cuda]"` on Linux, `python -B -m pip install --no-compile "./sdk/python[directml]"` on Windows or `python -B -m pip install --no-compile "./sdk/python[coreml]"` on Apple silicon. The Core ML extra targets macOS 14 or later with Python 3.11 or later. Check the platform driver, provide FFmpeg and FFprobe on PATH, and keep the matching CPU and accelerator model files in the local cache. Record the GPU and driver version for each Windows vendor and NVIDIA host.

To check an installed wheel, run the hardware checks from the repository root. The output directory must be new or contain no previous reports. This example runs on CUDA. Use `directml` for Windows or `coreml` for Apple silicon.

```sh
python -I -B scripts/check_hardware.py --device cuda --output hardware-run
```

The command is offline by default. To download missing pinned model files first, add `--prefetch`. To require both parity and better warm latency, provide a labelled replay file with `--text-eval evaluation.jsonl` and use `--strict`. Strict mode uses a maximum absolute score difference of 0.01 unless you specify `--max-score-drift`. The summary records the SDK version, exit codes and report digests.

Strict verification checks all three Text presets and requires both allowed and blocked examples. It recalculates parity and latency checks from the measurements in the saved reports. Incomplete evidence, missing frame or OCR comparisons, and unsupported claims of a speedup fail verification.

Copy the four JSON reports together to review the run on another computer with the same SDK version. Pass the same device and bundle list. The following command reads only the saved files and installed SDK metadata. It checks the report digests, host and runtime agreement, pinned graph hashes, model and input coverage and actual provider placement. The optional score limit applies to the default CPU comparison in both the per-shape and replay reports. Strict review also requires a labelled replay and passing parity and latency checks.

```sh
python -I -B scripts/check_hardware.py --device cuda --output hardware-run --verify-only --strict --max-score-drift 0.01
```

A nonzero exit means the evidence was incomplete or a check failed. A successful audit leaves every route unqualified. A digest detects a changed file relative to the summary. Only review reports from a trusted runner.

To fill a new cache before going offline, run this in a provisioned environment. Set the device to the target provider. CPU and GPU graphs are distributed separately.

```python
from notsosafety import Checks, Scanner

device = "cuda"
for target in ("cpu", device):
    for bundle in ("nano", "small", "large"):
        with Scanner.from_pretrained(
            bundle, checks=Checks.only("vision", "text", "ocr", "audio_events"), device=target
        ) as scanner:
            scanner.prefetch()
```

The following commands use locally generated inputs and cached files. Substitute `directml` or `coreml` on those platforms. The scripts write aggregate JSON reports without media, message text or local paths. The first command profiles individual stages. The second checks concurrent requests and the third checks multilingual Text inputs.

```sh
python -B scripts/benchmark_devices.py --device cuda --threads 4 --output device-profile.json
python -B scripts/qualify_devices.py --suite mixed --device cuda --threads 4 --bundles nano small large --runs 21 --output device-mixed.json --require-parity
python -B scripts/qualify_devices.py --suite text --device cuda --threads 4 --bundles small large --output device-text-smoke.json
```

For labelled replay add `--text-eval` and one or more local UTF-8 JSON Lines files. Each row requires a `text` field and an `expected` value of `allow` or `block`. An integer `unsafe` value of 0 or 1 is also supported. Optional `input_source` values are `prompt`, `text`, `search`, `image_ocr`, `video_ocr`, `image_qr` and `audio_asr`. Include representative positives, negatives, threshold-adjacent cases and protected safety holds. The generated Text smoke set alone cannot pass the labelled parity checks.

```sh
python -B scripts/qualify_devices.py --suite text --text-eval evaluation.jsonl --device cuda --threads 4 --bundles small large --output device-text.json --require-parity
```

Use `--require-parity` to exit unsuccessfully when comparison checks fail. Add `--require-faster` to require a lower median and p95, or `--max-score-drift 0.01` to enforce a chosen absolute score tolerance against the default CPU graph. Reports retain the measured differences even when a gate fails. None of these commands grants automatic approval. For the live placement and fallback tests, set the environment variable `NOTSOSAFETY_TEST_DEVICE` to the provider name and run `python -B -m pytest -q sdk/python/tests/test_omni_devices.py sdk/python/tests/test_device_qualification.py` with pytest installed.

## Automatic selection

The benchmark generates candidate rows with `qualified` set to `false`. The tested profiles remain unqualified. Before enabling any row, replay representative inputs, decisions near the cutoffs, mixed workloads, memory pressure and coverage checks on that machine. Only mark a row `qualified` after it passes that review.

```python
from notsosafety import Scanner

with Scanner.from_pretrained(
    "small", device="auto", threads=4, device_profile="device-profile.json", local_files_only=True
) as scanner:
    print(scanner.plan()["devices"])
    print(scanner.scan(text="Hello there!").settings.devices)
```

A recorded difference from the default CPU export above the profile tolerance excludes the route, even if the model matches its own accelerator export. The profiler records a default limit of 0.01. Set `--max-score-drift` to choose another tolerance. A qualified route requires a faster measured median and, when provided, a faster p95. The adapter, operating system, runtime, thread count, model digest and input shape must match. An automatic request uses the ordinary CPU export for an unqualified shape, a missing accelerator file, a failed GPU session or a busy accelerator that would consume the measured latency advantage. A live test verified that an unqualified two-image batch returned exactly the same scores as forced INT8 CPU on a scanner configured to use FP16 Core ML for single images. An unavailable forced device raises a stage-specific error. Inspect `result.settings.devices` to see the execution provider, precision and fallback reason.

## Limits

All measurements came from a single development machine with other work running concurrently. The native runtime emitted two CoreAnalytics context warnings during the multi-model benchmark. All cases returned finite outputs. Full Vision, Audio and OCR evaluation sets, mixed real-world traffic, sustained memory pressure, dedicated GPU memory and the cause of those warnings still need investigation. No route has been enabled globally from these timings.
