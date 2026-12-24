# Scanner load and cancellation

Run the commands below from the repository root with the [Python SDK](../sdk/python/README.md) installed. The [Node.js client](../sdk/typescript/README.md) is optional for mixed traffic.

## Compare CPU and CUDA under sustained load

Run both commands on the same Linux x86-64 NVIDIA host with the same installed SDK, Python, ONNX Runtime and FFmpeg versions. Use the `cuda` and `server` extras for both runs, or separate CPU and CUDA environments with matching versions. Install only one ONNX Runtime distribution per environment. Cache both the CPU and CUDA exports for the selected bundle before running offline. Put FFmpeg and FFprobe on PATH.

The following Bash commands use generated tones and two changing videos. Each run shares one scanner between the local checks and a temporary loopback HTTP service. To include Node prompts or narration, append the same `--node-client` or `--narration` arguments to the shared options. Repeat with a separate pair of reports for each bundle.

```bash
options=(--cache-dir /models --bundle small --threads 2 --requests 64 --concurrency 1 4 16 64
         --wait-ms 2 --seconds 60 --frames 8 --soak-seconds 180 --waves 3
         --settle-seconds 10 --upload-workers 3 --prompt-workers 4)
python -I -B scripts/benchmark_sdk_load.py "${options[@]}" --device cpu --output load-cpu.json &&
python -I -B scripts/benchmark_sdk_load.py "${options[@]}" --device cuda \
  --baseline load-cpu.json --output load-cuda.json
```

CPU is the default. Both modes require explicit placement for Text, Vision, Audio and OCR detection, orientation and recognition. The report records the initial video's `placement` and both isolated movies' `sustained_http.placement`. CUDA requires a positive count of assigned compute nodes on every stage. An unavailable device, missing stage, mixed route or fallback fails the run. A CUDA assignment can still leave individual operations and decoding on CPU. Each Python and Node replay must match its own device's isolated result, including provider information.

Use the exit status and top-level `passed` to judge the entire run. The optional `--baseline` requires a passing CPU report from this script with matching versions, architecture, operating system, source digests and load settings. Different video digests fail the comparison. On success, `cpu_baseline.delta_from_cpu` subtracts CPU measurements from the current run. Negative latency and peak RSS differences mean lower values. Positive throughput differences mean more completions per second. These differences have no pass threshold. Record image digests and GPU memory separately. Process RSS excludes GPU memory. The CUDA report includes GPU and driver information when available from `nvidia-smi`.

Prompt thresholds depend on each device's isolated scores. Use the [hardware checks](python-device-benchmarks.md#local-hardware-checks) for cross-device accuracy, placement and speed requirements. The historical results below cover CPU only.

## Run a 12-hour CPU test

Install the Python `standard,server` extras and the Node.js client in the project where you run the test. Prefetch the Small models, install FFmpeg and ffprobe and supply two WAV files you can use locally. This example loads each recording into a separate captioned video. It checks audio events and speech presence. It does not run transcription.

```sh
python -I -B scripts/benchmark_sdk_load.py --device cpu --bundle small \
  --threads 2 --seconds 60 --frames 8 --wait-ms 2 --settle-seconds 10 \
  --upload-workers 3 --prompt-workers 4 --soak-seconds 43200 --waves 48 \
  --node-client node_modules/notsosafety/dist/index.js \
  --narration first.wav second.wav --progress --output results.json > progress.jsonl
```

One scanner stays open across 48 intervals of 15 minutes each. Setup, admission checks, cancellations and draining the final uploads add wall time. The maximum timed duration is 86,400 seconds. `--progress` writes an aggregate checkpoint every ten seconds during traffic and a summary after each interval. In checkpoints, prompt and error counters cover Python requests. Read the Node counters in the interval summaries. Keep the output paths distinct.

The HTTP test counts latency samples in bins of 0.01 ms below one second and 1 ms from one second up. This keeps individual requests out of memory. Use the final report to check decisions, coverage, failures, cleanup and session reuse. Inspect the memory and descriptor counts after each interval for persistent growth. An interrupted run can leave progress records without a final report.

## Mixed Python and Node traffic

### Ordered scheduling in 0.1.0a11

The scanner now keeps each ready group in line while it polls for cancellation. Previously, reacquiring a timed lock allowed newer groups to start first. A test with three callers and a fixed 45 ms processing delay reproduced the problem. Separate regression tests verify that removing cancelled groups preserves the order of remaining video and prompt work.

The rebuilt Python wheel and the 0.1.0-alpha.4 Node package completed a 60-second repeat with **20 video uploads, 6,319 Python prompts and 1,935 Node prompts**. All matched the isolated references. The run used the same movies and worker counts as the three-wave test below. The host was shared and traffic duration differed between runs. Use the timings to understand the observed queue waits, without assuming a guaranteed improvement on other hosts.

| Measured latency | Median | p95 | Maximum |
| --- | ---: | ---: | ---: |
| Video queue | 5.60 s | 9.02 s | 9.46 s |
| Video end to end | 8.71 s | 13.48 s | 14.51 s |
| Python prompt end to end | 32.50 ms | 75.23 ms | 247.61 ms |

After eight incomplete uploads disconnected, a new request succeeded in 6.95 ms. An interrupted scanner worker released its slot in 6.12 ms. No decoder files or pending work remained. The final video replay completed during shutdown. All six model sessions were released and open file and socket counts returned to baseline.

### Initial run before ordered scheduling

An earlier 0.1.0a11 Python preview wheel and the 0.1.0-alpha.4 Node package completed **90 video uploads and 42,809 prompts** over three 60-second waves. Every response matched its isolated reference. The uploads totaled 1,023.4 MiB. The timed waves took 194.62 seconds including the final responses.

| Wave | Video uploads | Python prompts | Node prompts | Time to accept a new request after dropped uploads | Cancelled worker drained |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 28 | 9,646 | 2,835 | 5.91 ms | 134.19 ms |
| 2 | 30 | 10,732 | 3,176 | 27.98 ms | 5.98 ms |
| 3 | 32 | 12,852 | 3,568 | 4.10 ms | 6.41 ms |

Python prompt latency reached 34.05 ms at p95 and 48.15 ms at p99. Video p95 was 10.78 seconds. The slowest video took 24.42 seconds, with a maximum observed queue wait of 22.26 seconds. The scanner admitted up to three videos together. Reserve headroom for this variation when setting deadlines. The event loop delay was 2.45 ms at p95.

All 24 interrupted uploads released their slots. After each wave the scanner held zero pending items and zero reserved bytes. No decoder files remained. The final video finished during graceful service shutdown. All six ONNX sessions were reused and released, and open socket and file counts returned to their pre-service levels. The Python process peaked at 2,034.5 MiB, excluding FFmpeg and Node.

### Workload

The test uses the Small CPU bundle on an Apple M3 Max with two inference threads per session, Python 3.12.15, ONNX Runtime 1.32.0 and Node.js 26.13.1. The host ran other CPU workloads at the same time. The goal is to catch changed results, stalled work and resources that survive between waves. These measurements do not predict throughput on a dedicated host.

Three Python upload workers, four Python prompt workers and one Node prompt worker use one loopback service. The two 60-second movies show changing community announcements with a progress bar, captions and locally synthesized narration. The script loops each supplied WAV into an uncompressed 48 kHz stereo track. Both movies use the same eight-frame sampling settings. Speech is scored by the audio event model. Transcription is off.

Before each timed wave, the test opens eight multipart uploads and waits for the service to accept each request body. It sends 2 MiB of each movie, leaves the bodies incomplete and checks that the next plan request receives HTTP 503 with a retry hint. Health must remain available. The test then drops all eight connections, waits for the next valid plan request to succeed and checks for HTTP 422 on invalid input and 413 on an oversized JSON body.

A separate caller disconnects after the video decoder has opened its input. The test waits for the worker to acknowledge cancellation and return its admission slot. It also checks rejection of a local batch over the byte budget. At the end of each wave it checks for leftover items, reserved bytes and temporary video files. After the final wave it requests graceful shutdown while another video is in progress. The returned result must still match the isolated scan.

The Node caller sends prompts only. The Python and Node callers compare each result with an isolated Python reference, including exact scores, metadata, coverage, findings and decisions. Prompt cutoffs include the score itself and the next floating-point value above it. Python latency includes transfer time. The benchmark records counts and parity for Node separately. Wave durations include waiting for the last responses. Setup, interruption tests and the final shutdown replay are outside those durations.

### Reproduce the mixed run

Install the Python SDK with the `standard` and `server` extras and install the Node client. Cache the Small weights and put FFmpeg, FFprobe and Node on PATH. Supply two local WAVs that may be sent to the loopback service. Run `npm ci` and `npm run build` in `sdk/typescript`, then return to the repository root to repeat the initial workload on the installed scanner. Use `--soak-seconds 60 --waves 1` for a single wave.

```sh
python -I -B scripts/benchmark_sdk_load.py --bundle small --threads 2 --requests 64 --concurrency 1 4 16 64 --wait-ms 2 --seconds 60 --frames 8 --soak-seconds 180 --waves 3 --settle-seconds 10 --upload-workers 3 --prompt-workers 4 --node-client sdk/typescript/dist/index.js --narration library.wav movie.wav --output mixed-load.json
```

Omit `--narration` for locally generated tones or `--node-client` for Python only. The report contains aggregate results and code digests. It includes no audio, video, captions, extracted text, API keys or local file paths. The ten-second pause separates delayed platform initialization from the open-file counts collected during HTTP traffic.

## Earlier Python loopback test

The installed 0.1.0a10 wheel completed **33 video uploads and 15,377 prompts** with no errors or changes from isolated scans. This run used Small on an Apple M3 Max CPU, two inference threads, Python 3.12.15 and ONNX Runtime 1.32.0. The 60-second workload finished in 63.67 seconds including the final requests.

| Request | Completions/s | Median | p95 | p99 | Queue p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short prompt | 241.52 | 16.45 ms | 20.35 ms | 26.15 ms | 4.74 ms |
| 90-second video | 0.52 | 5.79 s | 5.82 s | 5.82 s | 3.82 s |

The server admitted up to three videos together. Uploads totaled 560.8 MiB, with 16.9 or 17.1 MiB per video. Of the prompts, 15,153 finished while the scanner held a video request. Event loop delay reached 2.06 ms at p95.

A caller that disconnected during video processing received cancellation in 0.85 ms. The worker confirmed cancellation and released its reservation within 127.33 ms. No pending requests, charged input bytes or decoder files remained. A subsequent over-budget batch was rejected and the final video replay matched its reference.

The process used 2,247 MiB before sustained traffic, peaked at 2,312 MiB and held 2,225 MiB after service shutdown. The scanner reused all six model sessions and released their Python objects on close. Open socket and file counts returned to their starting levels. After the event loop closed, no sockets remained open.

### What the test covers

One Python process runs Uvicorn on a temporary loopback port and shares a single warmed CPU scanner across requests. Three upload workers and four prompt workers each send their next request after the previous one returns. New requests stop after 60 seconds. Every request admitted before the deadline counts, including those that finish later. Reported throughput includes that final wait.

The two generated 90-second MOVs alternate title cards every second. Each has a different caption, tone and uncompressed 48 kHz stereo track. Each scan requests eight frames with scene selection off. The test checks that Vision and OCR process all eight, and that audio, prompt, video frame and OCR scores are present. Prompt cutoffs exercise both sides of equality. The test compares each response with an isolated local scan, including media metadata, per-source and worst scores, findings, decisions, hazards, coverage and errors. No upload bytes or extracted text go into the report.

Before sustained traffic starts, the test disconnects one HTTP caller after the decoder has opened a temporary video file. It waits for the scanner worker to confirm cancellation and return its admission slot. A separate explicit local batch exceeds the 128 MiB pending limit using repeated references to one immutable buffer. The test requires rejection before decoding. It then reuses the scanner for the timed traffic and a final video replay.

An observer samples scanner admission every 10 ms. The pending byte count distinguishes whole video buffers from short prompts. Simultaneous admission includes queued work. One scanner still runs only one media group at a time. Latency includes client serialization, upload, service work and response parsing. Scanner queue time starts after the HTTP body has been parsed. Event loop delay is the additional wait beyond the requested 10 ms sleep. The process memory measurements include both HTTP endpoints and the inference runtime, excluding FFmpeg child processes. Session reuse compares the six ONNX Runtime session objects by identity. Release checks use weak references after service shutdown and garbage collection.

These measurements describe a short local run with generated inputs on one shared machine. Real clients add network and upload delays. The test does not establish multi-hour memory stability, a production throughput target, performance on real speech or GPU capacity.

### Reproduce the sustained run

Install the SDK with both `standard` and `server` extras, put FFmpeg and FFprobe on PATH and populate the Small model cache. From the directory containing `scripts`, run the following with the installed SDK.

```sh
python -I -B scripts/benchmark_sdk_load.py --bundle small --threads 2 --requests 128 --concurrency 1 4 16 64 --wait-ms 2 --seconds 90 --frames 8 --soak-seconds 60 --upload-workers 3 --prompt-workers 4 --output load-http.json
```

The script runs the short local checks first. The HTTP test opens only a loopback listener with a random key and closes both the client and service on exit. A failed check returns a nonzero exit status. Omit `--soak-seconds` to skip the HTTP test and its server dependency.

## Earlier local replays

In the 0.1.0a9 replay, all 640 short messages matched their isolated references. At 16 concurrent calls the Small CPU scanner handled 589 messages/s. Running 64 calls concurrently during a 125-second video achieved 492 messages/s with p95 latency of 146 ms. All 128 messages finished first. The video took 3.29 seconds and peak process RSS reached 2,093 MiB. All 24 frames ran through Vision and OCR. Flashing analysis was incomplete at its duration limit.

### Earlier CPU reference

On an Apple M3 Max, the Small CPU scanner completed all 128 short messages submitted alongside a 125-second captioned video before the video finished. It processed 469 messages per second in that run. The video took 3.05 seconds. Its result was incomplete because the flashing check reached its duration limit.

### Measured load

These measurements used macOS 27.0.1 arm64, Python 3.12.15, ONNX Runtime 1.32.0 and four inference threads on December 22, 2026. One local `AsyncScanner` shared its warmed sessions across all runs. Model initialization from cached files took 1.54 seconds. The collection window was 2 ms with at most eight requests per group. Each row represents 128 asynchronous requests.

| Concurrent calls | Workload | Requests/s | Latency median / p95 (ms) | Queue median / p95 (ms) | Process peak RSS (MiB) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Text | 169 | 5.87 / 6.22 | 3.05 / 3.07 | 1,843 |
| 4 | Text | 364 | 10.98 / 11.58 | 3.08 / 3.16 | 1,844 |
| 16 | Text | 595 | 26.42 / 27.29 | 12.77 / 13.49 | 1,845 |
| 64 | Text | 566 | 106.27 / 120.50 | 92.76 / 107.43 | 1,846 |
| 64 | Text during a video scan | 469 | 118.59 / 147.71 | 103.37 / 133.45 | 1,888 |

For this workload, concurrency above 16 increased queueing and reduced throughput. The queue measurement includes waiting for an executor thread, the collection window and waiting to start processing the input. Latency measures the caller's elapsed time once the test admits the request. It excludes waiting for the benchmark's own concurrency limiter. Peak RSS is the cumulative high-water mark of the Python process through that row, including native allocations. It excludes FFmpeg subprocesses. RSS reached 2,084 MiB by the end of the video scan.

### Coverage and decision checks

The benchmark pairs four generated prompts with two phishing cutoffs each. One cutoff equals the isolated CPU score. The other is the next representable floating-point number above it. This exercises the threshold comparison on either side of equality. All 640 concurrent prompt results matched the isolated references on per-source scores, decisions, findings, errors and coverage. No prompt failed. In a separate three-row batch, the middle row had a truncated PNG. Only that row returned an incomplete result. The other two matched their isolated results.

The generated video showed a text card with a 440 Hz tone and an accompanying caption. Vision scored all 24 sampled frames, OCR checked all 24 and returned 24 text streams. Audio coverage was 125.056 seconds after decoding. The flashing check analyzed through 119.5 seconds at the input frame rate. It reported `flashing_duration_limit` for the remainder, which prevented a clear decision. The video used 1,214 ms for collection and 1,831 ms for scoring. The upload, caption, audio and extracted frame text kept separate source scores.

In a separate cancellation check, the caller cancelled the same video 100 ms after submission. The caller received cancellation in 0.11 ms. A subsequent text scan finished 18.71 ms after cancellation. The video retained its admission slot until the decoder returned. Both pending counters were zero after 115.87 ms. A separate 601-second silent WAV exceeded the 600-second audio limit. The caption still ran and the result reported `audio_duration_limit` and an incomplete decision.

These earlier measurements cover a short local CPU benchmark. The machine was shared with other work. These numbers do not establish sustained throughput, memory limits for every media type, model accuracy, GPU performance or HTTP service capacity.

### Reproduce the earlier local test

Install the SDK's `standard` extra and provide FFmpeg and FFprobe on PATH. Before going offline, populate the cache for the Small CPU bundle including the OCR models. Run the following with the installed SDK from the source directory.

```sh
python -B scripts/benchmark_sdk_load.py --bundle small --threads 4 --requests 128 --concurrency 1 4 16 64 --wait-ms 2 --seconds 125 --frames 24 --output load.json
```

The script generates its inputs locally and writes aggregate timings, coverage and failure counts. It exits unsuccessfully on a changed prompt result, unexpected media error, incomplete frame coverage, failed isolation or lack of prompt progress during the video. Use `--cache-dir` for a separate model cache. The RSS field is unavailable on Windows. Run `python -B -m pytest -q sdk/python/tests/test_sdk_load.py sdk/python/tests/test_sdk_runtime.py` to exercise the admission, cancellation and shutdown contracts without model downloads.

## Runtime behavior

- Ready scan groups now wait in arrival order within separate media and text queues. Checking for cancellation preserves the group’s place. A fully cancelled group leaves its queue. Individual requests may still finish out of order when they use different queues, join an existing batch or require different preparation time.

- One scanner shares its item and byte budgets across synchronous and asynchronous work, including explicit batches, early-stop scans and policy comparisons. In-memory inputs are charged before copying. A path is charged before the worker reads the file. Exceeding a budget raises `BatchFull`.
- Ordinary text-only calls and attachment calls collect separately. One text group can progress while another group decodes or scores media. A single explicit mixed batch still preserves input order. Asynchronous media dispatch is bounded to at most four outstanding executor calls per client to leave room for prompts on the default executor.
- Cancellation is cooperative. Pending rows are skipped. Running work checks for cancellation between stages, OCR frames and scoring batches. A call already inside a native decoder, an inference kernel or another blocking provider can continue until it returns. The admission budget stays charged while that work is still using the input. Closing a scanner waits for active processing before releasing its models.
- Starting in 0.1.0a10, cancelling a queued asynchronous request releases its reservation immediately when the executor has not started the work. If a provider interrupts a shared batch, each waiting caller is notified. The scanner can accept fresh work after the failure.
- In 0.1.0a11, timing out or disconnecting before an HTTP worker starts releases the parsed request and its slot. Once a worker starts, its slot stays occupied until it finishes. When the service shuts down, pending body reads stop and active workers drain before the scanner closes.
- Calling `await client.close()` on the local asynchronous scanner stops new admissions before waiting for a free executor thread. Concurrent callers share cleanup. Cancelling one caller waiting for close leaves cleanup running while the event loop remains active.
