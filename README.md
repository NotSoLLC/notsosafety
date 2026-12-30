# NotSoSafety SDK

Scan messages, images, video, audio and documents for moderation. Python can run the models locally. Python and Node.js can also send inputs to a self-hosted HTTP server.

**[Release candidate 2](https://github.com/NotSoLLC/notsosafety/releases/tag/v0.1.0rc2)** includes the Python `0.1.0rc2` wheel and source archive, the Node.js `0.1.0-rc.2` package and their SHA-256 checksums. You can also [build the packages locally](#build-the-packages-from-source).

| Start here | What you can do |
| --- | --- |
| [Python](sdk/python/README.md) | Scan locally, use the CLI, compare policies or connect to a server. |
| [Node.js and TypeScript](sdk/typescript/README.md) | Send text and files to a server from Node.js 20.3 or newer. |
| [Self-hosted server](server/README.md) | Run the API, configure authentication and set upload and output limits. |

## Try a local text scan

Use Python 3.10 or newer in a virtual environment. Run these commands from the repository root.

```sh
python -B -m pip install --no-compile './sdk/python[text]'
notsosafety scan --model small --only text --text "A walk in the park." --json
```

The first scan downloads the model from Hugging Face. The message stays on your machine. The decision can be `clear`, `review`, `block` or `incomplete`. Check `coverage` and `errors` to see which checks ran.

## Runtime support

The [CI workflow](.github/workflows/ci.yml) targets Linux, Windows and macOS. The table lists the versions configured for testing. Check the workflow results for the revision you plan to use.

| Component | Minimum runtime | CI targets | Install |
| --- | --- | --- | --- |
| Local Python scanner and CLI | Python 3.10 | 3.10, 3.11, 3.12, 3.13 | `text` for text alone or `standard` for CPU scans |
| Self-hosted HTTP API | Python 3.10 or Docker | 3.10, 3.11, 3.12, 3.13 | `standard,server` or `ghcr.io/notsollc/notsosafety:0.1.0rc2` |
| Python HTTP client | Python 3.10 | 3.10, 3.11, 3.12, 3.13 | Base package without extras |
| Node.js HTTP client | Node.js 20.3 | 20, 22, 24 | npm package with TypeScript declarations |

For [untrusted uploads](docs/security.md#python-and-untrusted-uploads), use Python 3.11 or newer with a current Pillow release on the scanner. Limit Python 3.10 to the HTTP client and trusted local inputs.

CPU is the default and the reference for moderation decisions. Install FFmpeg and ffprobe on the machine running the models for video and compressed audio. Remote clients need only the API endpoint and any required credentials.

Core ML on Apple silicon, CUDA on Linux with NVIDIA hardware and DirectML on Windows are experimental. Forced CUDA has changed decisions in testing. DirectML still needs hardware verification. Compare [device results](docs/python-device-benchmarks.md#local-hardware-checks) on your own inputs before enabling acceleration.

## Guides

- Check [compatibility](docs/compatibility.md) before pairing clients and servers or upgrading an existing installation.
- [Compare policies](sdk/python/README.md#compare-presets-and-a-custom-policy) and [interpret a result](sdk/python/README.md#interpret-a-result).
- [Configure privacy and offline scanning](docs/security.md) or [set up signed reputation updates](docs/intelligence.md).
- [Measure device performance and decision changes](docs/python-device-benchmarks.md) and [test concurrent traffic](docs/sdk-load.md).
- Review the [HTTP contract](server/README.md#http-contract), [request schema](schema/scan-request-v1.json) and [result schema](schema/scan-result-v1.json).
- Read the [release notes](CHANGELOG.md) before upgrading.

## Build the packages from source

Install Python, uv, Twine, Node.js and npm. From the repository root, choose a new output directory and run the builder.

```sh
python -I -B scripts/build_sdk.py --output release
```

The builder runs Twine checks, installs the Python wheel and source distribution in separate environments and tests the remote client and schemas without ML packages. It also tests the Node.js client and checks the types from the installed npm package. The command never publishes packages.

On success, `release/` contains `SHA256SUMS` and three packages.

- `notsosafety-0.1.0rc2-py3-none-any.whl` is the Python wheel.
- `notsosafety-0.1.0rc2.tar.gz` contains the Python source distribution.
- `notsosafety-0.1.0-rc.2.tgz` is the npm package.

## License

NotSoCompany distributes the SDK under [Apache-2.0](LICENSE). See the [copyright notice](NOTICE). Model weights download separately. Review the [model cards](https://huggingface.co/NotSoCompany) for their licenses and limitations.
