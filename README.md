# NotSoSafety SDK

Scan messages, images, video, audio and documents for moderation. Python can run the models locally. Python and Node.js can also send inputs to a self-hosted HTTP server.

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

## Guides

- [Compare policies](sdk/python/README.md#compare-presets-and-a-custom-policy) and [interpret a result](sdk/python/README.md#interpret-a-result).
- [Configure privacy and offline scanning](docs/security.md) or [set up signed reputation updates](docs/intelligence.md).
- [Measure device performance and decision changes](docs/python-device-benchmarks.md) and [test concurrent traffic](docs/sdk-load.md). CPU is the default. Forced CUDA can change decisions.
- Review the [HTTP contract](server/README.md#http-contract), [request schema](schema/scan-request-v1.json) and [result schema](schema/scan-result-v1.json).
- Read the [release notes](CHANGELOG.md) before upgrading.

## Build the packages from source

Install Python, uv, Twine, Node.js and npm. From the repository root, choose a new output directory and run the builder.

```sh
python -I -B scripts/build_sdk.py --output release
```

The builder runs Twine checks, installs the Python wheel and source distribution in separate environments and tests the remote client and schemas without ML packages. It also tests the Node.js client and checks the types from the installed npm package. On success, `release/` contains the three packages and `SHA256SUMS`. The command never publishes packages.

## License

NotSoCompany distributes the SDK under [Apache-2.0](LICENSE). See the [copyright notice](NOTICE). Model weights download separately. Review the [model cards](https://huggingface.co/NotSoCompany) for their licenses and limitations.
