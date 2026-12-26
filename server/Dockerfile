# Build with the reviewed wheel and this file as the entire build context.
FROM python:3.13-slim@sha256:70729b46c69b4f1e97c4822c1af3df53a1476cf5ddc6c087c0c10bc3a5678c2f AS runtime
LABEL org.opencontainers.image.title="NotSoSafety API" \
      org.opencontainers.image.description="Self-hosted content moderation API for text, images, video, audio and files" \
      org.opencontainers.image.url="https://notsosafety.com" \
      org.opencontainers.image.source="https://github.com/NotSoLLC/notsosafety" \
      org.opencontainers.image.licenses="Apache-2.0"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_COMPILE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TOKENIZERS_PARALLELISM=false HOME=/srv/scanner
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home -d /srv/scanner -u 10001 scanner
WORKDIR /srv/scanner
EXPOSE 8080
ENTRYPOINT ["notsosafety-server", "--host", "0.0.0.0"]

# Separate dependency resolution from SDK changes so edits reuse native libraries.
FROM runtime AS metadata
RUN --mount=type=cache,target=/root/.cache/pip pip install --no-compile "packaging>=24"
RUN --mount=type=bind,target=/wheels python -B - <<'PY'
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile
from packaging.requirements import Requirement

wheel, = Path("/wheels").glob("notsosafety-*.whl")
native_root = Path("/native-src")
native_root.mkdir(parents=True, exist_ok=True)
with ZipFile(wheel) as archive:
    info, = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
    meta = BytesParser().parsebytes(archive.read(info))
    prefix = "notsosafety/gpu/native/"
    for name in archive.namelist():
        if name.startswith(prefix) and not name.endswith("/"):
            rel = Path(name.removeprefix(prefix))
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe wheel member: {name}")
            target = native_root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))

targets = {
    "standard": ("", "standard", "server", "links"),
    "cuda": ("", "cuda", "server", "links"),
    "native": ("", "standard", "server", "links", "native", "nvdec"),
}
for target, extras in targets.items():
    dependencies = []
    for raw in meta.get_all("Requires-Dist"):
        req = Requirement(raw)
        if target == "native" and req.name.lower() == "torch":
            continue
        if not req.marker or any(req.marker.evaluate({"extra": value}) for value in extras):
            req.marker = None
            dependencies.append(str(req))
    Path(f"/{target}.txt").write_text("\n".join(sorted(set(dependencies))) + "\n")
PY

# Compile the optional Rust hybrid video tracker against the stable Python ABI.
FROM rust:1.94-slim-bookworm@sha256:cf9dd0ec73e75f827fe59123fff9dc65af1a1c8363c3c31ee8d7f8ad0b6a5fb2 AS video-native
WORKDIR /native
COPY --from=metadata /native-src/ ./
ENV PYO3_NO_PYTHON=1 PYTHONDONTWRITEBYTECODE=1
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    cargo build --release --locked --features pyo3/extension-module,pyo3/abi3-py310,video-avx512

FROM runtime AS cuda
COPY --from=metadata /cuda.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip pip install --no-compile -r /tmp/requirements.txt
RUN --mount=type=bind,target=/wheels pip install --no-compile --no-deps /wheels/notsosafety-*.whl && pip check
USER scanner
# CUDA is opt-in. Its FP16 exports can change decisions at policy thresholds.
ENV NOTSOSAFETY_DEVICE=cpu

# Linux x86-64 NVIDIA image with PyTorch BF16, NVDEC and the compiled Rust hybrid decoder.
FROM pytorch/pytorch:2.14.1-cuda13.2-cudnn9-runtime@sha256:c4ab67f95221a342dff0e8ca4543a7b8885f79f7a0029c0e2e39685d5eaf1722 AS native
LABEL org.opencontainers.image.title="NotSoSafety API (Native GPU)" \
      org.opencontainers.image.description="Self-hosted content moderation API with PyTorch CUDA, NVDEC and hybrid video decoding" \
      org.opencontainers.image.url="https://notsosafety.com" \
      org.opencontainers.image.source="https://github.com/NotSoLLC/notsosafety" \
      org.opencontainers.image.licenses="Apache-2.0"
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_PREFER_BINARY=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_COMPILE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    HOME=/srv/scanner \
    NOTSOSAFETY_DEVICE=cpu
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home -d /srv/scanner -u 10001 scanner
COPY --from=metadata /native.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip pip install --no-compile -r /tmp/requirements.txt \
    && rm -f /tmp/requirements.txt \
    && (pip uninstall -y spin || true)
ARG INCLUDE_PDQ=0
RUN if [ "$INCLUDE_PDQ" = 1 ]; then pip install --no-compile --no-cache-dir --only-binary=:all: pdqhash==0.2.9; fi
RUN --mount=type=bind,target=/wheels pip install --no-compile --no-cache-dir --no-deps /wheels/notsosafety-*.whl && pip check
COPY --from=video-native /native/target/release/lib_video_native.so /tmp/lib_video_native.so
RUN install -m 755 /tmp/lib_video_native.so "$(python -B -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/notsosafety/gpu/_video_native.abi3.so" \
    && rm -f /tmp/lib_video_native.so \
    && python -B -c 'import torch, av; from cuda.bindings import driver, nvrtc; from notsosafety.gpu._video_native import VideoSafetyTracker; assert hasattr(VideoSafetyTracker, "push_yuv420_720")'
WORKDIR /srv/scanner
USER scanner
EXPOSE 8080
ENTRYPOINT ["notsosafety-server", "--host", "0.0.0.0"]

FROM runtime AS cpu
COPY --from=metadata /standard.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip pip install --no-compile -r /tmp/requirements.txt
RUN --mount=type=bind,target=/wheels pip install --no-compile --no-deps /wheels/notsosafety-*.whl && pip check
USER scanner
ENV NOTSOSAFETY_DEVICE=cpu
