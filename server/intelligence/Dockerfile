# Build from a directory containing only this Dockerfile and the reviewed SDK wheel.
FROM python:3.13-slim@sha256:70729b46c69b4f1e97c4822c1af3df53a1476cf5ddc6c087c0c10bc3a5678c2f
LABEL org.opencontainers.image.title="NotSoSafety Intelligence" \
      org.opencontainers.image.description="Signed hostname reputation publisher and offline installer for NotSoSafety" \
      org.opencontainers.image.url="https://notsosafety.com" \
      org.opencontainers.image.source="https://github.com/NotSoLLC/notsosafety" \
      org.opencontainers.image.licenses="Apache-2.0"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_COMPILE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN useradd --create-home -u 10001 update && \
    install -o update -g update -m 0700 -d /keys && \
    install -o update -g update -m 0755 -d /catalog /database
RUN --mount=type=bind,target=/wheels set -e; \
    set -- /wheels/notsosafety-*.whl; test "$#" = 1; \
    pip install --no-cache-dir --no-compile "$1[links,server]" && pip check
USER update
ENTRYPOINT ["notsosafety", "intelligence"]
