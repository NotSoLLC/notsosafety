# Build from a directory containing only this Dockerfile and the reviewed SDK wheel.
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_COMPILE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN useradd --create-home -u 10001 update && \
    install -o update -g update -m 0700 -d /keys && \
    install -o update -g update -m 0755 -d /catalog /database
RUN --mount=type=bind,target=/wheels set -e; \
    set -- /wheels/notsosafety-*.whl; test "$#" = 1; \
    pip install --no-cache-dir --no-compile "$1[links,server]" && pip check
USER update
ENTRYPOINT ["notsosafety", "intelligence"]
