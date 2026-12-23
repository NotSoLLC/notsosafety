# Build with the reviewed wheel and this file as the entire build context.
FROM python:3.13-slim AS runtime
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
with ZipFile(wheel) as archive:
    info, = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
    meta = BytesParser().parsebytes(archive.read(info))
for extra in ("standard", "cuda"):
    dependencies = []
    for raw in meta.get_all("Requires-Dist"):
        req = Requirement(raw)
        if not req.marker or any(req.marker.evaluate({"extra": value}) for value in ("", extra, "server")):
            req.marker = None
            dependencies.append(str(req))
    Path(f"/{extra}.txt").write_text("\n".join(sorted(dependencies)) + "\n")
PY

FROM runtime AS cuda
COPY --from=metadata /cuda.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip pip install --no-compile -r /tmp/requirements.txt
RUN --mount=type=bind,target=/wheels pip install --no-compile --no-deps /wheels/notsosafety-*.whl && pip check
USER scanner
# CUDA is opt-in. Its FP16 exports can change decisions at policy thresholds.
ENV NOTSOSAFETY_DEVICE=cpu

FROM runtime AS cpu
COPY --from=metadata /standard.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip pip install --no-compile -r /tmp/requirements.txt
RUN --mount=type=bind,target=/wheels pip install --no-compile --no-deps /wheels/notsosafety-*.whl && pip check
USER scanner
ENV NOTSOSAFETY_DEVICE=cpu
