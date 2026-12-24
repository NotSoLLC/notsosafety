"""Authenticated image, animation and video operations for a shared SDK scanner."""
import base64
import binascii
import os
import secrets
import time

from fastapi import FastAPI, File, Form, HTTPException
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST
from starlette.datastructures import Headers
from pydantic import BaseModel, Field, FiniteFloat
from .vision_review import VIDEO_POLICY
from ..omni.server import create_app as create_sdk_app

from .scorer import ScorerLost, UnsupportedVideoDecode


MAX_IMAGES = 128  # one video's worth of frames (the safety scanner extracts at most 120)
MAX_VIDEO_BYTES = int(os.getenv('NOTSOSAFETY_VIDEO_MAX_BYTES', str(64 * 1024 * 1024)))


def unavailable() -> HTTPException:
    return HTTPException(status_code=503, detail='The scorer is not responding')


class ScoreBody(BaseModel):
    # base64 encoded images (jpeg/png/webp/bmp), one per frame
    images: list[str] = Field(min_length=1, max_length=MAX_IMAGES)
    stop_on_flag: bool = False
    scan_adult: bool = True


class AnimationBody(BaseModel):
    images: list[str] = Field(min_length=2, max_length=MAX_IMAGES)
    timestamps_s: list[FiniteFloat] = Field(min_length=2, max_length=MAX_IMAGES)
    video_policy: str
    stop_on_flag: bool = False


def create_app(scanner, *, vision_api_key, api_key, **options):
    """Share one vision backend and lifespan. Authenticate before parsing media."""
    from . import NativeVision

    backend = scanner.vision_backend
    if not isinstance(backend, NativeVision):
        raise ValueError("NativeVision is required")
    if (not api_key or not isinstance(vision_api_key, str) or not vision_api_key
            or not vision_api_key.isascii() or not vision_api_key.isprintable()
            or " " in vision_api_key or vision_api_key == api_key):
        raise ValueError("Use separate SDK and vision credentials")
    bearer = ("Bearer " + vision_api_key).encode("ascii")
    sdk = create_sdk_app(scanner, api_key=api_key, **options)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
    scorer, metrics, video_head = backend.scorer, backend.metrics, backend.video_head

    @app.get('/health')
    def health():
        # 503 `lost` while a run is stuck (a frozen gpu, `ok` again by itself once it returns) or every run fails
        lost = scorer.lost
        body = {
            'device': scorer.device,
            'model': scorer.model_name,
            'scorer': scorer.stats(),
            'temporal_graph': scorer.feature_graph.stats() if video_head is not None else None,
            'tile_batches': scorer.tile_batches.stats(),
            'status': 'lost' if lost else 'ok',
            'video_decode': scorer.video_decode_info(),
            'video_policy': VIDEO_POLICY['id'] if video_head is not None else 'frames',
            'animation_policy': VIDEO_POLICY['id'] if video_head is not None else 'frames',
        }
        return JSONResponse(body, status_code=503 if lost else 200)

    @app.get('/metrics')
    def prometheus_metrics():
        return Response(content=metrics.render(scorer.video_decode_info()), media_type=CONTENT_TYPE_LATEST)

    @app.get('/diagnostics/timings')
    def recent_timings(after: int = 0):
        return metrics.recent(after)

    @app.post('/score')
    def score(body: ScoreBody):
        # Fail fast on a stuck scorer so the API can withhold unscanned media.
        if scorer.refusing:
            raise unavailable()

        started = time.monotonic()
        buffers = []
        for image in body.images:
            try:
                buffers.append(base64.b64decode(image, validate=True))
            except (binascii.Error, ValueError):
                buffers.append(b'')

        try:
            results = backend.score(buffers, stop_on_flag=body.stop_on_flag, scan_adult=body.scan_adult)
            metrics.request('images', started, 'ok', len(buffers), sum(row is not None for row in results))
            return {'model': scorer.model_name, 'results': results}
        except ScorerLost:
            raise unavailable()

    @app.post('/score-animation')
    def score_animation(body: AnimationBody):
        """One complete animation per request. Ordinary /score batches can mix unrelated images."""
        if video_head is None or body.video_policy != VIDEO_POLICY['id']:
            raise HTTPException(status_code=501, detail='Animation policy unavailable')
        if scorer.refusing:
            raise unavailable()
        times = body.timestamps_s
        if len(times) != len(body.images) or times[0] < 0 or any(b < a for a, b in zip(times, times[1:])):
            raise HTTPException(status_code=422, detail='Invalid animation timeline')
        if sum(map(len, body.images)) > MAX_VIDEO_BYTES * 4 // 3 + MAX_IMAGES * 4:
            raise HTTPException(status_code=413, detail='Animation samples too large')
        started = time.monotonic()
        try:
            frames = [base64.b64decode(data, validate=True) for data in body.images]
        except (binascii.Error, ValueError):
            raise HTTPException(status_code=422, detail='Invalid animation samples')
        try:
            rows = backend.score_animation(frames, times, stop_on_flag=body.stop_on_flag)
        except UnsupportedVideoDecode as error:
            if str(error) == 'animation_busy':
                raise HTTPException(status_code=429, detail=str(error))
            raise unavailable() from error
        except ScorerLost:
            raise unavailable()
        metrics.request('animation', started, 'ok', len(frames), sum(row is not None for row in rows))
        return {'model': scorer.model_name, 'results': rows}

    @app.post('/decode-video')
    def decode_video(
        video: bytes = File(...),
        max_frames: int = Form(120),
        max_edge: int = Form(1024),
        score: bool = Form(False),
        stop_on_flag: bool = Form(False),
        scan_adult: bool = Form(True),
        compact: bool = Form(False),
        video_policy: str = Form(""),
    ):
        if scorer.refusing:
            raise unavailable()
        if not video or len(video) > MAX_VIDEO_BYTES:
            raise HTTPException(
                status_code=422,
                detail=f'Video size must be between 1 and {MAX_VIDEO_BYTES} bytes.',
            )
        temporal = (video_head is not None and video_policy == VIDEO_POLICY['id']
                    and score and compact and scan_adult)
        try:
            result = backend.decode_video(
                video, max_frames=max_frames, max_edge=max_edge, score=score,
                stop_on_flag=stop_on_flag, scan_adult=scan_adult, compact=compact, temporal=temporal,
            )
        except UnsupportedVideoDecode as error:
            raise HTTPException(status_code=422, detail=str(error))
        except ScorerLost:
            raise unavailable()
        return {'model': scorer.model_name, **result}

    paths = frozenset(route.path for route in app.routes)

    async def service(scope, receive, send):
        if scope["type"] != "http" or scope["path"] not in paths:
            return await sdk(scope, receive, send)
        if scope["path"] != "/health":
            headers = Headers(scope=scope).getlist("authorization")
            if len(headers) != 1 or not secrets.compare_digest(headers[0].encode(), bearer):
                return await Response(status_code=401)(scope, receive, send)
        return await app(scope, receive, send)

    return service
