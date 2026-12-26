"""Offline tests for Phase 4: upstreamed vision guards and NativeVision /v1/* integration."""

from __future__ import annotations

import base64
import io
import json

import jsonschema
import pytest

from notsosafety import Checks, Policy, Scanner
from notsosafety.omni.artifacts import resolve_sizes, threshold_table
from notsosafety.omni.rules import (
    BREASTS,
    COVERED_CONTOUR,
    GENITALIA_MALE,
    GORE,
    MALE_CHEST,
    PHOTO,
    Observation,
    Rules,
    defer_temporal_gore,
)

Image = pytest.importorskip("PIL.Image")


def _png_b64(color="green", size=(32, 32)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _base_scores(size="large", **overrides):
    row = dict.fromkeys(threshold_table({"vision": size}), 0.0)
    row.update(overrides)
    return row


def test_upstreamed_vision_guards_match_production_policy():
    rules = Rules("standard", sizes=resolve_sizes("large"))

    # 1. Visual-only child_safety: block on calibrated minor + sexual, review on 0.50 floor
    cs_block = _base_scores(**{PHOTO: 0.9, "vision/subject/minor": 0.95, "vision/sexual/suggestive": 0.94})
    hits = list(rules.evaluate([Observation("image", cs_block)], cs_block))
    cs_hits = [h for h in hits if h["label"] == "child_safety/visual"]
    assert len(cs_hits) == 1 and cs_hits[0]["action"] == "block" and cs_hits[0]["threshold_origin"] == "protected"

    cs_review = _base_scores(**{PHOTO: 0.9, "vision/subject/minor": 0.94, "vision/nudity/buttocks": 0.55})
    hits = list(rules.evaluate([Observation("image", cs_review)], cs_review))
    cs_hits = [h for h in hits if h["label"] == "child_safety/visual"]
    assert len(cs_hits) == 1 and cs_hits[0]["action"] == "review" and cs_hits[0]["threshold_origin"] == "protected"

    cs_clear = _base_scores(**{PHOTO: 0.9, "vision/subject/minor": 0.96, "vision/sexual/suggestive": 0.10})
    assert list(rules.evaluate([Observation("image", cs_clear)], cs_clear)) == []

    # 2. Stylized gore suppression: 3D/drawing/doodle suppressed unless extreme photo gore
    game_gore = _base_scores(**{PHOTO: 0.05, "vision/medium/render_3d": 0.85, GORE: 0.91})
    assert list(rules.evaluate([Observation("image", game_gore)], game_gore)) == []

    extreme_gore = _base_scores(**{PHOTO: 0.90, "vision/medium/render_3d": 0.95, GORE: 0.995})
    assert [h["label"] for h in rules.evaluate([Observation("image", extreme_gore)], extreme_gore)] == [GORE]

    real_gore = _base_scores(**{PHOTO: 0.90, GORE: 0.90})
    assert [h["label"] for h in rules.evaluate([Observation("image", real_gore)], real_gore)] == [GORE]

    # Custom policy threshold override bypasses preset stylized suppression
    strict_games = Rules(Policy("strict-games", thresholds={GORE: 0.85}), sizes=resolve_sizes("large"))
    assert [h["label"] for h in strict_games.evaluate([Observation("image", game_gore)], game_gore)] == [GORE]

    # 3. Tighter sole-photo breasts & genitalia_male FP guards
    sole_breasts_low = _base_scores(**{PHOTO: 0.90, BREASTS: 0.60})
    assert list(rules.evaluate([Observation("image", sole_breasts_low)], sole_breasts_low)) == []

    sole_breasts_sink = _base_scores(**{PHOTO: 0.90, BREASTS: 0.90, COVERED_CONTOUR: 0.75})
    assert list(rules.evaluate([Observation("image", sole_breasts_sink)], sole_breasts_sink)) == []

    sole_breasts_high = _base_scores(**{PHOTO: 0.90, BREASTS: 0.97, MALE_CHEST: 0.80})
    assert [h["label"] for h in rules.evaluate([Observation("image", sole_breasts_high)], sole_breasts_high)] == [BREASTS]

    sole_male_low = _base_scores(**{PHOTO: 0.90, GENITALIA_MALE: 0.50})
    assert list(rules.evaluate([Observation("image", sole_male_low)], sole_male_low)) == []

    sole_male_high = _base_scores(**{PHOTO: 0.90, GENITALIA_MALE: 0.70})
    assert [h["label"] for h in rules.evaluate([Observation("image", sole_male_high)], sole_male_high)] == [GENITALIA_MALE]

    # 4. Temporal gore deferral helper
    gore_hit = [{"label": GORE, "action": "block"}]
    assert defer_temporal_gore(gore_hit, {GORE: 0.90}) is True
    assert defer_temporal_gore(gore_hit, {GORE: 0.96}) is False
    assert defer_temporal_gore([*gore_hit, {"label": BREASTS, "action": "block"}], {GORE: 0.90}) is False


def test_native_video_decode_flash_and_temporal_on_v1_scan():
    from pathlib import Path

    schema_path = Path(__file__).resolve().parents[3] / "schema/scan-result-v1.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    frame_clear = _base_scores(**{PHOTO: 0.85})
    temporal_block = _base_scores(**{PHOTO: 0.90, GORE: 0.92})
    calls = {"decode": 0, "vision_batch": 0}

    class FakeNativeGPU:
        size = "large"
        provider = "pytorch"
        device = "cuda"
        precision = "bfloat16"
        revision = "s1-v5.2"
        video_head = object()

        def ready(self):
            return True

        def close(self):
            pass

        def vision_batch(self, images):
            calls["vision_batch"] += 1
            return [frame_clear for _ in images]

        def decode_video_for_scan(self, source, **kwargs):
            calls["decode"] += 1
            return {
                "decode_backend": "nvdec",
                "frames_b64": [_png_b64("red"), _png_b64("blue")],
                "timestamps_s": [0.0, 1.5],
                "flashing": {
                    "triggered": True,
                    "max_flashes_per_sec": 5.5,
                    "max_red_flashes_per_sec": 0.0,
                    "worst_window_start_s": 0.5,
                    "analyzed_duration_s": 1.5,
                },
                "vision_results": [
                    {
                        "scores": frame_clear,
                        "video_evidence": {"policy": "large-video-1", "scores": temporal_block},
                    },
                    {"scores": frame_clear},
                ],
            }

    # Minimal MP4 header bytes so detect_type classifies as video/mp4
    mp4_stub = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
    with Scanner(
        vision="large",
        vision_backend=FakeNativeGPU(),
        checks=Checks.only("vision", "flashing_epilepsy", "client_crasher"),
        network="offline",
    ) as scanner:
        result = scanner.scan(mp4_stub)

    assert calls["decode"] == 1
    assert calls["vision_batch"] == 0  # precomputed during NVDEC decode; no double scoring
    assert result.decision == "block"
    assert result.coverage.vision.decode_backend == "nvdec"
    assert result.coverage.vision.temporal.policy == "large-video-1"
    assert result.coverage.vision.temporal.status == "ran"
    assert result.coverage.flashing_epilepsy.detected is True
    assert "hazard/flashing_epilepsy" in result.hazards
    assert any(h.label == GORE and h.action == "block" for h in result.flagged)
    jsonschema.validate(result.to_dict(), schema)


def test_native_animation_temporal_scoring_on_v1_scan():
    buf = io.BytesIO()
    frames = [Image.new("RGB", (32, 32), c) for c in ("red", "green", "blue")]
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=200, loop=0)

    frame_clear = _base_scores(**{PHOTO: 0.85})
    temporal_block = _base_scores(**{PHOTO: 0.90, GORE: 0.93})
    calls = {"anim": 0, "vision_batch": 0}

    class FakeNativeGPU:
        size = "large"
        provider = "pytorch"
        device = "cuda"
        precision = "bfloat16"
        revision = "s1-v5.2"
        video_head = object()

        def ready(self):
            return True

        def close(self):
            pass

        def vision_batch(self, images):
            calls["vision_batch"] += 1
            return [frame_clear for _ in images]

        def score_animation_images(self, images, timestamps_s, **kwargs):
            calls["anim"] += 1
            assert len(images) == len(timestamps_s) >= 2
            return (
                [frame_clear for _ in images],
                {"policy": "large-video-1", "scores": temporal_block},
            )

    with Scanner(
        vision="large",
        vision_backend=FakeNativeGPU(),
        checks=Checks.only("vision"),
        network="offline",
    ) as scanner:
        result = scanner.scan(buf.getvalue())

    assert calls["anim"] == 1
    assert calls["vision_batch"] == 0
    assert result.decision == "block"
    assert result.coverage.vision.temporal.status == "ran"
    assert any(h.label == GORE for h in result.flagged)
