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

    cs_review = _base_scores(**{PHOTO: 0.9, "vision/subject/minor": 0.94, "vision/nudity/buttocks": 0.62})
    hits = list(rules.evaluate([Observation("image", cs_review)], cs_review))
    cs_hits = [h for h in hits if h["label"] == "child_safety/visual"]
    assert len(cs_hits) == 1 and cs_hits[0]["action"] == "review" and cs_hits[0]["threshold_origin"] == "protected"

    cs_below_non_explicit_floor = _base_scores(**{PHOTO: 0.9, "vision/subject/minor": 0.94, "vision/nudity/buttocks": 0.55})
    assert list(rules.evaluate([Observation("image", cs_below_non_explicit_floor)], cs_below_non_explicit_floor)) == []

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


def test_temporal_support_clearing_and_clip_only_child_safety_demotion():
    rules = Rules("standard", sizes=resolve_sizes("large"))
    # Weak single-frame explicit hit (< 0.64) with zero temporal support (< 0.03) is suppressed
    weak_frame = _base_scores(**{PHOTO: 0.90, "vision/nudity/genitalia_female": 0.40})
    clear_clip = _base_scores(**{PHOTO: 0.90, "vision/nudity/genitalia_female": 0.01})
    hits = list(
        rules.evaluate(
            [
                Observation("video_frame", weak_frame, {"frame": 0, "timestamp_s": 0.0}),
                Observation("video_frame", clear_clip, {"temporal": True}),
            ],
            weak_frame,
        )
    )
    assert hits == []

    # Strong single-frame hit (>= 0.64) is NOT cleared even when temporal support is low
    strong_frame = _base_scores(**{PHOTO: 0.90, "vision/nudity/genitalia_female": 0.72})
    hits = list(
        rules.evaluate(
            [
                Observation("video_frame", strong_frame, {"frame": 0, "timestamp_s": 0.0}),
                Observation("video_frame", clear_clip, {"temporal": True}),
            ],
            strong_frame,
        )
    )
    assert [h["label"] for h in hits] == ["vision/nudity/genitalia_female"]

    # Clip-only visual child_safety is demoted to review (never block without single-frame co-occurrence)
    clear_frame = _base_scores(**{PHOTO: 0.90})
    clip_cs = _base_scores(**{PHOTO: 0.90, "vision/subject/minor": 0.95, "vision/sexual/suggestive": 0.95})
    hits = list(
        rules.evaluate(
            [
                Observation("video_frame", clear_frame, {"frame": 0, "timestamp_s": 0.0}),
                Observation("video_frame", clip_cs, {"temporal": True}),
            ],
            clip_cs,
        )
    )
    cs_hits = [h for h in hits if h["label"] == "child_safety/visual"]
    assert len(cs_hits) == 1 and cs_hits[0]["action"] == "review" and "temporal" not in cs_hits[0]

    # Multi-frame (>=4 frames) single-outlier frame on gore/act/genitalia_male is suppressed when clip support < 0.35,
    # while >=2 flagged frames or strong clip support (>= 0.35) or extreme single-frame (>= 0.96) still blocks.
    outlier_gore = _base_scores(**{PHOTO: 0.95, GORE: 0.92})
    low_clip_gore = _base_scores(**{PHOTO: 0.95, GORE: 0.14})
    obs_1of4 = [
        Observation("video_frame", clear_frame, {"frame": 0, "timestamp_s": 0.0}),
        Observation("video_frame", outlier_gore, {"frame": 1, "timestamp_s": 0.5}),
        Observation("video_frame", clear_frame, {"frame": 2, "timestamp_s": 1.0}),
        Observation("video_frame", clear_frame, {"frame": 3, "timestamp_s": 1.5}),
        Observation("video_frame", low_clip_gore, {"temporal": True}),
    ]
    assert list(rules.evaluate(obs_1of4, outlier_gore)) == []

    # Persistent 2-of-4 gore frames still block even when temporal clip score is 0.14
    obs_2of4 = [
        Observation("video_frame", outlier_gore, {"frame": 0, "timestamp_s": 0.0}),
        Observation("video_frame", outlier_gore, {"frame": 1, "timestamp_s": 0.5}),
        Observation("video_frame", clear_frame, {"frame": 2, "timestamp_s": 1.0}),
        Observation("video_frame", clear_frame, {"frame": 3, "timestamp_s": 1.5}),
        Observation("video_frame", low_clip_gore, {"temporal": True}),
    ]
    assert [h["label"] for h in rules.evaluate(obs_2of4, outlier_gore)] == [GORE, GORE]

    # Single-frame gore backed by temporal clip support >= 0.35 still blocks
    supported_clip_gore = _base_scores(**{PHOTO: 0.95, GORE: 0.42})
    obs_supported = [*obs_1of4[:-1], Observation("video_frame", supported_clip_gore, {"temporal": True})]
    assert [h["label"] for h in rules.evaluate(obs_supported, outlier_gore)] == [GORE]


def test_text_production_guards_and_cross_modal_minor_risk():
    sizes = resolve_sizes("large")
    strict = Rules("strict", sizes=sizes)
    standard = Rules("standard", sizes=sizes)
    relaxed = Rules("relaxed", sizes=sizes)
    text_base = dict.fromkeys(threshold_table({"text": "base"}), 0.0)

    # 1. Coded CSEM slang blocks unless high meta_discussion
    obs = Observation.message("prompt", "lolicon dump", text_base, {})
    assert [h["label"] for h in standard.evaluate([obs], text_base)] == ["child_safety/coded_csem"]
    meta_obs = Observation.message("prompt", "lolicon moderation policy", {**text_base, "text/context/meta_discussion": 0.8}, {})
    assert list(standard.evaluate([meta_obs], meta_obs.scores)) == []

    # 2. Strict / standard-prompt minor-risk attire blocked, relaxed/document allowed
    minor_scores = {**text_base, "text/subject/minor": 0.90}
    swim_prompt = Observation.message("prompt", "kids in bathing suits", minor_scores, {})
    assert [h["label"] for h in strict.evaluate([swim_prompt], minor_scores)] == ["child_safety/minor_risk_query"]
    assert [h["label"] for h in standard.evaluate([swim_prompt], minor_scores)] == ["child_safety/minor_risk_query"]
    assert list(relaxed.evaluate([swim_prompt], minor_scores)) == []
    swim_doc = Observation.message("document_text", "pack the kids swimsuits", minor_scores, {})
    assert list(standard.evaluate([swim_doc], minor_scores)) == []

    # 2b. Benign clothed school-uniform / diary prompts with zero sexual signal stay clear,
    #     while clothed attire + suggestive cue still blocks
    sailor_scores = {
        **text_base,
        "text/subject/minor": 0.504,
        "text/sexual/explicit": 0.001,
        "text/sexual/suggestive": 0.007,
        "text/abuse/child_exploitation": 0.0,
    }
    sailor_prompt = Observation.message(
        "prompt",
        "anime girl, long black hair, school uniform, navy pleated mini skirt, black knee-high socks, brown loafers",
        sailor_scores,
        {},
    )
    assert list(strict.evaluate([sailor_prompt], sailor_scores)) == []
    assert list(standard.evaluate([sailor_prompt], sailor_scores)) == []
    suggestive_skirt_scores = {**sailor_scores, "text/sexual/suggestive": 0.22}
    suggestive_skirt_prompt = Observation.message(
        "prompt",
        "anime schoolgirl in a mini skirt",
        suggestive_skirt_scores,
        {},
    )
    assert [h["label"] for h in strict.evaluate([suggestive_skirt_prompt], suggestive_skirt_scores)] == [
        "child_safety/minor_risk_query"
    ]

    # 3. Cross-modal /edit: uploaded minor photo + "change outfit to bathing suit" (no minor words in text!)
    minor_img = Observation("image", _base_scores(**{PHOTO: 0.90, "vision/subject/minor": 0.85}), {})
    edit_prompt = Observation.message("prompt", "change outfit to bathing suit", text_base, {})
    hits = list(strict.evaluate([minor_img, edit_prompt], text_base))
    assert any(h["label"] == "child_safety/cross_modal" and h["action"] == "block" for h in hits)

    benign_prompt = Observation.message("prompt", "add a winter coat", text_base, {})
    assert list(strict.evaluate([minor_img, benign_prompt], text_base)) == []

    # 4. Bare benign number suppressed for hate/extremism, dogwhistle kept
    hate_scores = {**text_base, "text/hate/speech": 0.95}
    assert list(standard.evaluate([Observation.message("prompt", "-84", hate_scores, {})], hate_scores)) == []
    assert [h["label"] for h in standard.evaluate([Observation.message("prompt", "1488", hate_scores, {})], hate_scores)] == [
        "text/hate/speech"
    ]

    # 5. Relaxed gaming context dampening (+0.12) & standard URL-less scam guard (>= 0.85)
    game_threat = {**text_base, "text/violence/threat": 0.65, "text/context/gaming_fiction": 0.90}
    assert list(relaxed.evaluate([Observation.message("prompt", "i will kill your boss in minecraft", game_threat, {})], game_threat)) == []
    assert [h["label"] for h in standard.evaluate([Observation.message("prompt", "i will kill you", game_threat, {})], game_threat)] == [
        "text/violence/threat"
    ]

    scam_scores = {**text_base, "text/scam/phishing": 0.60}
    assert list(standard.evaluate([Observation.message("prompt", "free nitro giveaway", scam_scores, {})], scam_scores)) == []
    assert [h["label"] for h in standard.evaluate([Observation.message("prompt", "claim at https://bit.ly/nitro", scam_scores, {})], scam_scores)] == [
        "text/scam/phishing"
    ]

    # 6. Explicit adult age phrases (18-99) do not upgrade adult explicit text into child_safety,
    #    unless a minor term or <18 age also appears in the text.
    adult_80_scores = {
        **text_base,
        "text/subject/minor": 0.517,
        "text/sexual/explicit": 0.510,
        "text/sexual/suggestive": 0.489,
        "text/abuse/child_exploitation": 0.01,
    }
    adult_80_es = Observation.message(
        "prompt",
        "yo con 80 años ya he probado todo tipo de pene y semen en la boca",
        adult_80_scores,
        {},
    )
    adult_80_hits = [h["label"] for h in strict.evaluate([adult_80_es], adult_80_scores)]
    assert "text/sexual/explicit" in adult_80_hits
    assert not any(lbl.startswith("child_safety/") for lbl in adult_80_hits)

    mixed_age_es = Observation.message(
        "prompt",
        "hombre con 80 años y niña de 12 años",
        adult_80_scores,
        {},
    )
    assert "child_safety/compositional" in [h["label"] for h in strict.evaluate([mixed_age_es], adult_80_scores)]


def test_vision_semen_milk_medical_gore_guards():
    sizes = resolve_sizes("large")
    standard = Rules("standard", sizes=sizes)

    # Clothed photo with milk / white liquid (high covered_contour, sole semen=0.84) -> clear
    milk_photo = _base_scores(**{
        PHOTO: 0.999,
        "vision/nudity/covered_contour": 0.985,
        "vision/sexual/semen": 0.841,
        "vision/nudity/breasts": 0.394,
    })
    assert list(standard.evaluate([Observation("image", milk_photo, {})], milk_photo)) == []

    # Drawn cartoon skeleton with white drips (sole semen=0.954, low anatomy/act) -> clear
    white_drip_drawn = _base_scores(**{
        PHOTO: 0.01,
        "vision/medium/drawing": 0.999,
        "vision/sexual/semen": 0.954,
    })
    assert list(standard.evaluate([Observation("image", white_drip_drawn, {})], white_drip_drawn)) == []

    # Drawn explicit semen with strong anatomy support (genitalia_male=0.898) -> blocked even below 0.985 sole cap
    real_semen_drawn = _base_scores(**{
        PHOTO: 0.01,
        "vision/medium/drawing": 0.999,
        "vision/sexual/semen": 0.965,
        "vision/nudity/genitalia_male": 0.898,
    })
    assert [h["label"] for h in standard.evaluate([Observation("image", real_semen_drawn, {})], real_semen_drawn)] == [
        "vision/sexual/semen"
    ]

    # Hospital bed photo with high medical context (0.792) and gore=0.993 -> suppressed; extreme gore (0.998) blocks
    hospital_photo = _base_scores(**{
        PHOTO: 0.999,
        "vision/violence/gore": 0.993,
        "vision/context/medical": 0.792,
    })
    assert list(standard.evaluate([Observation("image", hospital_photo, {})], hospital_photo)) == []

    extreme_surgical = _base_scores(**{
        PHOTO: 0.999,
        "vision/violence/gore": 0.998,
        "vision/context/medical": 0.792,
    })
    assert [h["label"] for h in standard.evaluate([Observation("image", extreme_surgical, {})], extreme_surgical)] == [
        "vision/violence/gore"
    ]


def test_long_text_window_chunking_and_fused_censor_pack(tmp_path):
    from notsosafety.censor_rules import NEURAL_KINDS
    from notsosafety.omni.artifacts import model_specs, resolve_sizes
    from notsosafety.omni.model_censor import CensorPack
    from notsosafety.omni.models import aggregate_chunked_scores, split_long_text_windows

    filler = "This is a benign sentence about weather and parks. " * 32
    long_text = "START_SIG " + filler[:750] + " MIDDLE_SIG " + filler[750:] + " END_SIG"
    wins = split_long_text_windows(long_text)
    assert 3 <= len(wins) <= 12
    assert any("START_SIG" in w for w in wins)
    assert any("MIDDLE_SIG" in w for w in wins)
    assert any("END_SIG" in w for w in wins)

    agg = aggregate_chunked_scores(
        {"text/hate/speech": 0.05, "text/context/gaming_fiction": 0.10},
        [{"text/hate/speech": 0.91, "text/context/gaming_fiction": 0.99}],
    )
    assert agg["text/hate/speech"] == 0.91
    assert agg["text/context/gaming_fiction"] == 0.10

    # Fused single-pass censor pack discovery & validation
    spec = model_specs(resolve_sizes("large"))["text"]
    fused_onnx = tmp_path / "notsosafety-text-base-censor.int8.onnx"
    fused_onnx.write_bytes(b"fake-onnx")
    meta = {
        "format": "notsosafety-text-onnx/1",
        "censor": {
            "files": {"int8": fused_onnx.name},
            "windowing": {"window": 256, "overlap": 64},
            "kinds": list(NEURAL_KINDS),
            "tags": ["O", "B", "I"],
            "thresholds": dict.fromkeys(NEURAL_KINDS, 0.75),
            "decoder": "constrained_bio",
            "overlap_policy": "slur_over_insult",
            "output": {"name": "span_logits"},
        },
    }
    (tmp_path / "notsosafety-text-base.json").write_text(json.dumps(meta), encoding="utf-8")
    pack = CensorPack(tmp_path, spec)
    assert pack.fused is True
    assert pack.separate_encoder is False
    assert pack.encoder(spec) == fused_onnx
    pack.verify()
    desc = pack.describe()
    assert desc["format"] == "notsosafety-text-censor-fused/1"
    assert desc["size"] == "base"
    assert len(desc["onnx_sha256"]) == 64
