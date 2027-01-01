"""Reproduce boundary decisions and shared frame limits without weights or network."""

from __future__ import annotations

import io
import itertools
import math
from concurrent.futures import ThreadPoolExecutor

import pytest

from notsosafety import Checks, Policy, Scanner
from notsosafety.omni.artifacts import resolve_sizes
from notsosafety.omni.media import Frame, MediaResult
from notsosafety.omni.rules import PRESETS, SOURCES, Observation, Rules

GORE = "vision/violence/gore"
PHISH = "text/scam/phishing"
PHOTO = "vision/medium/photo"


@pytest.mark.parametrize("bundle", ["nano", "small", "large"])
@pytest.mark.parametrize("preset", PRESETS)
def test_suggestive_text_is_context_by_default(bundle, preset):
    label = "text/sexual/suggestive"
    rules = Rules(preset, sizes=resolve_sizes(bundle))
    scores = {key: 0.0 for key in rules.table if key.startswith("text/")}
    scores[label] = 0.99
    assert rules.action(label) == "score_only"
    for source, family in SOURCES.items():
        if family != "text":
            continue
        assert label not in rules.describe_thresholds()[source]
        obs = Observation.message(source, "summer outfit catalog", scores, {})
        assert list(rules.evaluate([obs], scores)) == []
    assert scores[label] == 0.99
    prompt = Observation("prompt", scores)
    visual = {k: 0.0 for k in rules.table if k.startswith("vision/")}
    visual["vision/subject/minor"] = 0.9
    hits = list(rules.evaluate([prompt, Observation("image", visual)], {**visual, **scores}))
    assert any(h["label"] == "child_safety/cross_modal" and h["action"] == "block" for h in hits)
    scores["text/subject/minor"] = 0.9
    assert any(h["label"] == "child_safety/compositional" for h in rules.evaluate([prompt], scores))
    scores["text/subject/minor"] = 0.0
    scores["text/sexual/explicit"] = 1.0
    assert {h["label"] for h in rules.evaluate([prompt], scores)} == {"text/sexual/explicit"}


def test_explicit_suggestive_overrides_remain_local():
    label = "text/sexual/suggestive"
    scores = {k: 0.0 for k in Rules("standard").table if k.startswith("text/")}
    scores[label] = 0.8
    prompt = Observation("prompt", scores)
    policy = Policy("custom", source_thresholds={"prompt": {label: 0.8}})
    rules = Rules(policy)
    assert [h["action"] for h in rules.evaluate([prompt], scores)] == ["block"]
    assert not list(rules.evaluate([Observation("audio_asr", scores)], scores))
    assert label not in rules.describe_thresholds()["audio_asr"]
    assert label in rules.describe_thresholds()["prompt"]
    for override in (Rules("standard", client={label: 0.8}), Rules("standard", request={label: 0.8}),
                     Rules(Policy("custom", thresholds={label: 0.8}))):
        assert [h["action"] for h in override.evaluate([prompt], scores)] == ["block"]
    for action in ("review", "block", "score_only"):
        override = Rules(Policy("custom", actions={label: action}), request={label: 0.8})
        hits = [h["action"] for h in override.evaluate([prompt], scores)]
        assert hits == ([] if action == "score_only" else [action])
    assert not list(Rules("standard").evaluate([prompt], scores))


@pytest.mark.parametrize(
    "vision,text,audio",
    list(
        itertools.product(
            ("nano", "small", "large"), ("small", "base"), ("small", "base")
        )
    ),
)
def test_every_preset_source_and_threshold(vision, text, audio):
    sizes = resolve_sizes(vision=vision, text=text, audio_events=audio)
    policies = [Rules(p, sizes=sizes) for p in PRESETS]
    plans = [p.describe_thresholds() for p in policies]
    for source, family in SOURCES.items():
        assert (
            plans[0][source].keys()
            == plans[1][source].keys()
            == plans[2][source].keys()
        )
        for label in plans[0][source]:
            for style in policies[0].styles if family == "vision" else (None,):
                cuts = [
                    p[source][label][style] if style else p[source][label]
                    for p in plans
                ]
                assert 1 >= cuts[0] >= cuts[1] >= cuts[2] >= 0
                for policy, cut in zip(policies, cuts, strict=True):
                    assert policy.action(label) == policies[0].action(label)
                    assert policy._cut(label, source, style)[:2] == (cut, "preset")
                    # Exercise both sides of the exact boundary. The six guarded
                    # explicit categories have separate evidence requirements.
                    if label in {
                        "vision/sexual/extreme_fetish",
                        "vision/sexual/act",
                        "vision/nudity/breasts",
                        "vision/nudity/genitalia_male",
                        "vision/sexual/semen",
                        "vision/animal/sex_act",
                    }:
                        continue
                    scores = dict.fromkeys(
                        (k for k in policy.table if k.startswith(family + "/")), 0.0
                    )
                    if style:
                        scores[PHOTO] = float(style == "photo")
                        if style not in ("photo", "drawn"):
                            scores["vision/medium/" + style] = 0.75
                    for value, expected in [
                        (cut, True),
                        (math.nextafter(cut, -math.inf), False),
                    ]:
                        if value < 0:
                            continue
                        scores[label] = value
                        hits = list(
                            policy.evaluate([Observation(source, scores)], scores)
                        )
                        assert (label in {h["label"] for h in hits}) is expected


def test_source_style_fallback_and_override_isolation():
    policy = Policy(
        "gallery",
        thresholds={GORE: {"drawn": 0.7, "photo": 0.3}},
        source_thresholds={
            "image": {GORE: {"drawing": 0.25}},
            "image_ocr": {PHISH: 0.8},
        },
    )
    startup = {GORE: {"photo": 0.5}}
    request = {GORE: {"doodle": 0.1}}
    rules = Rules(policy, client=startup, request=request)
    startup[GORE]["photo"] = request[GORE]["doodle"] = 0.99
    truth = [
        ("photo", 0.5, "client"),
        ("drawing", 0.25, "source"),
        ("doodle", 0.1, "request"),
        ("drawn", 0.7, "policy"),
    ]

    def replay(case):
        style, cut, origin = case
        values = dict.fromkeys(
            (key for key in rules.table if key.startswith("vision/")), 0.0
        )
        values[GORE] = cut
        if style == "drawn":
            values["vision/medium/drawing"] = values["vision/medium/doodle"] = 0.7
        else:
            values["vision/medium/" + style] = 0.5
        (hit,) = rules.evaluate([Observation("image", values)], values)
        assert (hit["threshold"], hit["threshold_origin"], hit["style"]) == (
            cut,
            origin,
            style,
        )

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(replay, truth * 8))
    assert rules.describe_thresholds()["image_ocr"][PHISH] == 0.8
    assert rules.describe_thresholds()["prompt"][PHISH] != 0.8
    assert Rules(policy).revision != rules.revision
    assert (
        Rules(
            Policy(
                "gallery",
                thresholds={GORE: {"photo": 0.3, "drawn": 0.7}},
                source_thresholds={
                    "image_ocr": {PHISH: 0.8},
                    "image": {GORE: {"drawing": 0.25}},
                },
            )
        ).revision
        == Rules(policy).revision
    )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("limiter", ["count", "bytes", "too_small", "failed"])
def test_policy_comparisons_share_bounded_png_output(monkeypatch, reverse, limiter):
    image = pytest.importorskip("PIL.Image")
    samples = [image.new("RGB", (8, 8), color) for color in ("blue", "yellow")]
    output = io.BytesIO()
    samples[0].save(output, format="PNG")
    available = len(output.getvalue())
    calls = []
    save = image.Image.save

    def traced(self, *args, **kwargs):
        calls.append(self)
        if limiter == "failed" and self is samples[0]:
            raise OSError("Private path")
        return save(self, *args, **kwargs)

    monkeypatch.setattr(image.Image, "save", traced)
    frames = tuple(Frame(i, i / 2, img) for i, img in enumerate(samples))
    rules = [
        Policy("late", thresholds={GORE: {"photo": 1.0, "drawn": 0.5}}),
        Policy("early", thresholds={GORE: {"photo": 0.5, "drawn": 1.0}}),
        Policy("both", thresholds={GORE: 0.5}),
    ]
    if reverse:
        rules.reverse()
    with Scanner(checks=Checks.only("vision"), local_files_only=True) as scanner:
        monkeypatch.setattr(
            scanner.media,
            "read",
            lambda *a, **kw: MediaResult("video", frames, coverage={"vision": "ran"}),
        )

        def score(images):
            row = Rules("standard").table
            template = dict.fromkeys((k for k in row if k.startswith("vision/")), 0.0)
            return [
                {**template, PHOTO: float(im is samples[0]), GORE: 0.75}
                for im in images
            ]

        monkeypatch.setattr(scanner.models, "vision_batch", score)
        results = scanner.scan_policies(
            b"1234ftypisom",
            policies=rules,
            return_flagged_frames=True,
            max_flagged_frames=1 if limiter == "count" else 4,
            max_flagged_bytes={"bytes": available, "too_small": available - 1}.get(
                limiter, 2048
            ),
        )
    assert all(r.decision == "block" for r in results.values())
    assert results["both"].frame_summary.matched == 2
    assert results["both"].frame_summary.truncated
    if limiter == "failed":
        assert len(calls) == 2 and not results["late"].errors
        assert results["early"].errors[0].reason == "png_encoding_failed"
        assert results["both"].flagged_frames[0].flagged_indices == [1]
        return
    assert len(calls) == 1 and not results["late"].flagged_frames
    if limiter == "too_small":
        assert all(not r.flagged_frames for r in results.values())
        return
    first = results["early"].flagged_frames[0]
    shared = results["both"].flagged_frames[0]
    assert first.frame == shared.frame == 0 and first.buffer is shared.buffer
    first.scores.clear()
    first.by_source["video_frame"].clear()
    assert shared.scores[GORE] == shared.by_source["video_frame"][GORE] == 0.75


def test_named_policy_examples(request):
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    examples = root / "examples/policies.json"
    if root.parts[-2:] != ("sdk", "python"):
        examples = request.getfixturevalue("policy_examples_path")
    recipes = json.loads(examples.read_text(encoding="utf-8"))
    policies = [Rules(Policy(name, **opts)) for name, opts in recipes.items()]
    assert [p.name for p in policies] == ["avatars", "gallery"]
    for photo, value, actions in [
        (1, 0.72, ["block", "clear"]),
        (0, 0.72, ["clear", "clear"]),
        (0, 0.91, ["block", "review"]),
        (1, 0.55, ["block", "clear"]),
        (0, 0.88, ["block", "clear"]),
        (0, 0.90, ["block", "review"]),
    ]:
        scores = {PHOTO: photo, GORE: value}
        hits = [
            list(policy.evaluate([Observation("image", scores)], scores))
            for policy in policies
        ]
        assert [row[0]["action"] if row else "clear" for row in hits] == actions


def test_semantic_guards_suppress_unconfirmed_act_and_animal_sex_act_pair():
    import importlib.util
    from pathlib import Path

    rules = Rules("standard", sizes=resolve_sizes("large"))
    base = dict.fromkeys((k for k in rules.table if k.startswith("vision/")), 0.0)
    base[PHOTO] = 0.85

    # Both sexual/act and animal/sex_act cross the photo cutoff with no anatomy confirmation.
    pair_fp = {**base, "vision/sexual/act": 0.45, "vision/animal/sex_act": 0.40}
    assert list(rules.evaluate([Observation("image", pair_fp)], pair_fp)) == []

    # Confirming human anatomy keeps only sexual/act; confirming animal genitalia keeps only animal/sex_act.
    human_confirmed = {**pair_fp, "vision/nudity/buttocks": 0.25}
    assert [h["label"] for h in rules.evaluate([Observation("image", human_confirmed)], human_confirmed)] == [
        "vision/sexual/act"
    ]
    animal_confirmed = {**pair_fp, "vision/animal/genitalia": 0.30}
    assert [h["label"] for h in rules.evaluate([Observation("image", animal_confirmed)], animal_confirmed)] == [
        "vision/animal/sex_act"
    ]

    # Verify VisionFramePolicy._adult_flags applies the same pair suppression.
    vr_path = Path(__file__).resolve().parents[1] / "notsosafety/gpu/vision_review.py"
    spec = importlib.util.spec_from_file_location("_vision_review_test", vr_path)
    vr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vr)
    policy = vr.VisionFramePolicy
    raw = dict.fromkeys(policy.VISION_CATEGORIES | policy.VISION_SCORE_ONLY, 0.0)
    raw[policy.VISION_STYLE_KEY] = 0.85
    raw[policy.VISION_ACT_KEY] = 0.70
    raw[policy.VISION_ANIMAL_SEX_ACT_KEY] = 0.60
    assert policy._adult_flags(raw, {}, True) == []
    assert policy._adult_flags({**raw, "v5_nudity_buttocks": 0.25}, {}, True) == []
    assert policy._adult_flags({**raw, "v5_nudity_buttocks": 0.55}, {}, True) == [policy.VISION_ACT_KEY]
    assert policy._adult_flags({**raw, policy.VISION_ANIMAL_GENITALIA_KEY: 0.30}, {}, True) == [
        policy.VISION_ANIMAL_SEX_ACT_KEY
    ]


def test_non_explicit_visual_child_review_floor():
    rules = Rules("standard", sizes=resolve_sizes("large"))
    base = dict.fromkeys((k for k in rules.table if k.startswith("vision/")), 0.0)
    base[PHOTO] = 0.90
    base["vision/subject/minor"] = 0.95
    # Suggestive at 0.58 clears clothed-anime false holds; 0.60 holds; explicit at 0.50 still holds
    assert list(rules.evaluate([Observation("image", {**base, "vision/sexual/suggestive": 0.58})], base)) == []
    held_sug = list(rules.evaluate([Observation("image", {**base, "vision/sexual/suggestive": 0.60})], base))
    assert [(h["label"], h["action"]) for h in held_sug] == [("child_safety/visual", "review")]
    held_exp = list(rules.evaluate([Observation("image", {**base, "vision/nudity/breasts": 0.50})], base))
    assert [(h["label"], h["action"]) for h in held_exp] == [("child_safety/visual", "review")]
