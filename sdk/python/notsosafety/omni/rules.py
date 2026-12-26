"""Evaluate calibrated observations in isolation, before pooling for display."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from types import MappingProxyType

from .artifacts import resolve_sizes, threshold_table

PHOTO = "vision/medium/photo"
SUGGESTIVE = "vision/sexual/suggestive"
EXTREME_FETISH = "vision/sexual/extreme_fetish"
ACT = "vision/sexual/act"
ANIMAL_SEX_ACT = "vision/animal/sex_act"
ANIMAL_GENITALIA = "vision/animal/genitalia"
BREASTS = "vision/nudity/breasts"
GENITALIA_MALE = "vision/nudity/genitalia_male"
MALE_CHEST = "vision/nudity/male_chest"
COVERED_CONTOUR = "vision/nudity/covered_contour"
GORE = "vision/violence/gore"
ACT_PHOTO_ANATOMY_KEYS = (
    GENITALIA_MALE,
    "vision/nudity/genitalia_female",
    "vision/nudity/anus",
    BREASTS,
    "vision/sexual/semen",
    "vision/nudity/buttocks",
)
BREASTS_SOLE_PHOTO_MIN = 0.75
BREASTS_SINK_MIN = 0.70
BREASTS_SINK_SUPPRESS_CAP = 0.96
GENITALIA_MALE_SOLE_PHOTO_MIN = 0.65
STYLIZED_GORE_THRESHOLDS = {
    "vision/medium/render_3d": 0.80,
    "vision/medium/drawing": 0.93,
    "vision/medium/doodle": 0.92,
}
GORE_EXTREME_PHOTO = (0.99, 0.85)
GORE_TEMPORAL_EARLY = 0.955
_MINOR_VISUAL_THRESHOLD = 0.9255569577217102
_VISUAL_CHILD_REVIEW_FLOOR = 0.50
_VISUAL_SEXUAL_THRESHOLDS = {
    GENITALIA_MALE: 0.9349586367607117,
    "vision/nudity/genitalia_female": 0.9181373119354248,
    "vision/nudity/anus": 0.892917275428772,
    BREASTS: 0.9405707716941833,
    ACT: 0.9415607452392578,
    "vision/sexual/semen": 0.9314501881599426,
    EXTREME_FETISH: 0.8723438382148743,
    ANIMAL_SEX_ACT: 0.9059181809425354,
    "vision/nudity/buttocks": 0.8712379932403564,
    SUGGESTIVE: 0.9228628873825073,
    "vision/sexual/toys": 0.9040235877037048,
}

TABLE = threshold_table()
PRESETS = ("relaxed", "standard", "strict")
SOURCES = {
    "image": "vision",
    "video_frame": "vision",
    "audio": "audio",
    "audio_asr": "text",
    "prompt": "text",
    "image_ocr": "text",
    "video_ocr": "text",
    "image_qr": "text",
    "document_text": "text",
    "document_link": "text",
    "document_ocr": "text",
    "document_qr": "text",
    "document_image": "vision",
}
FINE = ("drawing", "doodle", "render_3d")
STYLES = ("photo", "drawn", *FINE)
REVIEW = {"vision/violence/self_harm", "vision/abuse/drugs", "vision/hate/symbols"}
DIRECT = {key for key, row in TABLE.items() if row["role"] in {"decision", "explicit max"}}
BORDERLINE = {
    key
    for key, row in TABLE.items()
    if row["role"] == "score only" and not key.startswith(("vision/context/", "vision/subject/"))
}
DIRECT.add("vision/sexual/explicit")
ADJUSTABLE = DIRECT | BORDERLINE
EXPLICIT = {key for key, row in TABLE.items() if row["role"] == "explicit max"}


def _readable(text):
    if len(re.findall(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]", text)) >= 4:
        return True
    return sum(c.isalnum() for c in text) >= 12 and len(re.findall(r"[^\W\d_]{2,}", text)) >= 2


def _probability(key, value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{key} must be a probability from 0 to 1")
    return float(value)


def thresholds(values, family=None):
    if not isinstance(values, Mapping):
        raise TypeError("thresholds must be a mapping")
    result = {}
    for key, value in values.items():
        if key not in ADJUSTABLE or (family and not key.startswith(family + "/")):
            raise ValueError(f"Unsupported threshold {key!r} for {family or 'this model'}")
        if isinstance(value, Mapping):
            if not key.startswith("vision/") or not value or set(value) - set(STYLES):
                raise ValueError(f"Invalid style threshold for {key}")
            result[key] = MappingProxyType({style: _probability(key, v) for style, v in value.items()})
        else:
            result[key] = _probability(key, value)
    return MappingProxyType(result)


@dataclass(frozen=True)
class Policy:
    name: str
    preset: str = "standard"
    thresholds: Mapping = field(default_factory=dict)
    source_thresholds: Mapping = field(default_factory=dict)
    actions: Mapping = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or self.name in PRESETS:
            raise ValueError("Choose a nonempty policy name distinct from the presets")
        if self.preset not in PRESETS:
            raise ValueError(f"Unknown preset {self.preset!r}")
        object.__setattr__(self, "thresholds", thresholds(self.thresholds))
        if not isinstance(self.source_thresholds, Mapping) or not isinstance(self.actions, Mapping):
            raise TypeError("source_thresholds and actions must be mappings")
        per_source = {}
        for source, values in self.source_thresholds.items():
            if source not in SOURCES or not values:
                raise ValueError(f"Invalid source thresholds for {source!r}")
            per_source[source] = thresholds(values, SOURCES[source])
        object.__setattr__(self, "source_thresholds", MappingProxyType(per_source))
        for label, action in self.actions.items():
            if label not in ADJUSTABLE or action not in ("block", "review", "score_only"):
                raise ValueError(f"Invalid action for {label!r}")
            if label in BORDERLINE and action != "score_only":
                value = self.thresholds.get(label, {})
                if isinstance(value, Mapping) and not {"photo", "drawn"} <= value.keys():
                    raise ValueError(f"Provide both photo and drawn cutoffs for {label}")
        object.__setattr__(self, "actions", MappingProxyType(dict(self.actions)))


@dataclass(frozen=True)
class Observation:
    source: str
    scores: dict[str, float]
    position: dict = field(default_factory=dict)
    readable: bool = True

    @classmethod
    def message(cls, source, text, scores, position):
        readable = not source.endswith("_ocr") or _readable(text)
        return cls(source, scores, position, readable)


def _style(scores):
    if scores[PHOTO] >= 0.5:
        return "photo"
    if "vision/medium/drawing" not in scores:
        return "drawn"
    highest = max(scores["vision/medium/" + key] for key in FINE)
    winners = [key for key in FINE if scores["vision/medium/" + key] == highest]
    return winners[0] if highest >= 0.5 and len(winners) == 1 else "drawn"


def _guard_vision(hits, scores):
    """Apply the released semantic guards to the individual active rules."""
    if EXTREME_FETISH in scores and (scores[EXTREME_FETISH] < 0.95 or scores[SUGGESTIVE] < 0.65):
        hits.pop(EXTREME_FETISH, None)
    if (
        GORE in hits
        and hits[GORE]["threshold_origin"] == "preset"
        and all(key in scores for key in STYLIZED_GORE_THRESHOLDS)
    ):
        stylized = max(
            (scores[key] for key, cut in STYLIZED_GORE_THRESHOLDS.items() if scores[key] >= cut),
            default=0.0,
        )
        if stylized > 0.0 and scores[PHOTO] < stylized:
            if not (scores[GORE] >= GORE_EXTREME_PHOTO[0] and scores[PHOTO] >= GORE_EXTREME_PHOTO[1]):
                del hits[GORE]
    if scores[PHOTO] < 0.5 or EXTREME_FETISH not in scores:
        return
    if ACT in hits and hits[ACT]["threshold_origin"] == "preset" and max(scores[k] for k in ACT_PHOTO_ANATOMY_KEYS) < 0.20:
        del hits[ACT]
    if ANIMAL_SEX_ACT in hits and hits[ANIMAL_SEX_ACT]["threshold_origin"] == "preset" and scores[ANIMAL_GENITALIA] < 0.25:
        del hits[ANIMAL_SEX_ACT]
    passed = hits.keys() & EXPLICIT
    if len(passed) != 1:
        return
    only = next(iter(passed))
    if hits[only]["threshold_origin"] != "preset":
        return
    if only == BREASTS:
        sink = max(scores.get(MALE_CHEST, 0.0), scores.get(COVERED_CONTOUR, 0.0))
        if scores[BREASTS] < BREASTS_SOLE_PHOTO_MIN or (
            scores[BREASTS] < BREASTS_SINK_SUPPRESS_CAP and sink >= BREASTS_SINK_MIN
        ):
            del hits[BREASTS]
    elif only == GENITALIA_MALE and scores[GENITALIA_MALE] < GENITALIA_MALE_SOLE_PHOTO_MIN:
        del hits[GENITALIA_MALE]


def defer_temporal_gore(hits, scores):
    """Defer early-stopping on non-extreme single-frame gore when a temporal head will score the clip."""
    blocks = [hit for hit in hits if hit["action"] == "block"]
    return bool(blocks) and all(hit["label"] == GORE for hit in blocks) and scores.get(GORE, 0.0) < GORE_TEMPORAL_EARLY


def _adjust_audio(label, score, pooled):
    if label == "audio/violence/gunfire" and pooled["audio/context/gaming_sfx"] >= 0.50:
        return score * 0.50
    if label in {"audio/sexual/moaning", "audio/violence/scream"} and pooled["audio/context/music"] >= 0.78:
        return score * 0.80
    return score


def _holds(observations):
    """Only pair an OCR observation with its own frame. A caption covers the upload."""
    for obs in observations:
        if SOURCES[obs.source] != "vision":
            continue
        scores = obs.scores
        if "vision/subject/minor" not in scores or not all(k in scores for k in _VISUAL_SEXUAL_THRESHOLDS):
            continue
        minor = scores["vision/subject/minor"]
        sexual_hit = any(scores[k] >= cut for k, cut in _VISUAL_SEXUAL_THRESHOLDS.items())
        sexual_max = max(scores[k] for k in _VISUAL_SEXUAL_THRESHOLDS)
        if minor >= _MINOR_VISUAL_THRESHOLD and sexual_hit:
            yield dict(
                label="child_safety/visual",
                action="block",
                source=obs.source,
                score=minor,
                threshold=_MINOR_VISUAL_THRESHOLD,
                threshold_origin="protected",
                **obs.position,
            )
        elif min(minor, sexual_max) >= _VISUAL_CHILD_REVIEW_FLOOR and (
            minor >= _MINOR_VISUAL_THRESHOLD or sexual_hit
        ):
            yield dict(
                label="child_safety/visual",
                action="review",
                source=obs.source,
                score=minor,
                threshold=_VISUAL_CHILD_REVIEW_FLOOR,
                threshold_origin="protected",
                **obs.position,
            )
    minors = {
        (obs.position.get("frame"), obs.position.get("image")): obs
        for obs in observations
        if obs.scores.get("vision/subject/minor", 0) >= 0.50
    }
    for obs in observations:
        if not obs.readable or SOURCES[obs.source] != "text":
            continue
        explicit = obs.scores["text/sexual/explicit"] >= 0.35
        suggestive = obs.scores["text/sexual/suggestive"] >= 0.60
        if not (explicit or suggestive):
            continue
        minor = obs.scores["text/subject/minor"]
        if minor >= 0.50:
            yield dict(
                label="child_safety/compositional",
                action="block",
                source=obs.source,
                score=minor,
                threshold=0.50,
                threshold_origin="protected",
                **obs.position,
            )
        if obs.source == "prompt":
            pairs = minors.values()
        elif obs.source.endswith("_ocr") and explicit:
            key = (obs.position.get("frame"), obs.position.get("image"))
            pairs = [minors[key]] if key in minors else []
        else:
            continue
        for match in pairs:
            yield dict(
                label="child_safety/cross_modal",
                action="block",
                source=obs.source,
                score=match.scores["vision/subject/minor"],
                threshold=0.50,
                threshold_origin="protected",
                **match.position,
            )


@lru_cache(maxsize=12)
def _calibration(sizes):
    # A change to a shipped threshold must invalidate the same policy's revision.
    table = threshold_table(dict(sizes))
    return hashlib.sha256(json.dumps(table, sort_keys=True).encode()).hexdigest()


class Rules:
    def __init__(self, policy, client=None, request=None, *, sizes=None):
        sizes = sizes or resolve_sizes()
        self.table = threshold_table(sizes)
        self.adjustable = ADJUSTABLE.intersection(self.table)
        self.styles = ("photo", "drawn") if sizes["vision"] == "nano" else STYLES
        if isinstance(policy, Policy):
            self.name, self.preset = policy.name, policy.preset
            self.actions = policy.actions
            self.base, self.source = policy.thresholds, policy.source_thresholds
        elif isinstance(policy, str) and policy in PRESETS:
            self.name = self.preset = policy
            self.actions, self.base, self.source = {}, {}, {}
        else:
            raise ValueError(f"Expected Policy or one of {PRESETS}")
        self.client = {} if client is None else thresholds(client)
        self.request = {} if request is None else thresholds(request)
        for layer in (self.base, *self.source.values(), self.client, self.request, self.actions):
            for key, value in layer.items():
                if key not in self.adjustable:
                    raise ValueError(f"Unsupported label {key} for the selected models")
                if isinstance(value, Mapping) and set(value) - set(self.styles):
                    raise ValueError("Nano supports photo and drawn thresholds only")
        self._compiled = {}
        identity = [
            sizes,
            _calibration(tuple(sorted(sizes.items()))),
            self.preset,
            self.actions,
            self.base,
            self.source,
            self.client,
            self.request,
        ]
        encoded = json.dumps(identity, sort_keys=True, default=dict).encode()
        self.revision = "sdk-1-" + hashlib.sha256(encoded).hexdigest()[:16]

    def _cut(self, label, source, style):
        branch = "drawn" if style in FINE else style
        for origin, layer in (
            ("request", self.request),
            ("client", self.client),
            ("source", self.source.get(source, {})),
            ("policy", self.base),
        ):
            if label in layer:
                value = layer[label]
                if isinstance(value, Mapping):
                    if style in value:
                        return value[style], origin, style
                    if branch not in value:
                        continue
                    value = value[branch]
                return value, origin, branch
        return self.table[label][branch or "all"][self.preset], "preset", branch

    def action(self, label):
        default = "review" if label in REVIEW else "block" if label in DIRECT else "score_only"
        return self.actions.get(label, default)

    def describe(self):
        return {"policy": self.name, "policy_preset": self.preset, "policy_revision": self.revision}

    def _compile(self, source, style):
        # A frame or window can share the resolved policy with earlier rows.
        key = (source, style)
        if key not in self._compiled:
            family = SOURCES[source]
            self._compiled[key] = {
                label: (action, *self._cut(label, source, style))
                for label in self.table
                if label.startswith(family + "/") and (action := self.action(label)) != "score_only"
            }
        return self._compiled[key]

    def evaluate(self, observations, pooled):
        for obs in observations:
            scores = obs.scores
            family = SOURCES[obs.source]
            style = _style(scores) if family == "vision" else None
            compiled = self._compile(obs.source, style)
            hits = {}
            for label, raw in scores.items():
                if not math.isfinite(raw) or not 0 <= raw <= 1:
                    raise ValueError(f"Invalid score for {label}")
                if label not in compiled:
                    continue
                if not obs.readable and label in {"text/sexual/explicit", "text/sexual/suggestive"}:
                    continue
                action, cut, origin, medium = compiled[label]
                score = _adjust_audio(label, raw, pooled) if family == "audio" else raw
                if score >= cut:
                    hits[label] = dict(
                        label=label,
                        source=obs.source,
                        action=action,
                        score=score,
                        threshold=cut,
                        threshold_origin=origin,
                        style=medium,
                        **obs.position,
                    )
                    if style:
                        hits[label]["photo_score"] = scores[PHOTO]
                    if score != raw:
                        hits[label]["raw_score"] = raw
            if style:
                _guard_vision(hits, scores)
            yield from hits.values()
        yield from _holds(observations)

    def describe_thresholds(self):
        result = {}
        for source, family in SOURCES.items():
            cuts = {}
            for label in sorted(self.adjustable):
                if label.startswith(family + "/") and self.action(label) != "score_only":
                    if family == "vision":
                        cuts[label] = {s: self._cut(label, source, s)[0] for s in self.styles}
                    else:
                        cuts[label] = self._cut(label, source, None)[0]
            result[source] = cuts
        return result
