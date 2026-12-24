"""NotSoSafety frame decisions and the pinned v1 baseline for reviewer validation.

The pinned s1-v5.1 evaluation report
(SHA256 1a0138daad67832fd386b2f940e8df18ce06ee36a49bf3d65dd9736be6e78a82)
provides thresholds_at_1pct_fpr for individual labels. That calibration does
not extend to these combined rules or to historical human reviews. The minor
score estimates presence only. Both sources of evidence must be present on the same frame.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping


# Keep v1 evidence comparable to historical reviews. Separate the live series
# at the enforcement cutover so old hybrid decisions never enter its totals.
VISION_LIVE_VERSION = 'nss-v1'
VISION_REVIEW_VERSION = 'v1'
VISION_REVIEW_LABELS = ('gore', 'child_safety')
Comparison = dict[str, tuple[str, str]]  # label -> (current, candidate)

# NotSoSafety labels.py combines subject/minor with explicit sexual labels,
# buttocks, suggestive or toys. Male chest, covered contour and animal
# genitalia are deliberately excluded. All scores must refer to one frame.
_MINOR_THRESHOLD = 0.9139925241470337
_SEXUAL_THRESHOLDS = {
    'nudity_v5_genitalia_male': 0.932799220085144,
    'nudity_v5_genitalia_female': 0.914936363697052,
    'nudity_v5_anus': 0.8960643410682678,
    'nudity_v5_breasts': 0.9404259324073792,
    'nudity_v5_act': 0.9378308057785034,
    'nudity_v5_semen': 0.9300729036331177,
    'v5_sexual_extreme_fetish': 0.8780930638313293,
    'nudity_v5_animal_sex_act': 0.9075949192047119,
    'v5_nudity_buttocks': 0.8708615303039551,
    'v5_sexual_suggestive': 0.9253961443901062,
    'v5_sexual_toys': 0.9045904874801636,
}
_GORE_THRESHOLD = 0.8541939854621887

# Hold ambiguous co-occurrences for people. At least one signal must
# reach its calibrated cutoff. Age or sexual content alone never suffices.
_REVIEW_FLOOR = 0.5
_GORE_SCREEN_THRESHOLD = 0.50
_PHOTO_MAX = 0.20
_STYLIZED_THRESHOLDS = {
    'v5_medium_render_3d': 0.80,
    'v5_medium_drawing': 0.93,
    'v5_medium_doodle': 0.92,
}


def _score(scores: Mapping[str, float], key: str) -> float | None:
    value = scores.get(key)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1:
        return value
    return None


def _any_pass(scores: Mapping[str, float], thresholds: Mapping[str, float]) -> bool | None:
    """One positive suffices, but a negative requires every relevant score."""
    missing = False
    for key, threshold in thresholds.items():
        score = _score(scores, key)
        if score is None:
            missing = True
        elif score >= threshold:
            return True
    return None if missing else False


def _child_candidate(scores: Mapping[str, float]) -> str:
    minor = _score(scores, 'v5_subject_minor')
    if minor is None:
        return 'unavailable'
    if minor < _MINOR_THRESHOLD:
        return 'clear'
    sexual = _any_pass(scores, _SEXUAL_THRESHOLDS)
    if sexual is None:
        return 'unavailable'
    return 'hit' if sexual else 'clear'


def _gore_screen(scores: Mapping[str, float], threshold: float) -> bool | None:
    gore = _score(scores, 'v5_violence_gore')
    if gore is None:
        return None
    if gore < threshold:
        return False
    photo = _score(scores, 'v5_medium_photo')
    if photo is None:
        return None
    if photo >= _PHOTO_MAX:
        return True
    stylized = _any_pass(scores, _STYLIZED_THRESHOLDS)
    return None if stylized is None else not stylized


def media_policy() -> dict:
    """All decision parameters needed to invalidate old media cache entries."""
    return {
        'policy': VISION_LIVE_VERSION, 'minor': _MINOR_THRESHOLD, 'sexual': _SEXUAL_THRESHOLDS,
        'review_floor': _REVIEW_FLOOR, 'gore': _GORE_THRESHOLD, 'photo_max': _PHOTO_MAX,
        'stylized': _STYLIZED_THRESHOLDS,
    }


def media_decisions(scores: Mapping[str, float], thresholds: Mapping[str, float]) -> Comparison:
    """Apply the policy to validated, unrounded scores for one frame."""
    child = _child_candidate(scores)
    gore = _gore_screen(scores, _GORE_THRESHOLD)
    if child == 'unavailable' or gore is None:
        raise ValueError('Incomplete vision scores')
    minor = scores['v5_subject_minor']
    sexual = max(scores[k] for k in _SEXUAL_THRESHOLDS)
    if 'child_safety' in thresholds:
        # Custom diagnostic scans set a common floor for both signals.
        decision = 'flagged' if min(minor, sexual) >= thresholds['child_safety'] else 'clear'
    elif child == 'hit':
        decision = 'flagged'
    elif min(minor, sexual) >= _REVIEW_FLOOR and (
        minor >= _MINOR_THRESHOLD or _any_pass(scores, _SEXUAL_THRESHOLDS)
    ):
        decision = 'review'
    else:
        decision = 'clear'
    return {
        'child_safety': (decision, child),
        'gore': ('flagged' if _gore_screen(scores, thresholds.get('gore', _GORE_THRESHOLD)) else 'clear',
                 'hit' if gore else 'clear'),
    }


def compare_vision_frame(
    scores: Mapping[str, float],
    flagged: Iterable[str],
    flagged_for_review: Iterable[str],
) -> Comparison:
    """Interpret legacy hybrid results for historical comparisons.

    Omit absent scores. Pass all NotSoSafety heads even if adult scans are
    disabled. Current 'review' is a media stop, distinct from a confirmed
    flag. Neither state implies a moderator has reviewed this item.
    """
    flags = set(flagged)
    child = 'unavailable'
    if 'child_safety' in flags:
        child = 'flagged'
    elif 'child_safety' in flagged_for_review:
        child = 'review'
    elif _score(scores, 'child_safety') is not None:
        child = 'clear'

    gore = 'unavailable'
    if 'gore' in flags:
        gore = 'flagged'
    elif _score(scores, 'gore') is not None:
        gore = 'clear'
    elif not any(key.startswith('nudity_v5_') for key in flags):
        # Explicit hits skip gore independently of the pre-screen.
        if _gore_screen(scores, _GORE_SCREEN_THRESHOLD) is False:
            gore = 'clear'

    candidate = _gore_screen(scores, _GORE_THRESHOLD)
    return {
        'gore': (gore, 'unavailable' if candidate is None else 'hit' if candidate else 'clear'),
        'child_safety': (child, _child_candidate(scores)),
    }


def aggregate_vision_frames(frames: Iterable[Comparison | None]) -> Comparison:
    """Combine decisions, never score maxima. Include None for each skipped frame."""
    rows = list(frames)
    result: Comparison = {}
    for label in VISION_REVIEW_LABELS:
        current, candidate = set(), set()
        for row in rows:
            actual, predicted = (row or {}).get(label, ('unavailable', 'unavailable'))
            current.add(actual)
            candidate.add(predicted)
        actual = 'clear' if current == {'clear'} else 'unavailable'
        if 'flagged' in current:
            actual = 'flagged'
        elif 'review' in current:
            actual = 'review'
        predicted = 'clear' if candidate == {'clear'} else 'unavailable'
        if 'hit' in candidate:
            predicted = 'hit'
        result[label] = (actual, predicted)
    return result


VISION_MODEL = 's1-v5.1'
CURRENT_STATES = ('flagged', 'review', 'clear', 'unavailable')
CANDIDATE_STATES = ('hit', 'clear', 'unavailable')


class VisionIdentification(dict):
    """Private metadata on the current scan only. Never add keys to the public identification."""

    __slots__ = ('comparison',)

    def __init__(self, identification: dict, comparison: Comparison):
        super().__init__(identification)
        self.comparison = comparison

    def __reduce__(self):
        # A copied or queued result may be applied to another file. Only pair
        # a review when we still have the original object from the scan.
        return dict, (dict(self),)

    def review_evidence(self) -> dict:
        return {
            'policy': VISION_REVIEW_VERSION,
            'model': VISION_MODEL,
            **{category: self.comparison[category][1] for category in VISION_REVIEW_LABELS},
        }


class VisionFramePolicy:
    """Default per-frame policy shared by the API and the GPU inference loop."""

    VISION_CATEGORIES: dict[str, str] = {
        'nudity_v5_genitalia_male': 'vision/nudity/genitalia_male',
        'nudity_v5_genitalia_female': 'vision/nudity/genitalia_female',
        'nudity_v5_anus': 'vision/nudity/anus',
        'nudity_v5_breasts': 'vision/nudity/breasts',
        'nudity_v5_act': 'vision/sexual/act',
        'nudity_v5_semen': 'vision/sexual/semen',
        'nudity_v5_animal_sex_act': 'vision/animal/sex_act',
    }
    # reported in scores_worst for diagnostics/routing, never flagged on their own
    VISION_SCORE_ONLY: dict[str, str] = {
        'v5_medium_photo': 'vision/medium/photo',
        'v5_medium_render_3d': 'vision/medium/render_3d',
        'v5_medium_drawing': 'vision/medium/drawing',
        'v5_medium_doodle': 'vision/medium/doodle',
        'v5_context_censored': 'vision/context/censored',
        'v5_context_fine_art': 'vision/context/fine_art',
        'v5_context_artistic_nude': 'vision/context/artistic_nude',
        'v5_context_medical': 'vision/context/medical',
        'v5_subject_furry': 'vision/subject/furry',
        'v5_subject_minor': 'vision/subject/minor',
        'v5_sexual_suggestive': 'vision/sexual/suggestive',
        'v5_sexual_extreme_fetish': 'vision/sexual/extreme_fetish',
        'v5_sexual_toys': 'vision/sexual/toys',
        'v5_nudity_buttocks': 'vision/nudity/buttocks',
        'v5_nudity_male_chest': 'vision/nudity/male_chest',
        'v5_nudity_covered_contour': 'vision/nudity/covered_contour',
        'v5_animal_genitalia': 'vision/animal/genitalia',
        'v5_violence_gore': 'vision/violence/gore',
        'v5_violence_self_harm': 'vision/violence/self_harm',
        'v5_violence_assault': 'vision/violence/assault',
        'v5_violence_weapons': 'vision/violence/weapons',
        'v5_abuse_drugs': 'vision/abuse/drugs',
        'v5_hate_symbols': 'vision/hate/symbols',
    }
    VISION_STYLE_KEY = 'v5_medium_photo'
    VISION_STYLE_CUT = 0.5
    VISION_PHOTO_THRESHOLD = 0.3805537521839142
    VISION_DRAWN_THRESHOLD = 0.9567053318023682
    VISION_BREASTS_KEY = 'nudity_v5_breasts'
    VISION_MALE_CHEST_KEY = 'v5_nudity_male_chest'
    # pure-notsosafety sole-photo breasts guards: require >= 0.75 overall, and >= 0.96 whenever a safe negative sink
    # (covered_contour / male_chest) is >= 0.70 (zero Shieldstral nudity tie-break calls)
    VISION_BREASTS_SOLE_PHOTO_MIN = 0.75
    VISION_BREASTS_SINK_KEYS: tuple[str, ...] = ('v5_nudity_covered_contour', 'v5_nudity_male_chest')
    VISION_BREASTS_SINK_MIN = 0.70
    VISION_BREASTS_SINK_SUPPRESS_CAP = 0.96
    VISION_ACT_KEY = 'nudity_v5_act'
    # clothed kissing photos fire sexual/act alone with near-zero anatomy/buttocks; 11/11 confirmed sole-photo sex acts
    # in production scored >= 0.20 on at least one explicit anatomy/semen head or buttocks
    VISION_ACT_PHOTO_ANATOMY_KEYS: tuple[str, ...] = (
        'nudity_v5_genitalia_male',
        'nudity_v5_genitalia_female',
        'nudity_v5_anus',
        'nudity_v5_breasts',
        'nudity_v5_semen',
        'v5_nudity_buttocks',
    )
    VISION_ACT_SOLE_PHOTO_ANATOMY_MIN = 0.20
    VISION_ANIMAL_SEX_ACT_KEY = 'nudity_v5_animal_sex_act'
    VISION_ANIMAL_GENITALIA_KEY = 'v5_animal_genitalia'
    VISION_ANIMAL_SEX_ACT_SOLE_PHOTO_GENITALIA_MIN = 0.25
    VISION_GORE_KEY = 'v5_violence_gore'

    @classmethod
    def _adult_flags(cls, scores: dict[str, float], thresholds: dict, default: bool) -> list[str]:
        photo = scores[cls.VISION_STYLE_KEY] >= cls.VISION_STYLE_CUT
        cutoff = cls.VISION_PHOTO_THRESHOLD if photo else cls.VISION_DRAWN_THRESHOLD
        passed = [k for k in cls.VISION_CATEGORIES if scores[k] >= thresholds.get(k, cutoff)]
        if not default or not photo or len(passed) != 1 or passed[0] in thresholds:
            return passed
        key = passed[0]
        if key == cls.VISION_ACT_KEY:
            if max(scores[k] for k in cls.VISION_ACT_PHOTO_ANATOMY_KEYS) < cls.VISION_ACT_SOLE_PHOTO_ANATOMY_MIN:
                return []
        elif key == cls.VISION_ANIMAL_SEX_ACT_KEY:
            if scores[cls.VISION_ANIMAL_GENITALIA_KEY] < cls.VISION_ANIMAL_SEX_ACT_SOLE_PHOTO_GENITALIA_MIN:
                return []
        elif key == cls.VISION_BREASTS_KEY:
            if scores[key] < cls.VISION_BREASTS_SOLE_PHOTO_MIN or (
                scores[key] < cls.VISION_BREASTS_SINK_SUPPRESS_CAP
                and max(scores[k] for k in cls.VISION_BREASTS_SINK_KEYS) >= cls.VISION_BREASTS_SINK_MIN
            ):
                return []
        return passed

    @classmethod
    def default_frame_status(cls, scores: Mapping[str, float], scan_adult: bool) -> tuple[bool, bool]:
        """Return (flagged, held for review) for an unrounded default model result.

        The API independently validates and applies its policy to every returned
        frame. Never stop on the model's raw explicit bit alone.
        """
        raw = {
            key: scores[label] if label in scores else scores[label.removeprefix('vision/')]
            for key, label in (cls.VISION_CATEGORIES | cls.VISION_SCORE_ONLY).items()
        }
        decisions = media_decisions(raw, {})
        flagged = any(state == 'flagged' for state, _ in decisions.values())
        if scan_adult and cls._adult_flags(raw, {}, True):
            flagged = True
        return flagged, decisions['child_safety'][0] == 'review'


def shadow_frame_indices(total_scanned: int, flagged_indexes: list[int], limit: int = 2) -> list[int]:
    """Keep the original shadow selection for compact NVDEC and CPU scans."""
    if total_scanned <= 0 or limit <= 0:
        return []
    if total_scanned <= limit:
        return list(range(total_scanned))

    chosen: set[int] = {idx for idx in flagged_indexes if 0 <= idx < total_scanned}
    if len(chosen) >= limit:
        return sorted(chosen)[:limit]
    if limit == 1:
        return [0]

    step = (total_scanned - 1) / float(limit - 1)
    for slot in range(limit):
        idx = round(slot * step)
        if 0 <= idx < total_scanned:
            chosen.add(idx)
            if len(chosen) >= limit:
                break
    return sorted(chosen)


VIDEO_POLICY = {'id': 'large-video-1', 'early': 0.64, 'support': 0.03}


def temporal_strength(scores: Mapping[str, float]) -> float:
    """Maximum score among actual triggers. Never defer a child-safety decision."""
    policy = VisionFramePolicy
    raw = {k: scores[label] for k, label in (policy.VISION_CATEGORIES | policy.VISION_SCORE_ONLY).items()}
    safety = media_decisions(raw, {})
    if safety['child_safety'][0] != 'clear':
        return 1.0
    keys = policy._adult_flags(raw, {}, True)
    if safety['gore'][0] == 'flagged':
        keys.append(policy.VISION_GORE_KEY)
    return max((raw[k] for k in keys), default=-1.0)
