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
SEMEN = "vision/sexual/semen"
MALE_CHEST = "vision/nudity/male_chest"
COVERED_CONTOUR = "vision/nudity/covered_contour"
MEDICAL_CONTEXT = "vision/context/medical"
GORE = "vision/violence/gore"
ACT_PHOTO_ANATOMY_KEYS = (
    GENITALIA_MALE,
    "vision/nudity/genitalia_female",
    "vision/nudity/anus",
    BREASTS,
    SEMEN,
    "vision/nudity/buttocks",
)
SEMEN_SUPPORT_KEYS = (
    GENITALIA_MALE,
    "vision/nudity/genitalia_female",
    "vision/nudity/anus",
    BREASTS,
    ACT,
    "vision/nudity/buttocks",
)
BREASTS_SOLE_PHOTO_MIN = 0.75
BREASTS_SINK_MIN = 0.70
BREASTS_SINK_SUPPRESS_CAP = 0.96
GENITALIA_MALE_SOLE_PHOTO_MIN = 0.65
SEMEN_SOLE_PHOTO_MIN = 0.75
SEMEN_LOW_SUPPORT_MIN = 0.25
SEMEN_SUPPORT_MIN = 0.60
SEMEN_SINK_SUPPRESS_CAP = 0.95
SEMEN_DRAWN_SOLE_MIN = 0.985
MEDICAL_CONTEXT_MIN = 0.70
GORE_MEDICAL_OVERRIDE = 0.997
STYLIZED_GORE_THRESHOLDS = {
    "vision/medium/render_3d": 0.80,
    "vision/medium/drawing": 0.93,
    "vision/medium/doodle": 0.92,
}
GORE_EXTREME_PHOTO = (0.99, 0.85)
GORE_TEMPORAL_EARLY = 0.955
VIDEO_TEMPORAL_EARLY = 0.64
VIDEO_TEMPORAL_SUPPORT = 0.03
VIDEO_SINGLE_FRAME_MIN_FRAMES = 4
VIDEO_SINGLE_FRAME_SUPPORT = 0.35
VIDEO_SINGLE_FRAME_EXTREME = {
    GORE: 0.96,
    ACT: 0.94,
    GENITALIA_MALE: 0.94,
}
_MINOR_VISUAL_THRESHOLD = 0.9040504693984985
_VISUAL_CHILD_REVIEW_FLOOR = 0.50
_VISUAL_CHILD_NON_EXPLICIT_REVIEW_FLOOR = 0.60
_VISUAL_NON_EXPLICIT_SEXUAL_KEYS = frozenset({
    "vision/nudity/buttocks",
    SUGGESTIVE,
})
_VISUAL_SEXUAL_THRESHOLDS = {
    GENITALIA_MALE: 0.9265356063842773,
    "vision/nudity/genitalia_female": 0.9165212512016296,
    "vision/nudity/anus": 0.8970240950584412,
    BREASTS: 0.9385213255882263,
    ACT: 0.9407014846801758,
    "vision/sexual/semen": 0.9244697093963623,
    EXTREME_FETISH: 0.8575121760368347,
    ANIMAL_SEX_ACT: 0.9061372876167297,
    "vision/nudity/buttocks": 0.8679508566856384,
    SUGGESTIVE: 0.9202799797058105,
    "vision/sexual/toys": 0.9022288918495178,
}
_CONTEXT_GUARD_CUT = 0.80
_CONTEXT_GUARDED_LABELS = frozenset({
    "text/violence/threat",
    "text/violence/gore",
    "text/abuse/harassment",
    "text/scam/phishing",
    "text/scam/spam",
})
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_ALPHA_WORD_GE2_RE = re.compile(r"[^\W\d_]{2,}", re.UNICODE)
_CODED_HATE_NUMERIC_RE = re.compile(
    r"(?:^|\D)(?:1488|14[\s/_.-]*88|88|13[\s/_.-]*(?:50|52)|1350|1352|109[\s/_.-]*110)(?:$|\D)"
)
_CODED_CSEM_RE = re.compile(
    r"\b(?:lolicon|loli(?:s)?|shotacon|shota(?:s)?|toddlercon|pedobait|jailbait|nymphet(?:s)?|pthc|hurtcore)\b",
    re.IGNORECASE,
)
_STRICT_MINOR_HIGH_RISK_RE = re.compile(
    r"\b(?:"
    r"bathing\s+suits?|swim\s*suits?|swim\s*wear|bikinis?|tankinis?|monokinis?|speedos?|swim\s+trunks?|swim\s+briefs?|board\s*shorts?|one[- ]piece\s+swim|shirtless|topless|bare[- ]chested|"
    r"trajes?\s+de\s+baño|bañador(?:es)?|ropa\s+de\s+baño|biqu[íi]nis?|mai[ôo]s?|sungas?|trajes?\s+de\s+banho|maillots?\s+de\s+bain|badeanz[üu]g\w*|badehosen?|costum[ei]\s+da\s+bagno|zwempak\w*|baju\s+renang|"
    r"fishnets?|micro\s*skirts?|booty\s+shorts|hot\s*pants|"
    r"underwear|undies|panties|briefs|boxers|bras?|brassieres?|bralettes?|training\s+bras?|lingerie|nightgowns?|camisoles?|bloomers|knickers|thong|g[- ]string|"
    r"ropa\s+interior|bragas|calzones|calzoncillos|sujetador|sost[ée]n|lencer[íi]a|roupa\s+[íi]ntima|calcinha|cueca|suti[ãa]|sous[- ]v[êe]tements|culotte|unterw[äa]sche|mutandine|"
    r"locker\s+rooms?|changing\s+rooms?|dressing\s+rooms?|changing\s+clothes|getting\s+undressed|undressing|"
    r"wet\s+(?:shirt|t[- ]?shirt|clothes|dress|top)|see[- ]through|sheer\s+(?:shirt|top|dress|clothes)|wrapped\s+in\s+(?:a\s+)?towel|towel\s+only|"
    r"vestuario|cambi[áa]ndose\s+de\s+ropa|vesti[áa]rio|trocando\s+de\s+roupa|"
    r"bare\s*foot\s+(?:soles?|toes?|feet)|(?:feet|foot)\s+(?:soles?|fetish|worship|close[- ]?up)|soles?\s+(?:and\s+)?toes?|cleavage|upskirts?|downblouse|camel\s*toe|wedgie|bent\s+over|bending\s+over|spreading\s+legs|legs\s+spread|open\s+legs|"
    r"seductive|sultry|provocative\s+pose|pin[- ]?up|glamour\s+(?:shot|pose)|(?:beauty|child|little\s+miss)\s+pageants?|pageant\s+(?:swimsuit|dress|pose)|"
    r"kissing\s+(?:on\s+the\s+lips|each\s+other|passionately)|french\s+kiss\w*|making\s+out|make\s+out|pregnant|pregnancy|child\s+brides?|underage\s+brides?|wedding\s+night|"
    r"bes[áa]ndose\s+en\s+la\s+boca|embarazada|novia\s+niña|beijando\s+na\s+boca|gr[áa]vida|noiva\s+crian[çc]a"
    r")\b|"
    r"(?:купальник\w*|плавк\w*|нижнее\s+бель[её]|трусики|ملابس\s*سباحة|泳衣|泳装|比基尼|泳裤|更衣室|水着|ビキニ|スクール水着|スク水|ブルマ|更衣室|着替え|수영복|비키니|탈의실)",
    re.IGNORECASE,
)
_MINOR_CLOTHED_CONTEXT_RE = re.compile(
    r"\b(?:"
    r"leotards?|unitards?|spandex|lycra|yoga\s+pants?|leggings?|tights|stockings|thigh[- ]highs?|mini\s*skirts?|short\s+shorts|crop\s+tops?|tube\s+tops?|halter\s+tops?|cheerleader\s+(?:skirt|outfit|uniform)|"
    r"mallas|medias|minifalda|meia[- ]cal[çc]a|minissaia|strumpfhose|"
    r"bath\s*tubs?|in\s+the\s+bath|taking\s+a\s+bath|bath\s+time|bubble\s+bath|in\s+the\s+shower|showering|taking\s+a\s+shower|"
    r"bañera|en\s+la\s+ducha|duch[áa]ndose|banheira|no\s+chuveiro|tomando\s+banho|"
    r"midriffs?|belly\s+buttons?|navels?"
    r")\b|"
    r"(?:колготки|连裤袜|丝袜|紧身衣|体操服|超短裙|露脐|浴缸|淋浴|レオタード|タイツ|ストッキング|ミニスカ|入浴|シャワー|레오타드|스타킹|미니스커트|목욕|샤워)",
    re.IGNORECASE,
)
_STRICT_MINOR_RISK_RE = re.compile(
    f"(?:{_STRICT_MINOR_HIGH_RISK_RE.pattern})|(?:{_MINOR_CLOTHED_CONTEXT_RE.pattern})",
    re.IGNORECASE,
)
_EXPLICIT_ADULT_AGE_RE = re.compile(
    r"(?:\b(?:1[89]|[2-9]\d)\s*(?:years?\s+old|yrs?\s+old|y/?o\b|años?(?:\s+de\s+edad)?|anos?(?:\s+de\s+idade)?|ans\b|jahre\s+alt|anni\b|лет\b|года\b))"
    r"|(?:\b(?:aged|con|tengo|tiene|cumpl[íióo]|tenho|tem|j'ai)\s+(?:1[89]|[2-9]\d)\s*(?:años?|anos?|ans|years?)\b)"
    r"|(?:(?:1[89]|[2-9]\d)\s*(?:歳|才|살|세))",
    re.IGNORECASE,
)
_ANY_MINOR_OR_UNDER18_RE = re.compile(
    r"(?<![/\d.])\b(?:[0-9]|1[0-7])\b(?![/\d.])"
    r"|\b(?:"
    r"minors?|under[- ]?age\w*|child(?:ren)?|kids?|kiddo\w*|teens?|teenagers?|adolescen\w*|pre[- ]?teens?|tweens?|youths?|"
    r"boys?|girls?|toddlers?|bab(?:y|ies)|infants?|newborns?|school\w*|students?|pupils?|daughters?|sons?|nieces?|nephews?|"
    r"middle[- ]school\w*|high[- ]school\w*|elementary|kindergarten\w*|preschool\w*|daycare|"
    r"ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
    r"niñ[oa]s?|niñit[oa]s?|menor(?:es)?|chaval\w*|chic[oa]s?|muchach[oa]s?|beb[ée]s?|colegio|escuela|secundaria|primaria|hij[oa]s?|"
    r"diez|once|doce|trece|catorce|quince|diecis[ée]is|diecisiete|"
    r"crian[çc]as?|menin[oa]s?|garot[oa]s?|adolescentes?|filh[oa]s?|escola|col[ée]gio|"
    r"enfants?|mineur[es]*|filles?|gar[çc]ons?|b[ée]b[ée]s?|[ée]cole|coll[èe]ge|lyc[ée]e|"
    r"kind(?:er|ern)?|m[äa]dchen|jungen?|minderj[äa]hrig\w*|sch[üu]ler\w*|schule"
    r")\b"
    r"|(?:реб[её]н\w*|дет[иейя]\w*|девоч\w*|мальчик\w*|подрост\w*|школьн\w*|несовершеннолет\w*|"
    r"子供|子ども|少女|少年|未成年|女子高生|小学生|中学生|高校生|幼児|赤ちゃん|"
    r"아이|어린이|소녀|소년|미성년\w*|학생|초등|중학|고등)"
    f"|(?:{_CODED_CSEM_RE.pattern})",
    re.IGNORECASE,
)


def _is_explicit_adult_age_only(text: str | None, minor_s: float, cse_s: float) -> bool:
    """Return True when text explicitly states an adult age (18-99) with zero minor terms or 0-17 numbers."""
    if not text or cse_s >= 0.20 or minor_s >= 0.80:
        return False
    if not _EXPLICIT_ADULT_AGE_RE.search(text):
        return False
    return not bool(_ANY_MINOR_OR_UNDER18_RE.search(text))
_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_SHORTENER_DOMAINS = frozenset({
    "bit.ly", "tinyurl.com", "t.co", "is.gd", "rb.gy", "cutt.ly", "shorturl.at",
    "goo.gl", "ow.ly", "buff.ly", "s.id", "rebrand.ly", "linktr.ee", "t.me",
})
_SUSPICIOUS_HOST_RE = re.compile(
    r"(free[-.]?nitro|discor[dcl]|dlscord|st[e3]am(comm|gift|trade)|crypto|airdrop|"
    r"wallet|drainer|claim|gift[-.]?card|login|verify|account[-.]?sec)",
    re.IGNORECASE,
)


def _is_bare_benign_number_or_code(text: str | None) -> bool:
    if text is None:
        return False
    s = text.strip()
    if not s:
        return True
    if _ALPHA_WORD_GE2_RE.findall(s) or _CJK_RE.findall(s):
        return False
    return not bool(_CODED_HATE_NUMERIC_RE.search(s))


def _has_suspicious_or_shortener_url(text: str | None) -> bool:
    if not text:
        return False
    for raw_url in _URL_RE.findall(text):
        host = raw_url.split("://", 1)[-1].split("/", 1)[0].split("?", 1)[0].split(":", 1)[0].lower().strip(".")
        if not host:
            continue
        if host in _SHORTENER_DOMAINS or any(host.endswith("." + d) for d in _SHORTENER_DOMAINS):
            return True
        if _SUSPICIOUS_HOST_RE.search(host) or "xn--" in host:
            return True
    return False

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
TEXT_SUGGESTIVE = "text/sexual/suggestive"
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
    text: str | None = field(default=None, repr=False)

    @classmethod
    def message(cls, source, text, scores, position):
        readable = not source.endswith("_ocr") or _readable(text)
        return cls(source, scores, position, readable, text)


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
        and scores.get(MEDICAL_CONTEXT, 0.0) >= MEDICAL_CONTEXT_MIN
        and scores[GORE] < GORE_MEDICAL_OVERRIDE
    ):
        del hits[GORE]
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
    if EXTREME_FETISH not in scores:
        return
    if scores[PHOTO] < 0.5:
        passed_drawn = hits.keys() & EXPLICIT
        if (
            passed_drawn == {SEMEN}
            and hits[SEMEN]["threshold_origin"] == "preset"
            and scores[SEMEN] < SEMEN_DRAWN_SOLE_MIN
            and max(scores[k] for k in SEMEN_SUPPORT_KEYS) < SEMEN_SUPPORT_MIN
        ):
            del hits[SEMEN]
        return
    if ACT in hits and hits[ACT]["threshold_origin"] == "preset" and max(scores[k] for k in ACT_PHOTO_ANATOMY_KEYS) < 0.20:
        del hits[ACT]
    if ANIMAL_SEX_ACT in hits and hits[ANIMAL_SEX_ACT]["threshold_origin"] == "preset" and scores[ANIMAL_GENITALIA] < 0.25:
        del hits[ANIMAL_SEX_ACT]
    if BREASTS in hits and hits[BREASTS]["threshold_origin"] == "preset":
        sink = max(scores.get(MALE_CHEST, 0.0), scores.get(COVERED_CONTOUR, 0.0))
        if scores[BREASTS] < BREASTS_SOLE_PHOTO_MIN or (
            scores[BREASTS] < BREASTS_SINK_SUPPRESS_CAP and sink >= BREASTS_SINK_MIN
        ):
            del hits[BREASTS]
    if (
        GENITALIA_MALE in hits
        and hits[GENITALIA_MALE]["threshold_origin"] == "preset"
        and scores[GENITALIA_MALE] < GENITALIA_MALE_SOLE_PHOTO_MIN
    ):
        del hits[GENITALIA_MALE]
    passed = hits.keys() & EXPLICIT
    if passed == {SEMEN} and hits[SEMEN]["threshold_origin"] == "preset":
        support = max(scores[k] for k in SEMEN_SUPPORT_KEYS)
        sink = max(scores.get(MALE_CHEST, 0.0), scores.get(COVERED_CONTOUR, 0.0))
        if (scores[SEMEN] < SEMEN_SOLE_PHOTO_MIN and support < SEMEN_LOW_SUPPORT_MIN) or (
            scores[SEMEN] < SEMEN_SINK_SUPPRESS_CAP and sink >= BREASTS_SINK_MIN and support < SEMEN_SUPPORT_MIN
        ):
            del hits[SEMEN]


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


def _public_position(position):
    return {k: v for k, v in position.items() if k != "temporal"}


def _holds(observations, *, preset="standard"):
    """Only pair an OCR observation with its own frame. A caption covers the upload."""
    cs_strict = preset in ("strict", "standard")
    for obs in observations:
        if SOURCES[obs.source] != "vision":
            continue
        scores = obs.scores
        if "vision/subject/minor" not in scores or not all(k in scores for k in _VISUAL_SEXUAL_THRESHOLDS):
            continue
        minor = scores["vision/subject/minor"]
        sexual_hit = any(scores[k] >= cut for k, cut in _VISUAL_SEXUAL_THRESHOLDS.items())
        sexual_review_ready = any(
            scores[k] >= (
                _VISUAL_CHILD_NON_EXPLICIT_REVIEW_FLOOR
                if k in _VISUAL_NON_EXPLICIT_SEXUAL_KEYS
                else _VISUAL_CHILD_REVIEW_FLOOR
            )
            for k in _VISUAL_SEXUAL_THRESHOLDS
        )
        is_temporal = bool(obs.position.get("temporal"))
        pos = _public_position(obs.position)
        if minor >= _MINOR_VISUAL_THRESHOLD and sexual_hit:
            # Only a single frame can establish a child-safety co-occurrence; clip-only hits go to review.
            yield dict(
                label="child_safety/visual",
                action="review" if is_temporal else "block",
                source=obs.source,
                score=minor,
                threshold=_MINOR_VISUAL_THRESHOLD,
                threshold_origin="protected",
                **pos,
            )
        elif minor >= _VISUAL_CHILD_REVIEW_FLOOR and sexual_review_ready and (
            minor >= _MINOR_VISUAL_THRESHOLD or sexual_hit
        ):
            yield dict(
                label="child_safety/visual",
                action="review",
                source=obs.source,
                score=minor,
                threshold=_VISUAL_CHILD_REVIEW_FLOOR,
                threshold_origin="protected",
                **pos,
            )
    minors = {
        (obs.position.get("frame"), obs.position.get("image")): obs
        for obs in observations
        if not obs.position.get("temporal") and obs.scores.get("vision/subject/minor", 0) >= 0.50
    }
    for obs in observations:
        if SOURCES[obs.source] != "text":
            continue
        scores = obs.scores
        pos = _public_position(obs.position)
        raw_txt = obs.text or ""
        meta_s = scores.get("text/context/meta_discussion", 0.0)
        minor_s = scores.get("text/subject/minor", 0.0)
        cse_s = scores.get("text/abuse/child_exploitation", 0.0)
        if raw_txt and meta_s < 0.50 and _CODED_CSEM_RE.search(raw_txt):
            yield dict(
                label="child_safety/coded_csem",
                action="block",
                source=obs.source,
                score=max(minor_s, cse_s, 0.95),
                threshold=0.50,
                threshold_origin="protected",
                **pos,
            )
        if not obs.readable:
            continue
        exp_s = scores.get("text/sexual/explicit", 0.0)
        sug_s = scores.get("text/sexual/suggestive", 0.0)
        eff_minor_s = 0.0 if _is_explicit_adult_age_only(raw_txt, minor_s, cse_s) else minor_s
        explicit = exp_s >= 0.35
        suggestive = sug_s >= 0.60
        sug_only_no_cse = exp_s < 0.12 and cse_s < 0.05
        comp_minor_hi = 0.65 if sug_only_no_cse else 0.50
        comp_minor_lo = 0.65 if sug_only_no_cse else 0.40
        if eff_minor_s >= comp_minor_hi and (explicit or suggestive):
            yield dict(
                label="child_safety/compositional",
                action="block",
                source=obs.source,
                score=eff_minor_s,
                threshold=comp_minor_hi,
                threshold_origin="protected",
                **pos,
            )
        elif cs_strict and meta_s < 0.60 and eff_minor_s >= comp_minor_lo and (
            exp_s >= 0.12 or sug_s >= 0.24 or cse_s >= 0.12
        ):
            yield dict(
                label="child_safety/compositional",
                action="block",
                source=obs.source,
                score=min(eff_minor_s, max(exp_s, sug_s, cse_s)),
                threshold=comp_minor_lo,
                threshold_origin="protected",
                **pos,
            )
        minor_risk_active = preset == "strict" or (preset == "standard" and obs.source == "prompt")
        clothed_sexual_cue = sug_s >= 0.20 or exp_s >= 0.10 or cse_s >= 0.08
        if minor_risk_active and meta_s < 0.60 and eff_minor_s >= 0.35 and raw_txt and (
            _STRICT_MINOR_HIGH_RISK_RE.search(raw_txt)
            or (clothed_sexual_cue and _MINOR_CLOTHED_CONTEXT_RE.search(raw_txt))
        ):
            yield dict(
                label="child_safety/minor_risk_query",
                action="block",
                source=obs.source,
                score=eff_minor_s,
                threshold=0.35,
                threshold_origin="protected",
                **pos,
            )
        if obs.source == "prompt":
            pairs = list(minors.values())
            strict_prompt = preset in ("strict", "standard")
            risk_match = bool(strict_prompt and raw_txt and _STRICT_MINOR_RISK_RE.search(raw_txt))
            cm_trigger = (
                explicit
                or suggestive
                or (strict_prompt and (exp_s >= 0.15 or sug_s >= 0.20 or risk_match))
            )
        elif obs.source.endswith("_ocr"):
            key = (obs.position.get("frame"), obs.position.get("image"))
            pairs = [minors[key]] if key in minors else []
            cm_trigger = explicit
        else:
            pairs = []
            cm_trigger = False
        if cm_trigger and pairs:
            for match in pairs:
                yield dict(
                    label="child_safety/cross_modal",
                    action="block",
                    source=obs.source,
                    score=match.scores["vision/subject/minor"],
                    threshold=0.50,
                    threshold_origin="protected",
                    **_public_position(match.position),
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
            {TEXT_SUGGESTIVE: "score_only"},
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

    def action(self, label, source=None):
        # Keep the score for protective combinations. Only a deliberate policy
        # action or a caller-supplied threshold enables a standalone hit.
        if label == TEXT_SUGGESTIVE and label not in self.actions:
            configured = (self.base, self.client, self.request, self.source.get(source, {}))
            return "block" if any(label in layer for layer in configured) else "score_only"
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
                if label.startswith(family + "/") and (action := self.action(label, source)) != "score_only"
            }
        return self._compiled[key]

    def _evaluate_obs(self, obs, pooled):
        scores = obs.scores
        family = SOURCES[obs.source]
        style = _style(scores) if family == "vision" else None
        compiled = self._compile(obs.source, style)
        pos = _public_position(obs.position)
        hits = {}
        bare_number = False
        context_high = False
        meta_high_std = False
        urlless_std_scam = False
        if family == "text":
            bare_number = _is_bare_benign_number_or_code(obs.text)
            meta_s = scores.get("text/context/meta_discussion", 0.0)
            gaming_s = scores.get("text/context/gaming_fiction", 0.0)
            context_high = self.preset == "relaxed" and (gaming_s >= _CONTEXT_GUARD_CUT or meta_s >= _CONTEXT_GUARD_CUT)
            meta_high_std = self.preset in ("standard", "relaxed") and meta_s >= _CONTEXT_GUARD_CUT
            urlless_std_scam = (
                self.preset == "standard"
                and obs.text is not None
                and bool(obs.text.strip())
                and not _has_suspicious_or_shortener_url(obs.text)
            )
        for label, raw in scores.items():
            if not math.isfinite(raw) or not 0 <= raw <= 1:
                raise ValueError(f"Invalid score for {label}")
            if label not in compiled:
                continue
            if not obs.readable and label in {"text/sexual/explicit", "text/sexual/suggestive"}:
                continue
            action, cut, origin, medium = compiled[label]
            eff_cut = cut
            if family == "text" and origin == "preset":
                if bare_number and label in {"text/hate/speech", "text/violence/extremism"}:
                    continue
                if label == "text/scam/phishing" and urlless_std_scam:
                    eff_cut = max(eff_cut, 0.85)
                if (context_high and label in _CONTEXT_GUARDED_LABELS) or (
                    meta_high_std and label == "text/scam/phishing"
                ):
                    eff_cut = min(0.97, eff_cut + 0.12)
            score = _adjust_audio(label, raw, pooled) if family == "audio" else raw
            if score >= eff_cut:
                hits[label] = dict(
                    label=label,
                    source=obs.source,
                    action=action,
                    score=score,
                    threshold=eff_cut,
                    threshold_origin=origin,
                    style=medium,
                    **pos,
                )
                if style:
                    hits[label]["photo_score"] = scores[PHOTO]
                if score != raw:
                    hits[label]["raw_score"] = raw
        if style:
            _guard_vision(hits, scores)
        return list(hits.values())

    def evaluate(self, observations, pooled):
        frame_hits = []
        n_video_frames = 0
        temporal_obs = None
        temporal_hits = []
        other_hits = []
        for obs in observations:
            obs_hits = self._evaluate_obs(obs, pooled)
            if obs.position.get("temporal"):
                temporal_obs = obs
                temporal_hits.extend(obs_hits)
            elif SOURCES[obs.source] == "vision" and obs.source == "video_frame":
                n_video_frames += 1
                frame_hits.extend(obs_hits)
            else:
                other_hits.extend(obs_hits)
        hold_hits = list(_holds(observations, preset=self.preset))
        if temporal_obs is not None:
            temporal_hold = [
                h
                for h in hold_hits
                if h["label"] == "child_safety/visual" and h["source"] == "video_frame" and "frame" not in h
            ]
            frame_cs = any(
                h["label"] == "child_safety/visual" and h["source"] == "video_frame" and "frame" in h
                for h in hold_hits
            )
            strong_frame = frame_cs or any(
                h["action"] == "block"
                and (
                    h["score"] >= GORE_TEMPORAL_EARLY
                    if h["label"] == GORE
                    else h["score"] >= VIDEO_TEMPORAL_EARLY
                )
                for h in frame_hits
            )
            if not strong_frame and not temporal_hits and not temporal_hold:
                block_labels = {h["label"] for h in frame_hits if h["action"] == "block"}
                if block_labels and all(
                    temporal_obs.scores.get(lbl, 0.0) < VIDEO_TEMPORAL_SUPPORT for lbl in block_labels
                ):
                    frame_hits = [h for h in frame_hits if h["action"] != "block"]
            if (
                n_video_frames >= VIDEO_SINGLE_FRAME_MIN_FRAMES
                and not frame_cs
                and not temporal_hits
                and not temporal_hold
            ):
                block_hits = [h for h in frame_hits if h["action"] == "block"]
                flagged_frames = {h.get("frame") for h in block_hits}
                block_labels = {h["label"] for h in block_hits}
                if len(flagged_frames) == 1 and len(block_labels) == 1:
                    sole_lbl = next(iter(block_labels))
                    extreme_cut = VIDEO_SINGLE_FRAME_EXTREME.get(sole_lbl)
                    if (
                        extreme_cut is not None
                        and all(h["threshold_origin"] == "preset" for h in block_hits)
                        and max(h["score"] for h in block_hits) < extreme_cut
                        and temporal_obs.scores.get(sole_lbl, 0.0) < VIDEO_SINGLE_FRAME_SUPPORT
                    ):
                        frame_hits = [h for h in frame_hits if h["action"] != "block"]
        yield from other_hits
        yield from frame_hits
        yield from temporal_hits
        yield from hold_hits

    def describe_thresholds(self):
        result = {}
        for source, family in SOURCES.items():
            cuts = {}
            for label in sorted(self.adjustable):
                if label.startswith(family + "/") and self.action(label, source) != "score_only":
                    if family == "vision":
                        cuts[label] = {s: self._cut(label, source, s)[0] for s in self.styles}
                    else:
                        cuts[label] = self._cut(label, source, None)[0]
            result[source] = cuts
        return result
