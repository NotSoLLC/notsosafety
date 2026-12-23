"""Selection, structured matches and display replacements for message masking."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Collection, Sequence
from time import monotonic

from .contact_rules import EMAIL

NEURAL_KINDS: tuple[str, ...] = (
    "profanity",
    "slur",
    "insult",
    "email",
    "phone",
    "address",
    "sexual",
    "threat",
    "self_harm_encouragement",
    "person",
    "date_of_birth",
)
RULE_ONLY_KINDS: tuple[str, ...] = (
    "ip_address",
    "government_id",
    "financial",
    "coordinates",
)
ALL_BUILTIN_KINDS: frozenset[str] = frozenset(NEURAL_KINDS) | frozenset(RULE_ONLY_KINDS)
LANGUAGE_PRESET: frozenset[str] = frozenset(
    {
        "profanity",
        "slur",
        "insult",
        "sexual",
        "threat",
        "self_harm_encouragement",
    }
)
PRIVACY_PRESET: frozenset[str] = frozenset(
    {
        "email",
        "phone",
        "address",
        "person",
        "date_of_birth",
        "ip_address",
        "government_id",
        "financial",
        "coordinates",
    }
)
DEFAULT_TRUE_PRESET: frozenset[str] = frozenset({"profanity", "slur"})
REPLACEMENT_STYLES: frozenset[str] = frozenset({"mask", "redact", "label", "partial", "remove"})

# Local structured rules (evaluated ONLY when their kind is selected)
_IPV4_CAND_RE = re.compile(r"(?<![\w.:])(?:\d{1,3}\.){3}\d{1,3}(?!\w|\.\d)")
_IPV6_CAND_RE = re.compile(r"(?<![\w:])(?=[\da-fA-F:]{2,40})[a-fA-F\d:]{2,39}(?![\w:])")
_VERSION_RE = re.compile(r"\b(?:build|version|versión|versão|release|v)\s*$", re.IGNORECASE)
_COORD_RE = re.compile(
    r"(?<![\w.-])[-+]?(?:[1-8]?\d(?:\.\d{3,8})|90(?:\.0{3,8}))\s*,\s*"
    r"[-+]?(?:180(?:\.0{3,8})|(?:1[0-7]\d|[1-9]?\d)(?:\.\d{3,8}))(?!\w|\.\d)"
)
_COMPASS_RE = re.compile(
    r"(?<![\w.-])(?:[1-8]?\d\.\d{3,8}|90\.0{3,8})°\s*[NS]\s*,\s*"
    r"(?:180\.0{3,8}|(?:1[0-7]\d|[1-9]?\d)\.\d{3,8})°\s*[EW]\b",
    re.IGNORECASE,
)
_CARD_CAND_RE = re.compile(r"(?<![\w-])(?:\d[ -]?){13,19}(?![\w-])")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[ ]?(?:[A-Z0-9]{4}[ ]?){3,7}[A-Z0-9]{1,4}\b")
_BANK_RE = re.compile(
    r"\b(?:bank account|cuenta bancaria|conta bancária)(?: number| no\.?)?[:# ]+([0-9]{6,18})\b",
    re.IGNORECASE,
)
_CARD_CUE_RE = re.compile(r"\b(?:card(?: number)?|tarjeta|cartão)[:# ]+$", re.IGNORECASE)
_SSN_CUE_RE = re.compile(
    r"\b(?:ssn|social security(?: number)?|tax id|tin|seguro social|seguridade social)[:# ]+$", re.IGNORECASE
)
_SSN_CTX_RE = re.compile(r"\b([0-9]{3}-[0-9]{2}-[0-9]{4})\b")
_PASSPORT_CTX_RE = re.compile(
    r"\b(?:passport|pasaporte|passaporte|passeport|reisepass)(?:\s*(?:no\.?|n\.?º|num\.?|number|#|id))?[: ]+"
    r"([A-Z0-9]{6,9})\b",
    re.IGNORECASE,
)
# Vehicle license-plate prefix immediately preceding a bare ID (must NEVER be masked as government_id)
_PLATE_RE = re.compile(
    r"\b(?:plate|matrícula|placa|kennzeichen|immatriculation|targa)\b"
    r"(?:\s+(?:del vehículo|do veículo|no\.?|num\.?|number))?\s*[:#-]?\s*"
    r"([A-Z0-9][A-Z0-9-]{1,18})\b",
    re.IGNORECASE,
)


def exclude_plates(text, spans):
    """A plate-shaped identifier with an explicit vehicle cue is never a built-in mask."""
    plates = [m.span(1) for m in _PLATE_RE.finditer(text) if any(c.isdigit() for c in m[1])]
    if not plates:
        return spans
    return [s for s in spans if not any(a <= s["start"] and s["end"] <= b for a, b in plates)]


def _luhn_ok(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or len(set(digits)) == 1:
        return False
    total = 0
    rev = digits[::-1]
    for idx, ch in enumerate(rev):
        d = ord(ch) - 48
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def find_structured_rule_spans(text: str, selected_kinds: frozenset[str]) -> list[dict]:
    hits: list[dict] = []
    if "ip_address" in selected_kinds:
        for m in _IPV4_CAND_RE.finditer(text):
            if _VERSION_RE.search(text[max(0, m.start() - 24) : m.start()]):
                continue
            s = m.group(0)
            try:
                ipaddress.IPv4Address(s)
            except ValueError:
                continue
            hits.append({"kind": "ip_address", "start": m.start(), "end": m.end(), "method": "pattern"})
        for m in _IPV6_CAND_RE.finditer(text):
            s = m.group(0)
            if "::" not in s and s.count(":") != 7:
                continue
            try:
                ipaddress.IPv6Address(s)
            except ValueError:
                continue
            hits.append({"kind": "ip_address", "start": m.start(), "end": m.end(), "method": "pattern"})

    if "coordinates" in selected_kinds:
        for pattern in (_COORD_RE, _COMPASS_RE):
            for m in pattern.finditer(text):
                hits.append({"kind": "coordinates", "start": m.start(), "end": m.end(), "method": "pattern"})

    if "financial" in selected_kinds:
        for m in _CARD_CAND_RE.finditer(text):
            raw = m.group(0).strip()
            a = m.start() + (len(m.group(0)) - len(m.group(0).lstrip()))
            b = a + len(raw)
            digits = "".join(ch for ch in raw if ch.isdigit())
            if _luhn_ok(digits) or _CARD_CUE_RE.search(text[max(0, a - 32) : a]):
                hits.append({"kind": "financial", "start": a, "end": b, "method": "pattern"})
        for m in _IBAN_RE.finditer(text):
            value = m[0].replace(" ", "")
            rotated = value[4:] + value[:4]
            check = "".join(str(int(c, 36)) for c in rotated)
            if 15 <= len(value) <= 34 and int(check) % 97 == 1:
                hits.append({"kind": "financial", "start": m.start(), "end": m.end(), "method": "pattern"})
        for m in _BANK_RE.finditer(text):
            a, b = m.span(1)
            hits.append({"kind": "financial", "start": a, "end": b, "method": "pattern"})

    if "government_id" in selected_kinds:
        for m in _SSN_CTX_RE.finditer(text):
            a, b = m.span(1)
            pre = text[max(0, a - 40) : a]
            area, group, serial = m[1].split("-")
            if _SSN_CUE_RE.search(pre) or (
                area not in {"000", "666"} and area[0] != "9" and group != "00" and serial != "0000"
            ):
                hits.append({"kind": "government_id", "start": a, "end": b, "method": "pattern"})
        for m in _PASSPORT_CTX_RE.finditer(text):
            a, b = m.span(1)
            hits.append({"kind": "government_id", "start": a, "end": b, "method": "pattern"})
    return exclude_plates(text, hits)


def resolve_censor_selection(
    censor,
    *,
    available_neural_kinds: frozenset[str],
    censor_words: Sequence[str] = (),
    censor_patterns: Sequence[str] = (),
) -> tuple[bool, frozenset[str], bool]:
    """Return `(enabled, selected_builtin_kinds, use_custom)`."""
    has_custom_rules = bool(censor_words) or bool(censor_patterns)
    if censor is False:
        if has_custom_rules:
            raise ValueError("Cannot supply censor_words or censor_patterns when censor=False")
        return False, frozenset(), False

    if censor is True:
        selected = DEFAULT_TRUE_PRESET
        use_custom = has_custom_rules
    elif censor == "language":
        selected = LANGUAGE_PRESET
        use_custom = has_custom_rules
    elif censor == "privacy":
        selected = PRIVACY_PRESET
        use_custom = has_custom_rules
    elif censor == "all":
        selected = LANGUAGE_PRESET | PRIVACY_PRESET
        use_custom = has_custom_rules
    elif isinstance(censor, Collection) and not isinstance(censor, (str, bytes, dict)):
        items = frozenset(censor)
        if not items:
            raise ValueError("Empty censor selection is invalid")
        unknown = items - (ALL_BUILTIN_KINDS | {"custom"})
        if unknown:
            raise ValueError(f"Unknown censor kind(s): {sorted(unknown)}")
        use_custom = ("custom" in items) or has_custom_rules
        if "custom" in items and not has_custom_rules:
            raise ValueError("'custom' selected without censor_words or censor_patterns")
        selected = items - {"custom"}
    else:
        raise ValueError(f"Unsupported censor setting: {censor!r}")

    needed_neural = selected - frozenset(RULE_ONLY_KINDS)
    missing = needed_neural - available_neural_kinds
    if missing:
        raise ValueError(f"Checkpoint span head does not support requested kind(s): {sorted(missing)}")
    return True, selected, use_custom


def _format_replacement(
    substr: str,
    kinds_in_group: set[str],
    style: str,
    mask_char: str,
) -> str:
    if style == "mask":
        return mask_char * len(substr)
    if style == "redact":
        return "[REDACTED]"
    if style == "label":
        if len(kinds_in_group) == 1:
            only = next(iter(kinds_in_group))
            return f"[{only.upper()}]"
        return "[REDACTED]"
    if style == "remove":
        return ""
    if style == "partial":
        if len(kinds_in_group) == 1:
            only = next(iter(kinds_in_group))
            # Uncertain or overlong model predictions can include other private
            # text. Reveal a suffix only within a recognizable email or number.
            if only == "email" and EMAIL.fullmatch(substr):
                local, _, domain = substr.partition("@")
                if len(local) >= 2 and domain:
                    return local[0] + (mask_char * (len(local) - 1)) + "@" + domain
            elif only == "phone" and re.fullmatch(r"\+?[\d ().-]+", substr):
                digits_pos = [i for i, c in enumerate(substr) if c.isdigit()]
                if len(digits_pos) >= 6:
                    keep_from = digits_pos[-2]
                    return "".join(
                        (mask_char if (i < keep_from and c.isdigit()) else c) for i, c in enumerate(substr)
                    )
        return mask_char * len(substr)
    raise ValueError(f"Unsupported censor_style: {style!r}")


def apply_replacements(
    text: str,
    active_spans: list[dict],
    *,
    style: str = "mask",
    censor_character: str = "*",
) -> str:
    if style not in REPLACEMENT_STYLES:
        raise ValueError(f"Unknown censor_style: {style!r}")
    if not isinstance(censor_character, str) or len(censor_character) != 1:
        raise ValueError("censor_character must be a single Unicode code point")
    if not active_spans:
        return text

    # Merge overlapping active ranges once (keeping adjacent ranges distinct!)
    ordered = sorted(active_spans, key=lambda s: (s["start"], s["end"]))
    groups: list[tuple[int, int, set[str]]] = []
    for sp in ordered:
        a, b = int(sp["start"]), int(sp["end"])
        if not (0 <= a < b <= len(text)):
            raise ValueError(f"Invalid span offsets [{a}, {b}) for len={len(text)}")
        if groups and a < groups[-1][1]:
            ga, gb, gk = groups[-1]
            groups[-1] = (
                ga,
                max(gb, b),
                gk | {sp["kind"], "overlap"} if style == "partial" else gk | {sp["kind"]},
            )
        else:
            groups.append((a, b, {sp["kind"]}))

    pieces: list[str] = []
    cursor = 0
    for a, b, gk in groups:
        pieces.append(text[cursor:a])
        pieces.append(_format_replacement(text[a:b], gk, style, censor_character))
        cursor = b
    pieces.append(text[cursor:])
    return "".join(pieces)


def _sequence(values, limit):
    if not isinstance(values, (list, tuple)) or len(values) > limit:
        raise ValueError("Invalid number or type of custom rules")
    if any(not isinstance(v, str) or not v.strip() or len(v) > 256 for v in values):
        raise ValueError("Each rule must be a nonempty string of at most 256 characters")
    return tuple(values)


def compile_custom(words, patterns):
    compiled = []
    import regex

    for i, word in enumerate(words):
        compiled.append(
            (
                f"word-{i}",
                regex.compile(r"(?<!\w)" + regex.escape(word) + r"(?!\w)", regex.I | regex.VERSION1),
            )
        )
    for i, expr in enumerate(patterns):
        # Avoid recursive, fuzzy and very large counted expressions.
        if (
            "(" in expr
            or ")" in expr
            or expr.count("{") > 4
            or re.search(r"\{[^}]*[a-zA-Z]|\{[^}]*\d{4,}", expr)
        ):
            raise ValueError("Unsupported pattern feature")
        try:
            pattern = regex.compile(expr, regex.VERSION1)
        except (regex.error, OverflowError, RecursionError):
            raise ValueError("Invalid censor pattern") from None
        if pattern.search("", timeout=0.02):
            raise ValueError("Censor patterns must consume characters")
        compiled.append((f"pattern-{i}", pattern))
    return tuple(compiled)


def match_custom(text, compiled):
    spans = []
    deadline = monotonic() + 0.2
    for rule, pattern in compiled:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError
        for match in pattern.finditer(text, timeout=remaining):
            if match.start() == match.end() or len(spans) >= 4096:
                raise ValueError("Invalid match or too many spans")
            spans.append({"kind": "custom", "start": match.start(), "end": match.end(), "rule_id": rule})
    return spans
