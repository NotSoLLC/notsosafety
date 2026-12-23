"""Optional structured-contact completion on original Unicode text."""

import re
from operator import itemgetter

CONTACT_RULES = frozenset({"email", "phone", "address"})

# Conventional addresses only. Bound the local part and individual domain labels.
EMAIL = re.compile(
    r"(?<![\w@.+%-])(?=[\w.+%-]{1,64}@)[\w+%-]+(?:\.[\w+%-]+)*@"
    r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}(?![\w@-]|\.\w)",
    re.IGNORECASE,
)

# Require a country prefix or parenthesized area code. Leave bare numeric IDs to the model.
PHONE = re.compile(
    r"(?<![\w+@#-])(?:"
    r"\+1[ .-]?(?:\([0-9]{3}\)|[0-9]{3})[ .-]?[0-9]{3}[ .-]?[0-9]{4}"
    r"|\([0-9]{3}\) [0-9]{3}-[0-9]{4}"
    r"|\+(?:34|351) [0-9]{3} [0-9]{3} [0-9]{3}"
    r"|\+52 [0-9]{2} [0-9]{4} [0-9]{4}"
    r"|(?:\+55 )?\([0-9]{2}\) [0-9]{4,5}-[0-9]{4}"
    r")(?![\w@-]|\.[0-9])"
)

# Only complete these broader formats around a model fragment of the same
# kind. Bound every group, preserve punctuation and never cross line breaks.
_PHONE_FRAGMENT = re.compile(
    r"(?<![\w+@#./-])(?:\+[1-9]\d{0,2}[ .-]?)?"
    r"(?:\(\d{1,5}\)[ .-]?|\d{1,5}[ .-])"
    r"(?:\d{1,5}[ .-]){0,3}\d{2,7}(?![\w@-]|\.\d)"
)
_NUMBER_CUE = re.compile(r"\b(?:id|order|invoice|tracking|version|plate|account|card|sku)[: #=.-]*$", re.IGNORECASE)
_WORD = r"[^\W\d_][^\W\d_’'-]{0,31}(?:[’'-][^\W\d_]{1,24})?"
_NAME = rf"{_WORD}(?: {_WORD}){{0,4}}"
_HOUSE = r"\d{1,5}[a-z]?"
_UNIT = (
    r"(?:,? (?:#\d{1,5}|(?:apt|unit|suite|local|ap|piso|bloco|flat|кв)\.? "
    r"(?:\d{1,5}[a-z]?|[a-z])|\d{1,3}º [a-z]))?"
)
_ADDRESS_FRAGMENT = re.compile(
    rf"(?<![\w@/-])(?:"
    rf"{_HOUSE} {_NAME} (?:st(?:reet)?|rd|road|ave(?:nue)?|ln|lane|dr(?:ive)?|blvd|boulevard|way|court|ct)"
    rf"|(?:rua|av\.?|avenida|travessa|calle|paseo|c/|via|viale|piazza|ul\.|ул\.|улица|jalan) "
    rf"{_NAME},? (?:[nд]\.? |no\.? )?{_HOUSE}"
    rf"|{_WORD}(?:straße|strasse|straat|laan|gasse|platz|weg) {_HOUSE}"
    rf"|(?-i:[A-ZÇĞİÖŞÜ]{_WORD}(?: [A-ZÇĞİÖŞÜ]{_WORD}){{0,2}}) (?:sokak|caddesi) no[:.]? {_HOUSE}"
    rf"|[가-힣]{{2,10}}(?:시|구) [가-힣]{{1,12}}(?:길|로) {_HOUSE}"
    rf"){_UNIT}(?!\w)"
    r"|(?<![一-鿿])[一-鿿]{1,8}市[一-鿿]{1,12}(?:路|街)\d{1,5}号"
    r"|(?<![一-鿿])[一-鿿]{1,8}市[一-鿿]{1,12}\d{1,3}丁目\d{1,4}番地",
    re.IGNORECASE,
)


def apply_contact_rules(text, spans, *, kinds, rules=()):
    """Filter thresholded, overlap-resolved spans to kinds and assist only by opt-in.

    Each rule requires inclusion in both kinds and rules. Street addresses
    and additional phone formats also require a matching model fragment.
    Use half-open Python string offsets. Pattern hits have method='pattern' and
    no model score. Their evidence holds any replaced fragments with original
    offsets and scores. Wider or crossing predictions stay intact. Mask the
    union of returned ranges. Never include evidence in aggregate reports.
    """
    if isinstance(kinds, str) or isinstance(rules, str):
        raise TypeError("Supply collections of kinds and rules")
    selected = frozenset(kinds)
    enabled = frozenset(rules)
    if enabled - CONTACT_RULES:
        raise ValueError("Unsupported contact rule")
    results = [s for s in spans if s["kind"] in selected]
    active = enabled & selected
    if not active:
        return results
    for kind, pattern in (("email", EMAIL), ("phone", PHONE)):
        if kind in active:
            results = _complete(text, results, kind, pattern)
    for kind, pattern in (("phone", _PHONE_FRAGMENT), ("address", _ADDRESS_FRAGMENT)):
        if kind in active:
            results = _complete(text, results, kind, pattern, require_fragment=True)
    return sorted(results, key=itemgetter("kind", "start", "end"))


def _complete(text, spans, kind, pattern, *, require_fragment=False):
    # Walk disjoint matches and sorted model predictions once. An earlier
    # prediction can cover multiple matches, so retain its furthest endpoint.
    predictions = sorted((s for s in spans if s["kind"] == kind), key=itemgetter("start"))
    if require_fragment and not predictions:
        return spans
    results = [s for s in spans if s["kind"] != kind]
    i = covered = 0
    for match in pattern.finditer(text):
        a, b = match.span()
        evidence = []
        complete = covered >= b
        while i < len(predictions) and predictions[i]["start"] < b:
            span = predictions[i]
            i += 1
            covered = max(covered, span["end"])
            if span["start"] <= a and span["end"] >= b:
                complete = True
            if a <= span["start"] and span["end"] <= b:
                evidence.append(span)
            else:
                results.append(span)
        if complete or (require_fragment and not _supported(text, kind, a, b, evidence)):
            results.extend(evidence)
            continue
        hit = {"kind": kind, "start": a, "end": b, "method": "pattern"}
        if evidence:
            hit["evidence"] = evidence
        results.append(hit)
    results.extend(predictions[i:])
    return results


def _supported(text, kind, a, b, evidence):
    # A previous pattern match never counts as independent model evidence.
    fragments = [text[s["start"] : s["end"]] for s in evidence if s.get("method") != "pattern"]
    if kind == "address":
        return any(sum(c.isalpha() for c in part) >= 2 for part in fragments)
    candidate = text[a:b]
    digits = sum(c.isdecimal() for c in candidate)
    if not 9 <= digits <= 15 or (candidate.startswith("+1") and digits != 11):
        return False
    if candidate.count(".") >= 3 or _NUMBER_CUE.search(text[max(0, a - 32) : a]):
        return False
    return any(sum(c.isdecimal() for c in part) >= 2 for part in fragments)
