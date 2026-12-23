"""Opt-in display copies. A failed match pass never exposes the original message."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from ..censor_rules import (
    NEURAL_KINDS,
    _sequence,
    apply_replacements,
    compile_custom,
    exclude_plates,
    find_structured_rule_spans,
    match_custom,
    resolve_censor_selection,
)
from ..contact_rules import CONTACT_RULES, apply_contact_rules
from .result import Record
from .rules import Observation


@dataclass(frozen=True)
class Masking:
    censor: object = False
    censor_words: tuple = field(default=(), repr=False)
    censor_patterns: tuple = field(default=(), repr=False)
    contact_rules: tuple = ()
    censor_character: str = "*"
    censor_style: str = "mask"
    rescan_censored: bool = False
    available_neural_kinds: frozenset = field(default_factory=frozenset, repr=False)
    selected: frozenset = field(init=False)
    compiled: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if type(self.rescan_censored) is not bool:
            raise TypeError("rescan_censored must be a boolean")
        if isinstance(self.censor, (list, tuple, set)):
            object.__setattr__(self, "censor", frozenset(self.censor))
        if not isinstance(self.contact_rules, (list, tuple, set, frozenset)) or any(
            not isinstance(rule, str) or rule not in CONTACT_RULES for rule in self.contact_rules
        ):
            raise ValueError("Unsupported contact rule")
        object.__setattr__(self, "contact_rules", tuple(self.contact_rules))
        words = _sequence(self.censor_words, 128)
        patterns = _sequence(self.censor_patterns, 16)
        object.__setattr__(self, "censor_words", words)
        object.__setattr__(self, "censor_patterns", patterns)
        enabled, kinds, custom = resolve_censor_selection(
            self.censor,
            available_neural_kinds=self.available_neural_kinds,
            censor_words=words,
            censor_patterns=patterns,
        )
        if not enabled and self.rescan_censored:
            raise ValueError("rescan_censored requires masking")
        apply_replacements("", [], style=self.censor_style, censor_character=self.censor_character)
        object.__setattr__(self, "selected", kinds | ({"custom"} if custom else set()))
        compiled = compile_custom(words, patterns) if custom else ()
        object.__setattr__(self, "compiled", tuple(compiled))

    @property
    def neural(self):
        return bool(self.selected.intersection(NEURAL_KINDS))

    def override(self, options):
        if not options:
            return self
        opts = dict(options)
        selection = opts.get("censor", self.censor)
        exact = isinstance(selection, (list, tuple, set, frozenset))
        if selection is False or ("censor" in opts and exact and "custom" not in selection):
            opts.setdefault("censor_words", ())
            opts.setdefault("censor_patterns", ())
        if selection is False:
            opts.setdefault("rescan_censored", False)
        elif exact and (opts.get("censor_words") or opts.get("censor_patterns")):
            opts["censor"] = frozenset(selection) | {"custom"}
        return replace(self, **opts)

    def prepare(self, evidence, text):
        if not self.selected:
            return None
        evidence.coverage["censor"] = {"status": "not_applicable"}
        if text is None:
            return None
        if evidence.coverage.get("secrets", {}).get("status") == "error" or any(
            hit["label"].startswith("secrets/") and hit["source"] == "prompt" for hit in evidence.hits
        ):
            evidence.fail("censor", "sensitive_copy_withheld")
            return None
        if evidence.coverage["text"]["status"] == "error":
            evidence.fail("censor", "text_scoring_failed")
            return None
        neural = getattr(evidence, "neural_spans", None) if self.neural else []
        if neural is None:
            evidence.fail("censor", "span_inference_failed")
            return None
        try:
            neural = exclude_plates(text, neural)
            bypassed = [s for s in neural if s["kind"] not in self.selected]
            spans = apply_contact_rules(text, neural, kinds=self.selected, rules=self.contact_rules)
            spans.extend(find_structured_rule_spans(text, self.selected))
            spans.extend(match_custom(text, self.compiled))
            if len(spans) + len(bypassed) > 4096:
                raise ValueError("Too many spans")
            copy = apply_replacements(
                text, spans, style=self.censor_style, censor_character=self.censor_character
            )
        except (TimeoutError, ValueError, OverflowError):
            evidence.fail("censor", "masking_failed")
            return None
        evidence.coverage["censor"] = {"status": "ran"}
        spans.sort(key=lambda s: (s["start"], s["end"], s["kind"]))
        rescore = None
        if self.rescan_censored and copy.strip():
            try:
                rescore = Observation("prompt", evidence.client.models.text(copy))
            except Exception:  # noqa: BLE001 - this is an informational second pass
                rescore = None
        return copy, spans, rescore, bypassed

    def attach(self, result, prepared, rule, evidence):
        if prepared is None:
            return
        copy, spans, rescore, bypassed = prepared
        result.censored_text = copy
        result.spans = [Record(**span) for span in spans]
        audit = [Record(**s, censored=True) for s in spans]
        audit.extend(Record(**s, censored=False, reason="not_selected") for s in bypassed)
        result.censorship = Record(
            selected=sorted(self.selected),
            censored=sorted({s["kind"] for s in spans}),
            bypassed=sorted({s["kind"] for s in bypassed}),
            spans=sorted(audit, key=lambda s: (s.start, s.end, s.kind)),
        )
        if self.rescan_censored:
            if rescore is None:
                result.rescan = Record(status="error" if copy.strip() else "empty")
                return
            original = [o for o in evidence.observations if o.source == "prompt"]
            before = {hit["label"] for hit in rule.evaluate(original, {})}
            after = {hit["label"] for hit in rule.evaluate([rescore], {})}
            result.rescan = Record(
                status="ran",
                original_flagged=sorted(before),
                censored_flagged=sorted(after),
                resolved=sorted(before - after),
                remaining=sorted(before & after),
                newly_flagged=sorted(after - before),
            )
