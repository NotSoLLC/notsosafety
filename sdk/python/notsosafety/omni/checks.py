"""Resolve requested checks before any imports of optional inference libraries."""

from __future__ import annotations

from dataclasses import dataclass

HAZARDS = frozenset({"client_crasher", "oversized_image", "flashing_epilepsy", "qr_code", "audio_jumpscare"})
MEDIA = HAZARDS | {"image_matching", "vision", "ocr", "audio_events", "whisper"}
DEFAULT = (MEDIA - {"whisper", "image_matching"}) | {"text", "qr_text", "file_safety", "documents", "secrets", "impersonation"}
OPT_IN = frozenset({"image_matching", "malware", "links", "whisper"})
SUPPORTED = DEFAULT | OPT_IN
PARENTS = {
    "audio": {"audio_events", "audio_jumpscare", "whisper"},
    "hazards": HAZARDS,
    "text": {"ocr", "qr_text", "whisper"},
    "qr_code": {"qr_text"},
}
FAMILY_CHECKS = {
    "vision": {"vision"},
    "text": {"text", "ocr", "qr_text", "whisper"},
    "audio": {"audio_events"},
    "ocr": {"ocr"},
}


def _names(values, valid):
    if isinstance(values, str):
        raise TypeError("Expected a collection of check names")
    values = set(values)
    for key in values:
        if key not in valid:
            raise ValueError(f"Unsupported check {key!r}. Choose from {', '.join(sorted(valid))}")
    return values


def _expand(names):
    names = _names(names, SUPPORTED | PARENTS.keys())
    if "hazards" in names:
        names.update(HAZARDS)
    if "audio" in names:
        names.add("audio_events")
    return names & SUPPORTED


@dataclass(frozen=True, init=False)
class Checks:
    enabled: frozenset[str]
    whisper_always: bool

    def __init__(self, **options):
        _names(options, SUPPORTED | PARENTS.keys() | {"whisper", "fusion"})
        enabled = set(DEFAULT)
        explicit_hazards = set()
        for key, value in options.items():
            if key == "hazards" and isinstance(value, (set, frozenset, list, tuple)):
                enabled.difference_update(HAZARDS)
                explicit_hazards = _names(value, HAZARDS)
                enabled.update(explicit_hazards)
                continue
            if key == "whisper" and value == "always":
                enabled.add("whisper")
                continue
            if not isinstance(value, bool):
                raise TypeError(f"{key} expects a boolean")
            if key == "fusion" and value:
                raise ValueError(f"{key} is not available with the current bundles")
            if key == "hazards":
                if not value:
                    enabled.difference_update(HAZARDS)
            elif key in SUPPORTED:
                if value:
                    enabled.add(key)
                else:
                    enabled.discard(key)
        for parent in ("audio", "text", "qr_code"):
            if options.get(parent) is False or (parent == "qr_code" and parent not in enabled):
                for child in PARENTS[parent]:
                    if options.get(child) or child in explicit_hazards:
                        raise ValueError(f"{child} requires {parent}")
                    enabled.discard(child)
        self._set(enabled, options.get("whisper") == "always")

    def _set(self, names, always=False):
        if "whisper" in names and not always and "audio_events" not in names:
            raise ValueError('Gated whisper requires audio_events. Use whisper="always" to skip the gate.')
        object.__setattr__(self, "whisper_always", always)
        if not names:
            raise ValueError("Select at least one check")
        object.__setattr__(self, "enabled", frozenset(names))

    @classmethod
    def only(cls, *names: str) -> Checks:
        enabled = _expand(names)
        if "qr_text" in enabled:
            enabled.add("qr_code")
        if "whisper" in enabled:
            enabled.add("audio_events")
        instance = cls.__new__(cls)
        instance._set(enabled)
        return instance

    def resolve(self, disable=()):
        disable = _names(disable, SUPPORTED | PARENTS.keys())
        excluded = _expand(disable)
        for parent in ("audio", "text", "qr_code"):
            if parent in disable or parent in excluded:
                excluded.update(PARENTS[parent])
        if "audio_events" in excluded and not self.whisper_always:
            excluded.add("whisper")
        return self.enabled - excluded


def families(enabled):
    return [family for family, needs in FAMILY_CHECKS.items() if needs & enabled]
