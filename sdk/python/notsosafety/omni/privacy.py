"""Local credential leak detection. No validation requests or secret values in results."""

from __future__ import annotations

import re

_PATTERNS = {
    "private_key": r"-----BEGIN (?:[A-Z0-9 ]{1,32} )?PRIVATE KEY-----",
    "discord_webhook": r"(?i:https?://(?:[a-z]+\.)?discord(?:app)?\.com/api/(?:v\d+/)?webhooks/\d{15,22}/)[\w-]{32,}",
    "discord_token": r"(?<![\w-])(?:[MNO][\w-]{22,28}\.[\w-]{6,7}\.[\w-]{25,50}|mfa\.[\w-]{60,100})(?![\w-])",
    "access_key_id": r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    "api_key": r"(?<![\w-])(?:sk-(?:proj-|ant-)?[a-zA-Z0-9_-]{24,}|(?:gh[pousr]_|github_pat_)[a-zA-Z0-9_]{30,}|AIza[\w-]{35}|xox[baprs]-[\w-]{20,}|sk_live_[a-zA-Z0-9]{16,})",
    "bot_token": r"(?<!\d)\d{8,12}:[a-zA-Z0-9_-]{35}(?![\w-])",
    "bearer": r"(?i:\bbearer[ \t]+)[a-zA-Z0-9_.~+/-]{16,}={0,2}|\beyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]{12,}",
    "credentials": r"(?i:\b(?:https?|ftp|postgres(?:ql)?|mysql|redis|mongodb(?:\+srv)?)://)[^\s/:@]{1,128}:[^\s/@]{3,256}@",
    "assignment": r"""(?i)\b(?:[\w]{1,32}_)?(?:api[_-]?key|access[_-]?token|bot[_-]?token|client[_-]?secret|secret[_-]?access[_-]?key|password|passwd|private[_-]?key)["']?\s{0,12}[:=]\s{0,12}["']?[^\s"'<>$\{\}]{8,256}""",
    "recovery_phrase": r"(?i)\b(?:(?:wallet|secret)\s+)?(?:seed|recovery|mnemonic)(?:\s+(?:phrase|words))?\s{0,8}[:=]\s{0,8}(?:[a-z]{2,12}[ ,\t\n]{1,4}){11,23}[a-z]{2,12}\b",
}
_RULES = [(kind, re.compile(pattern)) for kind, pattern in _PATTERNS.items()]


def location(stream):
    return {
        key: value
        for key, value in stream.items()
        if key
        in {
            "source",
            "frame",
            "timestamp_s",
            "start_s",
            "end_s",
            "entry",
            "page",
            "image",
            "part",
        }
    }


def check_secrets(streams):
    hits = []
    remaining = 1_000_000
    coverage = {"status": "ran", "matches": 0}
    for stream in streams:
        text = stream["text"]
        for kind, rule in _RULES:
            for match in rule.finditer(text, 0, remaining):
                if len(hits) >= 512:
                    return dict(coverage, status="error", reason="match_limit"), hits
                hits.append(
                    dict(
                        label="secrets/" + kind,
                        action="review"
                        if kind in {"assignment", "access_key_id"}
                        else "block",
                        start=match.start(),
                        end=match.end(),
                        **location(stream),
                    )
                )
                coverage["matches"] += 1
        remaining -= len(text)
        if remaining < 0:
            return dict(coverage, status="error", reason="text_limit"), hits
    return coverage, hits
