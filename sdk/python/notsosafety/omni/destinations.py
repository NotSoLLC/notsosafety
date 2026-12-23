"""Local URL parsing and brand signals. No resolver, redirects or network client."""

from __future__ import annotations

import ipaddress
import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import urlsplit

import idna

# Include bare domains, but do not interpret the domain of an email as a link.
_TOKEN = re.compile(
    r"""(?ix)(?<![\w@.-])(?:https?://(?:\[[a-f0-9:.]+\]|[^\s<>"'\]\[(){}]+)"""
    r"""|(?:(?:[^\W_](?:(?:[^\W_]|-){0,61}[^\W_])?)[.。．｡])+(?:[a-z\u0080-\uffff]{2,63}|xn--[a-z0-9-]+)"""
    r"""|(?:[0-9]{1,3}\.){3}[0-9]{1,3})(?![\w@-])(?::\d{1,5})?(?:[/?#][^\s<>"'\]\[(){}]*)?"""
)
_MARKDOWN = re.compile(r"\[([^\]\n]{1,512})\]\(<?([^\s<>()]{1,4096})>?\)")
_DOTS = str.maketrans("。．｡", "...")
_LOOKALIKES = str.maketrans(
    {
        "а": "a",
        "е": "e",
        "і": "i",
        "с": "c",
        "о": "o",
        "р": "p",
        "ѕ": "s",
        "х": "x",
        "у": "y",
        "к": "k",
        "ɑ": "a",
        "ԁ": "d",
        "ɡ": "g",
        "ӏ": "l",
        "ο": "o",
        "ι": "i",
        "α": "a",
        "ν": "v",
        "0": "o",
        "1": "i",
        "3": "e",
        "5": "s",
        "4": "a",
        "7": "t",
    }
)
# Official domains are exceptions to this heuristic only, never to reputation checks.
_BRANDS = {
    "discord": (
        "discord.com",
        "discord.gg",
        "discordapp.com",
        "discordapp.net",
        "discord.gift",
        "discord.media",
        "discordstatus.com",
    ),
    "steam": ("steam.com", "steampowered.com", "steamcommunity.com", "steamstatic.com"),
    "steamcommunity": ("steamcommunity.com",),
    "microsoft": ("microsoft.com", "microsoftonline.com", "live.com"),
    "roblox": ("roblox.com",),
    "paypal": ("paypal.com", "paypal.me"),
    "coinbase": ("coinbase.com",),
    "binance": ("binance.com",),
    "google": ("google.com", "google.co.uk", "googleapis.com", "googleusercontent.com"),
    "github": ("github.com", "github.io", "githubusercontent.com"),
}
_LURE = re.compile(
    r"(?:login|auth|verify|support|gift|nitro|free|secure|wallet|claim|signin|bonus|account)"
)


@dataclass(frozen=True, repr=False)
class Destination:
    host: str
    path: str = "/"
    query: str = ""
    port: str = ""

    @property
    def authority(self):
        host = "[" + self.host + "]" if ":" in self.host else self.host
        return host + self.port

    @property
    def address(self):
        return self.authority + self.path + (("?" + self.query) if self.query else "")


def parse_url(value: str) -> Destination:
    """Strip userinfo and fragments. Preserve path case, query and non-default ports locally."""
    value = value.strip()
    if (
        not value
        or len(value) > 8192
        or "\\" in value
        or any(c.isspace() for c in value)
    ):
        raise ValueError("Invalid URL")
    has_scheme = re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", value)
    parsed = urlsplit(value if has_scheme else "https://" + value)
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise ValueError("Invalid authority")
    host = parsed.hostname.translate(_DOTS).rstrip(".")
    if ":" in host:
        if "%" in host:
            raise ValueError("Invalid IPv6")
        host = ipaddress.IPv6Address(host).compressed
    elif host.isascii() and re.fullmatch(r"[0-9.]+", host):
        host = str(ipaddress.IPv4Address(host))
    else:
        host = idna.encode(host, uts46=True, std3_rules=True).decode("ascii").lower()
    port = parsed.port
    suffix = (
        ""
        if port is None or port == (443 if parsed.scheme == "https" else 80)
        else f":{port}"
    )
    return Destination(host, parsed.path or "/", parsed.query, suffix)


def candidates(text):
    for match in _TOKEN.finditer(text):
        for token in re.split(r"[,;](?=https?://)", match.group(), flags=re.IGNORECASE):
            yield token.rstrip(".,;!?")


def _one_edit(a, b):
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    for i, char in enumerate(a):
        if char != b[i]:
            if len(a) < len(b):
                return a[i:] == b[i + 1 :]
            return a[i + 1 :] == b[i + 1 :] or (
                a[i : i + 2] == b[i : i + 2][::-1] and a[i + 2 :] == b[i + 2 :]
            )
    return len(a) != len(b)


def impersonates(host):
    if ":" in host:
        return False
    decoded = idna.decode(host).lower()
    skeleton = unicodedata.normalize("NFKC", decoded).translate(_LOOKALIKES)
    labels = skeleton.split(".")[:-1]
    for brand, domains in _BRANDS.items():
        if any(host == domain or host.endswith("." + domain) for domain in domains):
            continue
        for i, label in enumerate(labels):
            if label == brand or (brand == "paypal" and label == "paypai"):
                return True
            if brand in label and _LURE.search(label):
                return True
            if i == len(labels) - 1 and len(brand) >= 6 and _one_edit(label, brand):
                return True
    return False


def mismatched_display(text):
    for match in _MARKDOWN.finditer(text):
        shown, target = match.groups()
        if "." not in shown or not _TOKEN.fullmatch(shown):
            continue
        try:
            if parse_url(shown).host != parse_url(target).host:
                return True
        except ValueError:
            continue
    return False
