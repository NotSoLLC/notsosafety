"""NotSoSafety SDK. Import the scanner only when its public API is requested."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .omni.antivirus import AntivirusSocket as AntivirusSocket
    from .omni.antivirus import MalwareProvider as MalwareProvider
    from .omni.antivirus import StreamingMalwareProvider as StreamingMalwareProvider
    from .omni.batching import BatchFull as BatchFull
    from .omni.batching import Batching as Batching
    from .omni.checks import Checks as Checks
    from .omni.client import AsyncScanner as AsyncScanner
    from .omni.client import ScanInput as ScanInput
    from .omni.client import Scanner as Scanner
    from .omni.downscale import DownscaleSettings as DownscaleSettings
    from .omni.files import ClamAV as ClamAV
    from .omni.files import FileLimits as FileLimits
    from .omni.matching import ImageMatcher as ImageMatcher
    from .omni.matching import PDQ as PDQ
    from .omni.matching import PhotoDNA as PhotoDNA
    from .omni.matching import pdq_fingerprint as pdq_fingerprint
    from .omni.remote import RemoteError as RemoteError
    from .omni.reputation import ReputationDatabase as ReputationDatabase
    from .omni.reputation import WebRisk as WebRisk
    from .omni.result import DownscaledImage as DownscaledImage
    from .omni.result import DownscaledMedia as DownscaledMedia
    from .omni.result import DownscaledVideo as DownscaledVideo
    from .omni.result import FlaggedFrame as FlaggedFrame
    from .omni.result import ScanResult as ScanResult
    from .omni.rules import Policy as Policy

_EXPORTS = {
    "AntivirusSocket": "antivirus",
    "MalwareProvider": "antivirus",
    "StreamingMalwareProvider": "antivirus",
    "AsyncScanner": "client",
    "BatchFull": "batching",
    "Batching": "batching",
    "Checks": "checks",
    "ClamAV": "files",
    "DownscaleSettings": "downscale",
    "DownscaledImage": "result",
    "DownscaledMedia": "result",
    "DownscaledVideo": "result",
    "FileLimits": "files",
    "FlaggedFrame": "result",
    "ImageMatcher": "matching",
    "PDQ": "matching",
    "PhotoDNA": "matching",
    "pdq_fingerprint": "matching",
    "Policy": "rules",
    "ReputationDatabase": "reputation",
    "WebRisk": "reputation",
    "RemoteError": "remote",
    "ScanInput": "client",
    "Scanner": "client",
    "ScanResult": "result",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(f".omni.{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value
