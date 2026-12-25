"""Local, synthetic provider fixtures only. No external submissions."""
import io
import json
import shutil
import zipfile

import httpx
import pytest

from notsosafety import Checks, PDQ, PhotoDNA, Scanner, pdq_fingerprint

Image = pytest.importorskip("PIL.Image")
requires_decoder = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
                                      reason="Needs a media decoder")


def picture():
    picture = Image.new("RGB", (160, 120), "grey")
    for i in range(8):
        picture.paste((4, 12, i * 30), (i * 20, i * 10, i * 20 + 15, 112))
    stream = io.BytesIO()
    picture.save(stream, "PNG")
    return picture, stream.getvalue()


def test_offline_isolation():
    with Scanner() as scanner:
        assert "image_matching" not in scanner.plan()["checks"]
    with pytest.raises(ValueError, match="at least one"):
        Scanner(checks=Checks.only("image_matching"))
    vendor = PhotoDNA("https://example.invalid/match", "hidden")
    assert "hidden" not in repr(vendor)
    for network in ("local", "offline"):
        with pytest.raises(ValueError, match="connected"):
            Scanner(network=network, checks=Checks.only("image_matching"), image_matchers={"cloud": vendor})
    with pytest.raises(ValueError):
        PhotoDNA("http://example.invalid", "hidden")
    with pytest.raises(ValueError):
        PDQ([], max_distance=20, min_quality=50)


@requires_decoder
def test_pdq_on_image_and_embedded_content():
    pytest.importorskip("pdqhash")
    image, data = picture()
    digest, quality = pdq_fingerprint(image)
    assert len(digest) == 64 and 0 <= quality <= 100
    neighbor = f"{int(digest, 16) ^ 1:064x}"
    assert PDQ([neighbor], max_distance=0, min_quality=0).match(image) == "no_match"
    options = {"local": PDQ([neighbor], max_distance=1, min_quality=0)}
    with Scanner(network="offline", checks=Checks.only("image_matching", "documents"),
                 image_matchers=options) as scanner:
        assert scanner.plan(kind="image")["image_matchers"] == ["local"]
        result = scanner.scan(data)
        assert result.decision == "review"
        assert result.coverage.image_matching.providers.local.matches == 1
        assert result.flagged[0].source == "image"
        assert digest not in json.dumps(result.to_dict())
        assert scanner.scan(data, disable=("image_matching",)).coverage.image_matching.status == "disabled"
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("sample.png", data)
        result = scanner.scan(archive.getvalue())
        assert result.decision == "review"
        assert result.flagged[0].source == "document_image"
        assert result.coverage.documents.images_checked == 1


@requires_decoder
def test_explicit_connected_provider(monkeypatch):
    _, data = picture()
    vendor = PhotoDNA("https://example.invalid/match", "hidden", max_rps=100)
    replies = [(200, {"Status": {"Code": 3000}, "IsMatch": True}),
               (200, {"Status": {"Code": 3000}, "IsMatch": False}),
               (200, {"Status": {"Code": 3000}}), (429, {}), (302, {})]

    def service(method, url, **options):
        from contextlib import nullcontext
        assert method == "POST" and url == vendor.endpoint
        assert options["headers"]["Ocp-Apim-Subscription-Key"] == "hidden"
        assert not options["follow_redirects"] and not options["trust_env"]
        assert options["content"].startswith(b"\xff\xd8")
        status, body = replies.pop(0)
        return nullcontext(httpx.Response(status, json=body))

    monkeypatch.setattr(httpx, "stream", service)
    with Scanner(network="connected", checks=Checks.only("image_matching"),
                 image_matchers={"approved": vendor}) as scanner:
        for expected in ("review", "clear", "incomplete", "incomplete", "incomplete"):
            result = scanner.scan(data)
            assert result.decision == expected
            assert "hidden" not in json.dumps(result.to_dict())
    assert not replies


@requires_decoder
def test_animation_and_provider_failure():
    image, _ = picture()
    stream = io.BytesIO()
    image.save(stream, "GIF", save_all=True, append_images=[image.rotate(180)], duration=180, loop=0)

    class Reference:
        def match(self, frame):
            return "no_match"

    class Broken:
        def match(self, frame):
            raise RuntimeError("secret")

    with Scanner(network="connected", checks=Checks.only("image_matching"),
                 image_matchers={"broken": Broken(), "other": Reference()}) as scanner:
        result = scanner.scan(stream.getvalue())
        assert result.decision == "incomplete"
        assert result.coverage.image_matching.providers.other.checked >= 2
        assert result.coverage.image_matching.providers.broken.errors == 1
        assert "secret" not in repr(result.errors)
