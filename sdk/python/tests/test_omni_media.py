"""CPU preview media regression tests, with local synthetic inputs and no weight downloads."""

from __future__ import annotations

import io
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from notsosafety.omni.media import Media


def _image_bytes(image):
    stream = io.BytesIO()
    image.save(stream, "PNG")
    return stream.getvalue()


def _png(width=160):
    image = pytest.importorskip("PIL.Image")
    return _image_bytes(image.new("RGB", (width, 150), "orange"))


def _animation(count=14):
    image = pytest.importorskip("PIL.Image")
    frames = [image.new("RGB", (64, 64), "black" if i % 2 else "white") for i in range(count)]
    stream = io.BytesIO()
    frames[0].save(stream, "GIF", save_all=True, append_images=frames[1:], duration=100)
    return stream.getvalue()


def _tone():
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(struct.pack("<hh", -4096, 8192) * 8000)
    return stream.getvalue()


def _video(tmp_path, *, sound=True, container="mp4"):
    if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
        pytest.skip("requires ffprobe and ffmpeg")
    path = tmp_path / f"clip.{container}"
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=128x72:duration=1:rate=10"]
    if sound:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=330:duration=1", "-c:a", "aac"]
    subprocess.run([*cmd, "-c:v", "mpeg4", "-y", str(path)], check=True, timeout=20)
    return path.read_bytes()


def _unexpected(*args, **kwargs):
    pytest.fail("unexpected execution of a disabled stage")


@pytest.mark.parametrize("sound", [True, False])
def test_downscaled_video_is_complete_and_rescanned(monkeypatch, tmp_path, sound):
    pytest.importorskip("numpy")
    pytest.importorskip("PIL.Image")
    payload = _video(tmp_path, sound=sound)
    from notsosafety import Checks, Scanner, video
    if "libx264" not in subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True):
        pytest.skip("requires libx264")
    checks = Checks.only("client_crasher", "audio_jumpscare")
    with Scanner(checks=checks, local_files_only=True, device="cpu") as scanner:
        assert scanner.scan(payload, return_downscaled_video=True).downscaled_video is None
        limits = {"max_video_long_side": 96, "max_video_short_side": 54}
        assert scanner.scan(payload).downscaled_video is None
        assert scanner.scan(payload, return_downscaled_media=True, return_downscaled_video=False).downscaled_media is None
        original_read = scanner.media.read
        reads = []

        def read(data, *args, **kwargs):
            reads.append(data)
            return original_read(data, *args, **kwargs)

        monkeypatch.setattr(scanner.media, "read", read)
        results = scanner.scan_policies(payload, policies=["strict", "standard"], return_downscaled_media=True, downscale=limits)
        result = results["standard"]
        output = result.downscaled_video
        assert output is not None and output is results["strict"].downscaled_video
        assert output is result.downscaled_media and result.downscaled_image is None
        assert "downscaled_media" not in result.to_dict()
        assert output.mime_type == "video/mp4" and output.has_audio is sound
        assert (output.width, output.height, output.duration_s) == (96, 54, 1)
        assert reads == [payload, output.buffer]
        assert result.settings.downscale.max_video_long_side == 96
        assert scanner.plan()["downscale"]["max_video_long_side"] == 1920
        for option, reason in [({"max_video_fps": 5}, "source_limit"), ({"max_video_bytes": 64}, "byte_limit_exceeded")]:
            limited = scanner.scan(payload, return_downscaled_media=True, downscale={**limits, **option})
            assert limited.downscaled_media is None and limited.media.downscaled_video_error == reason
        assert "buffer" not in json.dumps(result.to_dict()) and "buffer" not in repr(output)
        probe = video.detect_client_crasher(output.buffer)
        assert not probe.triggered and probe.metadata.frame_count == 10 and probe.metadata.codec == "h264"

        def reject_copy(data, *args, **kwargs):
            media = original_read(data, *args, **kwargs)
            if data != payload:
                media.hazards["hazard/client_crasher"] = {"reasons": ["corrupt_or_undecodable"]}
            return media

        monkeypatch.setattr(scanner.media, "read", reject_copy)
        withheld = scanner.scan(payload, return_downscaled_video=True, downscale=limits)
        assert withheld.decision == "clear" and withheld.downscaled_video is None
        assert withheld.media.downscaled_video_error == "rescan_failed"


@pytest.mark.parametrize("fmt,mime,codec,audio", [
    ("mp4", "video/mp4", "h264", "aac"),
    ("webm", "video/webm", "vp9", "opus"),
    ("mov", "video/quicktime", "h264", "aac"),
    ("mkv", "video/x-matroska", "h264", "aac"),
])
def test_video_format_quality_and_passthrough(tmp_path, fmt, mime, codec, audio):
    pytest.importorskip("numpy")
    pytest.importorskip("PIL.Image")
    from notsosafety import Checks, Scanner

    payload = _video(tmp_path)
    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True)
    required = ("libvpx-vp9", "libopus") if fmt == "webm" else ("libx264",)
    if any(name not in encoders for name in required):
        pytest.skip("missing video encoder")
    defaults = {"max_video_long_side": 96, "video_format": fmt, "video_quality": 90}
    with Scanner(checks=Checks.only("client_crasher", "file_safety", "audio_jumpscare"), device="cpu",
                 return_downscaled_media=True, downscale=defaults) as scanner:
        first = scanner.scan(payload)
        out = first.downscaled_video
        assert first.decision == "clear" and out is not None and out.mime_type == mime and out.has_audio
        assert first.to_dict()["downscaled_video"]["mime_type"] == mime
        assert (out.width, out.height) == (96, 54) and out.duration_s == pytest.approx(1, abs=0.03)
        path = tmp_path / f"resized.{fmt}"
        path.write_bytes(out.buffer)
        info = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_name,nb_read_frames",
            "-of", "json", str(path),
        ], timeout=10))
        assert [s["codec_name"] for s in info["streams"]] == [codec, audio]
        assert int(info["streams"][0]["nb_read_frames"]) == 10
        low = scanner.scan(payload, downscale={"video_quality": 10})
        assert len(low.downscaled_media.buffer) < len(out.buffer)
        assert low.settings.downscale.video_format == fmt and scanner.downscale.video_quality == 90
        # Changing format or quality alone never causes a transcode.
        assert scanner.scan(out.buffer, downscale={"video_format": "mp4", "video_quality": 42}).downscaled_media is None
        again = scanner.scan(out.buffer, downscale={
            "video_format": "passthrough", "video_quality": "passthrough", "max_video_long_side": 64,
        })
        assert again.downscaled_media.mime_type == mime and again.downscaled_media.width == 64
        assert again.downscaled_media.has_audio
        limited = scanner.scan(payload, downscale={"max_video_bytes": 1024})
        assert limited.downscaled_media is None and limited.media.downscaled_video_error == "byte_limit_exceeded"


def test_webm_uses_video_track_duration_and_rejects_partial_output(tmp_path, monkeypatch):
    from notsosafety import video
    from notsosafety.omni.video_output import DEFAULT_DOWNSCALE, _verify

    path = tmp_path / "resized.webm"
    path.write_bytes(b"\x1aE\xdf\xa3webm")
    meta = video.VideoMetadata(128, 72, 1, 10, 10, "vp9", "yuv420p", False)
    picture = {
        "codec_name": "vp9", "width": 96, "height": 54, "nb_read_packets": "10",
        "duration": "1.5", "tags": {"DURATION": "00:00:01.000"},
    }
    info = {"streams": [picture, {"codec_name": "opus", "nb_read_packets": "75"}], "format": {"duration": "1.5"}}
    errors = b""

    def probe(args, **kwargs):
        return subprocess.CompletedProcess(args, 0, json.dumps(info).encode(), errors)

    monkeypatch.setattr(subprocess, "run", probe)
    args = (path, meta, (96, 54), 10, True, DEFAULT_DOWNSCALE, "webm")
    assert _verify(*args).duration_s == 1
    errors = b"File ended prematurely"
    with pytest.raises(ValueError):
        _verify(*args)
    errors = b""
    picture["nb_read_packets"] = "5"
    with pytest.raises(ValueError):
        _verify(*args)


@pytest.mark.parametrize("code,expected", [(0, ("-fps_mode", "passthrough")), (1, ("-vsync", "0"))])
def test_frame_sync_probes_once_without_media(monkeypatch, code, expected):
    from notsosafety.omni.video_output import _frame_sync

    calls = []

    def probe(args, **kwargs):
        calls.append(args)
        assert kwargs["timeout"] > 0
        return subprocess.CompletedProcess(args, code)

    monkeypatch.setattr(subprocess, "run", probe)
    binary = f"test-ffmpeg-{code}"
    assert _frame_sync(binary) == _frame_sync(binary) == expected
    assert calls == [[binary, "-nostdin", "-v", "error", "-fps_mode", "passthrough", "-version"]]


def test_video_passthrough_uses_source_rate_and_respects_budget():
    pytest.importorskip("numpy")
    pytest.importorskip("PIL.Image")
    from notsosafety.omni.video_output import _encoding_options

    for fmt in ("mp4", "webm"):
        for quality, budget, expected in (("passthrough", 1500, 900), ("passthrough", 600, 600), (85, 1500, 1500)):
            options = _encoding_options(fmt, quality, budget, 900)
            assert options[options.index("-maxrate") + 1] == f"{expected}k"


def test_video_passthrough_falls_back_to_mp4_for_avi(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("PIL.Image")
    from notsosafety import Checks, Scanner

    # Stream-copying MP4 into AVI on FFmpeg 7 can advertise 600 fps, outside
    # the delivery limit. Encode the 10 fps source directly in its container.
    _video(tmp_path, sound=False, container="avi")
    if "libx264" not in subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True):
        pytest.skip("requires libx264")
    path = tmp_path / "clip.avi"
    with Scanner(checks=Checks.only("client_crasher", "file_safety"), device="cpu",
                 return_downscaled_media=True, downscale={"max_video_long_side": 96}) as scanner:
        result = scanner.scan(path)
        assert result.media.mime_type == "video/x-msvideo"
        output = result.downscaled_media
        assert output is not None, result.media
        assert output.mime_type == "video/mp4" and not output.has_audio
        assert output.duration_s == pytest.approx(1, abs=0.03)
        frames = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_entries", "stream=nb_read_frames", "-of", "json", "pipe:0",
        ], input=output.buffer, timeout=10)
        assert int(json.loads(frames)["streams"][0]["nb_read_frames"]) == 10


def test_video_output_limits_and_unsafe_sources(monkeypatch, tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("PIL.Image")
    from notsosafety import Checks, Scanner, video
    from notsosafety.omni import video_output

    meta = video.VideoMetadata(2160, 3840, 1, 10, 10, "h264", "yuv420p", False)
    assert video_output.target_size(meta) == (1920, 1080)
    payload = _video(tmp_path, sound=False)
    monkeypatch.setattr(video_output, "_encode", _unexpected)
    with Scanner(checks=Checks.only("client_crasher"), device="cpu",
                 downscale={"max_video_long_side": 96, "max_video_short_side": 54}) as scanner:
        with pytest.raises(TypeError, match="return_downscaled_video"):
            scanner.scan(payload, return_downscaled_video=1)
        monkeypatch.setattr(video_output, "_MAX_FRAMES", 5)
        result = scanner.scan(payload, return_downscaled_video=True)
        assert result.downscaled_video is None and result.media.downscaled_video_error == "source_limit"
        monkeypatch.setattr(video_output, "_MAX_FRAMES", 60)
        monkeypatch.setattr(video, "MAX_DELIVERY_PIXELS", 8_000)
        blocked = scanner.scan(payload, return_downscaled_video=True)
        assert blocked.hazards == ["hazard/client_crasher"] and blocked.downscaled_video is None


def test_no_selected_media_imports_no_decoders(monkeypatch):
    for module in ("numpy", "PIL", "cv2", "onnxruntime", "rapidocr", "zxingcpp"):
        monkeypatch.setitem(sys.modules, module, None)
    monkeypatch.setattr(subprocess, "run", _unexpected)
    assert Media().read(b"no media", "video", {"text", "file_safety"}).coverage == {}
    assert Media().read(b"no media", "audio", {"vision"}).coverage == {"vision": "not_applicable"}


def test_still_preserves_source_size_and_skips_disabled_paths(monkeypatch):
    pytest.importorskip("numpy")
    payload = _png(1800)
    from notsosafety import video

    monkeypatch.setattr(video, "_scan_flashing_and_scenes_path", _unexpected)
    monkeypatch.setattr(video, "is_nvdec_available", _unexpected)
    monkeypatch.setattr(video, "_probe_frame_count_and_stream", _unexpected)
    monkeypatch.setattr(Media, "warmup", _unexpected)
    monkeypatch.setattr(subprocess, "run", _unexpected)
    result = Media().read(payload, "image", {"vision", "flashing_epilepsy"})
    assert result.coverage == {"vision": "ran", "flashing_epilepsy": "not_applicable"}
    assert result.frames[0].image.size == (1800, 150)


def test_oversized_image_scanner_selection_and_original_dimensions(monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("PIL.Image")
    from notsosafety import Checks, Scanner, video

    assert "oversized_image" in Checks().enabled
    assert "oversized_image" not in Checks(hazards=False).enabled
    monkeypatch.setattr(video, "MAX_DELIVERY_PIXELS", 160 * 150)
    payload = _png(161)
    checks = Checks.only("client_crasher", "oversized_image")
    with Scanner(checks=checks, local_files_only=True, device="cpu") as scanner:
        assert scanner.plan(kind="image")["checks"] == ["client_crasher", "oversized_image"]
        assert scanner.plan(kind="animation")["checks"] == ["client_crasher"]
        assert scanner.plan(kind="video")["checks"] == ["client_crasher"]
        assert scanner.scan(_png(160)).decision == "clear"
        result = scanner.scan(payload)
        assert result.decision == "block"
        assert result.hazards == ["hazard/oversized_image"]
        assert result.coverage.client_crasher.detected is False
        assert result.coverage.oversized_image == {
            "status": "ran", "detected": True, "width": 161, "height": 150,
            "pixels": 161 * 150, "max_pixels": 160 * 150,
        }
        assert scanner.scan(payload, disable={"oversized_image"}).decision == "clear"
        assert scanner.scan(payload, disable={"client_crasher"}).hazards == result.hazards


@pytest.mark.parametrize("width,height,oversized,crasher", [
    (6000, 6000, False, False),
    (8192, 5464, True, False),
    (8192, 8192, True, False),
    (8193, 8192, False, True),
    (16385, 2400, False, True),
    (3300, 100, False, True),
])
def test_original_still_limits(width, height, oversized, crasher):
    pytest.importorskip("numpy")
    pytest.importorskip("PIL.Image")
    from notsosafety import video

    meta = video.VideoMetadata(width, height, 0, 1, 0, "jpeg", "RGB", False)
    reasons = video._check_metadata_bounds(meta)
    report = video.CrasherReport(bool(reasons), tuple(reasons), meta)
    assert report.triggered is crasher
    assert report.oversized_image is oversized


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_oversized_analysis_copy_even_without_size_reporting(monkeypatch, fmt):
    pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    from notsosafety import video

    monkeypatch.setattr(video, "MAX_DELIVERY_PIXELS", 24_000)
    monkeypatch.setattr(video, "OVERSIZED_IMAGE_MAX_SIDE", 128)
    stream = io.BytesIO()
    image.new("RGB", (384, 256), "orange").save(stream, fmt)
    payload = stream.getvalue()
    probe = video.detect_client_crasher(io.BytesIO(payload))
    assert probe.oversized_image and not probe.triggered
    for checks in ({"vision"}, {"vision", "oversized_image", "client_crasher"}):
        result = Media().read(payload, "image", checks)
        assert result.frames[0].image.size == (128, 85)
        assert set(result.hazards) == ({"hazard/oversized_image"} if "oversized_image" in checks else set())
    with image.open(io.BytesIO(payload)) as original:
        assert original.size == (384, 256)


def test_oversized_rejects_hard_limits_animation_and_truncated_pixels(monkeypatch):
    pytest.importorskip("numpy")
    gif = _animation(2)
    from notsosafety import video

    monkeypatch.setattr(video, "MAX_DELIVERY_PIXELS", 4_000)
    monkeypatch.setattr(video, "MAX_PIXELS", 24_000)
    monkeypatch.setattr(video, "_downscale_rgb", _unexpected)
    monkeypatch.setattr(video.ImageSequence, "Iterator", _unexpected)
    for payload, reason in [
        (_png(161), "extreme_dimensions"),
        (gif, "extreme_dimensions"),
        (_png(160)[:100], "corrupt_or_undecodable"),
    ]:
        probe = video.detect_client_crasher(io.BytesIO(payload))
        assert probe.triggered and not probe.oversized_image
        result = Media().read(payload, "image", {"oversized_image", "client_crasher"})
        assert result.hazards == {"hazard/client_crasher": {"reasons": [reason]}}
        assert result.coverage["oversized_image"] == "not_applicable"
    meta = video.VideoMetadata(100, 50, 1.0, 24, 24.0, "h264", "yuv420p", False)
    assert video._check_metadata_bounds(meta) == ["extreme_dimensions"]


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_return_downscaled_image_is_opt_in_and_preserves_pixels(monkeypatch, fmt):
    pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    from notsosafety import Checks, DownscaledImage, Scanner, video

    monkeypatch.setattr(video, "MAX_DELIVERY_PIXELS", 24_000)
    monkeypatch.setattr(video, "OVERSIZED_IMAGE_MAX_SIDE", 128)
    stream = io.BytesIO()
    original = image.new("RGB" if fmt == "JPEG" else "RGBA", (384, 256), "#5588ff80")
    exif = image.Exif()
    exif[274], exif[270] = 6, "private caption"
    original.save(stream, fmt, exif=exif, quality=81, subsampling=0)
    data = stream.getvalue()
    checks = Checks.only("client_crasher", "oversized_image")
    with Scanner(checks=checks, local_files_only=True, device="cpu") as scanner:
        normal = scanner.scan(data)
        assert normal.downscaled_media is None and "downscaled_image" not in normal.to_dict()
        assert scanner.scan(data, return_downscaled_media=True, return_downscaled_image=False).downscaled_media is None
        with pytest.raises(TypeError, match="return_downscaled_media"):
            scanner.scan(data, return_downscaled_media=1)
        assert scanner.scan(_png(), return_downscaled_image=True).downscaled_image is None
        assert scanner.scan(_animation(3), return_downscaled_image=True).downscaled_image is None
        assert scanner.scan(data, disable={"oversized_image"}, return_downscaled_image=True).downscaled_image is None
        with pytest.raises(TypeError, match="return_downscaled_image"):
            scanner.scan(data, return_downscaled_image=1)
        results = scanner.scan_policies(stream, policies=["standard", "strict"], return_downscaled_media=True)
        result = results["standard"]
        output = result.downscaled_image
        assert isinstance(output, DownscaledImage) and results["strict"].downscaled_image is output
        assert output is result.downscaled_media and result.downscaled_video is None
        assert "downscaled_media" not in result.to_dict()
        assert result.decision == normal.decision == "block" and result.flagged == normal.flagged
        assert result.to_dict()["downscaled_image"] == {"width": 85, "height": 128, "mime_type": f"image/{fmt.lower()}"}
        assert "buffer" not in json.dumps(result.to_dict()) and "buffer" not in repr(output)
        assert stream.getvalue() == data
        with image.open(io.BytesIO(output.buffer)) as resized:
            resized.load()
            assert resized.format == fmt and resized.size == (85, 128)
            assert not resized.getexif() and b"private caption" not in output.buffer
            if fmt == "JPEG":
                from PIL.JpegImagePlugin import get_sampling
                with image.open(io.BytesIO(data)) as source:
                    assert resized.quantization == source.quantization
                    assert get_sampling(resized) == get_sampling(source) == 0
            else:
                assert resized.getchannel("A").getextrema() == (128, 128)
                if fmt == "WEBP":
                    assert output.buffer[12:16] == b"VP8L"
        assert scanner.scan(output.buffer).decision == "clear"


def test_image_encoding_overrides_apply_only_when_resizing():
    pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    from notsosafety import Checks, Scanner

    payload = _image_bytes(image.new("RGBA", (320, 160), (50, 100, 150, 128)))
    with Scanner(
        checks=Checks.only("oversized_image", "file_safety"), device="cpu", local_files_only=True,
        return_downscaled_media=True, downscale={"max_image_side": 180, "image_format": "webp", "image_quality": 75},
    ) as scanner:
        assert scanner.scan(_png()).downscaled_media is None
        webp = scanner.scan(payload)
        assert webp.downscaled_media.mime_type == "image/webp"
        assert b"VP8 " in webp.downscaled_media.buffer
        with image.open(io.BytesIO(webp.downscaled_media.buffer)) as copy:
            assert copy.size == (180, 90) and copy.getchannel("A").getextrema() == (128, 128)
        lossless = scanner.scan(payload, downscale={"image_quality": "passthrough"})
        assert lossless.downscaled_media.buffer[12:16] == b"VP8L"
        png = scanner.scan(payload, downscale={"image_format": "passthrough"})
        assert png.downscaled_media.mime_type == "image/png"
        jpeg = scanner.scan(payload, downscale={"image_format": "jpeg", "image_quality": 91})
        assert jpeg.downscaled_media.mime_type == "image/jpeg"
        reference = io.BytesIO()
        image.new("RGB", (8, 8)).save(reference, "JPEG", quality=91)
        with image.open(io.BytesIO(jpeg.downscaled_media.buffer)) as copy, image.open(reference) as target:
            assert copy.quantization == target.quantization
            assert copy.mode == "RGB" and copy.getpixel((0, 0)) == pytest.approx((152, 177, 202), abs=3)
        assert scanner.scan(jpeg.downscaled_media.buffer).downscaled_media is None
        for fmt in ("jpeg", "webp"):
            failed = scanner.scan(payload, downscale={"image_format": fmt, "max_image_bytes": 12})
            assert failed.downscaled_media is None and failed.media.downscaled_image_error == "byte_limit_exceeded"
        assert scanner.scan(payload).downscaled_media == webp.downscaled_media


def test_image_encoding_fallbacks():
    pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    from notsosafety import Checks, Scanner

    payload = io.BytesIO()
    image.new("RGB", (160, 120), "blue").save(payload, "BMP")
    with Scanner(checks=Checks.only("oversized_image"), return_downscaled_media=True,
                 downscale={"max_image_side": 80}, device="cpu") as scanner:
        assert scanner.scan(payload).downscaled_media.mime_type == "image/png"
        jpeg = scanner.scan(payload, downscale={"image_format": "jpeg"}).downscaled_media
        explicit = scanner.scan(payload, downscale={"image_format": "jpeg", "image_quality": 90})
        assert jpeg is not None and jpeg == explicit.downscaled_media


def test_configurable_image_size_preserves_clear_decision_and_rescans(monkeypatch):
    pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    from notsosafety import Checks, DownscaleSettings, Scanner

    payload = _image_bytes(image.effect_noise((480, 320), 75).convert("RGB"))
    with Scanner(
        checks=Checks.only("client_crasher", "oversized_image"),
        return_downscaled_media=True, downscale=DownscaleSettings(max_image_side=240),
        device="cpu", local_files_only=True,
    ) as scanner:
        assert scanner.scan(payload, return_downscaled_media=False).downscaled_media is None
        assert scanner.scan_batch([payload])[0].downscaled_media is None
        first = scanner.scan(payload)
        assert first.decision == "clear" and first.hazards == []
        assert (first.downscaled_media.width, first.downscaled_media.height) == (240, 160)
        assert scanner.scan(first.downscaled_media.buffer).downscaled_media is None
        fitted = scanner.scan(payload, downscale={"max_image_bytes": 12_000})
        assert len(fitted.downscaled_media.buffer) <= 12_000 and fitted.downscaled_media.width < 240
        assert fitted.settings.downscale.max_image_side == 240
        assert fitted.settings.downscale.max_image_bytes == 12_000
        assert scanner.scan(payload).downscaled_media.width == 240
        small = scanner.scan(payload, downscale={"max_image_bytes": 32})
        assert small.downscaled_media is None and small.media.downscaled_image_error == "byte_limit_exceeded"

        original = scanner.media.read

        def fail_copy(data, *args, **kwargs):
            if data != payload:
                raise ValueError("invalid copy")
            return original(data, *args, **kwargs)

        monkeypatch.setattr(scanner.media, "read", fail_copy)
        failed = scanner.scan(payload)
        assert failed.downscaled_media is None and failed.media.downscaled_image_error == "rescan_failed"


def test_downscaled_output_withheld_on_decode_or_encoding_failure(monkeypatch):
    pytest.importorskip("numpy")
    payload = _png(200)
    gif = _animation(2)
    from notsosafety import Checks, Scanner, video
    from notsosafety.omni import result

    monkeypatch.setattr(video, "MAX_DELIVERY_PIXELS", 4000)
    monkeypatch.setattr(video, "OVERSIZED_IMAGE_MAX_SIDE", 60)
    monkeypatch.setattr(result, "MAX_DOWNSCALED_BYTES", 32)
    with Scanner(checks=Checks.only("oversized_image", "client_crasher"), device="cpu") as scanner:
        for data in (payload[:100], gif):
            blocked = scanner.scan(data, return_downscaled_image=True)
            assert blocked.hazards == ["hazard/client_crasher"] and blocked.downscaled_image is None
        limited = scanner.scan(payload, return_downscaled_image=True)
        assert limited.decision == "block" and limited.downscaled_image is None
        assert limited.errors == [{"stage": "downscaled_image", "reason": "byte_limit_exceeded"}]
        monkeypatch.setattr(video, "MAX_PIXELS", 20_000)
        rejected = scanner.scan(payload, return_downscaled_image=True)
        assert rejected.hazards == ["hazard/client_crasher"] and rejected.downscaled_image is None


def _moving_image(fmt, *, loop=2, poster=False):
    image = pytest.importorskip("PIL.Image")
    draw = pytest.importorskip("PIL.ImageDraw")
    frames = []
    for i in range(4):
        frame = image.new("RGBA", (160, 100))
        draw.Draw(frame).ellipse((8 + i * 32, 20, 30 + i * 32, 80),
                                 fill=(85, 119, 238, 255 if fmt == "GIF" else 160))
        frames.append(frame)
    if poster:
        frames.insert(0, image.new("RGBA", (160, 100), "orange"))
    stream = io.BytesIO()
    options = {"loop": loop} if loop is not None else {}
    frames[0].save(stream, fmt, save_all=True, append_images=frames[1:], lossless=True, default_image=poster,
                   disposal=2 if fmt == "GIF" else 0, duration=[50, 80, 150, 170], comment=b"private", **options)
    return stream.getvalue()


@pytest.mark.parametrize("fmt,loop,poster", [
    ("GIF", None, False), ("GIF", 0, False), ("GIF", 2, False),
    ("WEBP", 3, False), ("PNG", 2, False), ("PNG", 0, True),
])
def test_animation_preserves_frames_timing_transparency_and_loop(fmt, loop, poster):
    pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    from notsosafety import Checks, Scanner

    data = _moving_image(fmt, loop=loop, poster=poster)
    checks = Checks.only("client_crasher", "file_safety", "flashing_epilepsy", "oversized_image")
    with Scanner(checks=checks, device="cpu", downscale={"max_image_side": 80}) as scanner:
        assert scanner.scan(data).downscaled_media is None
        assert scanner.scan(data, return_downscaled_media=True, return_downscaled_image=False).downscaled_media is None
        assert scanner.scan(data, return_downscaled_media=True, disable={"client_crasher"}).downscaled_media is None
        scans = scanner.scan_policies(data, policies=["standard", "strict"], max_frames=2, return_downscaled_media=True)
        result = scans["standard"]
        out = result.downscaled_image
        assert result.decision == "clear" and result.media.kind == "animation"
        assert result.media.duration_s == pytest.approx(0.45)
        assert out is result.downscaled_media and out is scans["strict"].downscaled_media
        assert out.mime_type == f"image/{fmt.lower()}" and (out.width, out.height) == (80, 50)
        assert b"private" not in out.buffer and "buffer" not in json.dumps(result.to_dict())
        assert scanner.scan(out.buffer, return_downscaled_image=True).downscaled_media is None
        with image.open(io.BytesIO(out.buffer)) as copy:
            assert copy.n_frames == result.media.frame_count == 4 + poster and copy.info.get("loop") == loop
            assert bool(copy.info.get("default_image")) == poster
            for i, delay in enumerate((50, 80, 150, 170)):
                copy.seek(i + poster)
                frame = copy.convert("RGBA")
                assert copy.info["duration"] == delay
                assert frame.getpixel((i * 16 + 9, 25))[3] == pytest.approx(255 if fmt == "GIF" else 160, abs=2)
                assert frame.getpixel((((i + 3) % 4) * 16 + 9, 25))[3] == 0


def test_animation_encoding_preferences_and_limits(monkeypatch):
    pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    from notsosafety import Checks, Scanner
    from notsosafety.omni import animation_output

    data = _moving_image("GIF")
    with Scanner(checks=Checks.only("client_crasher", "flashing_epilepsy"), return_downscaled_media=True,
                 device="cpu", downscale={"max_image_side": 80, "image_format": "jpeg"}) as scanner:
        assert scanner.scan(data).downscaled_media.mime_type == "image/gif"
        assert scanner.scan(data, downscale={"max_image_side": 160, "image_format": "webp"}).downscaled_media is None
        for fmt in ("webp", "png"):
            out = scanner.scan(data, downscale={"image_format": fmt, "image_quality": 70}).downscaled_media
            with image.open(io.BytesIO(out.buffer)) as copy:
                assert copy.format == fmt.upper() and copy.n_frames == 4 and copy.info["loop"] == 3
        small = scanner.scan(data, downscale={"max_image_side": 160, "max_image_bytes": 700})
        assert small.downscaled_media.width < 160 and len(small.downscaled_media.buffer) <= 700
        limited = scanner.scan(data, downscale={"max_image_bytes": 12})
        assert limited.downscaled_media is None and limited.media.downscaled_image_error == "byte_limit_exceeded"
        flashing = scanner.scan(_animation(), downscale={"max_image_side": 32})
        assert "hazard/flashing_epilepsy" in flashing.hazards and flashing.downscaled_media is None
        monkeypatch.setattr(animation_output, "MAX_ANIMATION_FRAMES", 3)
        over = scanner.scan(data)
        assert over.downscaled_media is None and over.media.downscaled_image_error == "source_limit"


def test_animation_output_rescans_and_withholds_unsafe_copies(monkeypatch):
    pytest.importorskip("numpy")
    from notsosafety import Checks, Scanner, video
    from notsosafety.omni import animation_output

    data = _moving_image("GIF")
    with Scanner(checks=Checks.only("client_crasher"), device="cpu", return_downscaled_media=True,
                 downscale={"max_image_side": 80}) as scanner:
        original = scanner.media.read

        def reject_copy(payload, *args, **kwargs):
            result = original(payload, *args, **kwargs)
            if payload != data:
                result.hazards["hazard/client_crasher"] = {"reasons": ["corrupt_or_undecodable"]}
            return result

        monkeypatch.setattr(scanner.media, "read", reject_copy)
        rejected = scanner.scan(data)
        assert rejected.decision == "clear" and rejected.downscaled_media is None
        assert rejected.media.downscaled_image_error == "rescan_failed"
        monkeypatch.setattr(animation_output, "resize_animation", _unexpected)
        monkeypatch.setattr(video, "MAX_DELIVERY_PIXELS", 10_000)
        blocked = scanner.scan(data)
        assert blocked.hazards == ["hazard/client_crasher"] and blocked.downscaled_media is None


def test_animation_without_flash_still_selects_scenes(monkeypatch):
    pytest.importorskip("numpy")
    gif = _animation(3)
    from notsosafety import video

    monkeypatch.setattr(video, "_tile_flash_stats", _unexpected)
    result = Media().read(gif, "image", {"vision"}, max_frames=3)
    assert result.kind == "animation"
    assert [frame.timestamp_s for frame in result.frames] == pytest.approx([0, 0.1, 0.2])
    assert [frame.image.getpixel((0, 0))[0] for frame in result.frames] == [255, 0, 255]
    assert not result.hazards


def test_flash_only_skips_classifier_frames(monkeypatch):
    pytest.importorskip("numpy")
    gif = _animation()
    from notsosafety import video

    monkeypatch.setattr(video, "_extract_video_frames", _unexpected)
    result = Media().read(gif, "animation", {"flashing_epilepsy"})
    assert result.hazards["hazard/flashing_epilepsy"]["flashes_per_second"] > 3
    assert result.coverage == {"flashing_epilepsy": "ran"}
    assert result.frames == ()


def test_bad_input_and_mandatory_bounds(monkeypatch):
    pytest.importorskip("numpy")
    payload = _png()
    from notsosafety import video

    monkeypatch.setattr(video, "MAX_PIXELS", 1000)
    monkeypatch.setattr(video, "_downscale_rgb", _unexpected)
    with pytest.raises(ValueError, match="decoder limits"):
        Media().read(payload, "image", {"vision"})
    rejected = Media().read(payload, "image", {"vision", "client_crasher"})
    assert rejected.hazards == {"hazard/client_crasher": {"reasons": ["extreme_dimensions"]}}
    assert rejected.coverage == {"vision": "error", "client_crasher": "ran"}
    malformed = Media().read(b"\x89PNG\r\n\x1a\n", "image", {"client_crasher"})
    assert malformed.hazards["hazard/client_crasher"]["reasons"] == ["corrupt_or_undecodable"]


def test_ocr_local_models_and_threads_without_qr(monkeypatch):
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")
    from PIL import Image, ImageDraw, ImageFont

    from notsosafety import ocr

    monkeypatch.setattr(ocr, "decode_qr_codes", _unexpected)
    monkeypatch.setattr(socket.socket, "connect", _unexpected)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    image = Image.new("RGB", (560, 128), "white")
    ImageDraw.Draw(image).text((30, 24), "HELLO WORLD", font=ImageFont.load_default(size=48), fill="black")
    payload = _image_bytes(image)
    media = Media()
    media.prefetch()
    assert media._engine is None
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: media.read(payload, "image", {"ocr"}), range(2)))
    for result in results:
        assert result.coverage == {"ocr": "ran"}
        assert "HELLO" in result.frames[0].ocr_text.upper()
        assert "HELLO" not in repr(result)
    assert "OMP_NUM_THREADS" not in os.environ and "CUDA_VISIBLE_DEVICES" not in os.environ
    media.close()
    assert media._engine is None


def test_qr_without_ocr_and_missing_decoder(monkeypatch):
    np = pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    zxing = pytest.importorskip("zxingcpp")
    if not hasattr(zxing, "create_barcode"):
        pytest.skip("needs QR generation bindings")
    monkeypatch.setattr(Media, "warmup", _unexpected)
    url = "https://example.invalid/test"
    code = zxing.create_barcode(url, zxing.BarcodeFormat.QRCode)
    pixels = np.asarray(zxing.write_barcode_to_image(code, scale=5, add_quiet_zones=True))
    data = _image_bytes(image.fromarray(pixels))
    result = Media().read(data, "image", {"qr_code"})
    assert result.frames[0].qr_payloads == (url,)
    assert result.hazards["hazard/qr_code"] == {"frame": 0, "timestamp_s": 0}
    assert url not in repr(result)
    monkeypatch.setitem(sys.modules, "zxingcpp", None)
    monkeypatch.setitem(sys.modules, "cv2", None)
    missing = Media().read(data, "image", {"qr_code", "vision"})
    assert missing.coverage == {"vision": "ran", "qr_code": "error"}
    assert missing.errors == {"qr_code": "qr_dependency_missing"}


def test_audio_decoded_once_and_bounded(monkeypatch):
    np = pytest.importorskip("numpy")
    from notsosafety import audio_dsp

    calls = []
    original = audio_dsp.decode_audio_pcm

    def decode(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(audio_dsp, "decode_audio_pcm", decode)
    monkeypatch.setattr(audio_dsp, "_decode_via_ffmpeg", _unexpected)
    media = Media()
    result = media.read(_tone(), "audio", {"audio_events", "audio_jumpscare"})
    assert len(calls) == 1
    assert result.pcm.shape == (16000,) and result.pcm.dtype == np.float32
    np.testing.assert_allclose(result.pcm, 0.0625)
    assert result.coverage == {"audio_events": "ran", "audio_jumpscare": "ran"}
    monkeypatch.setattr(audio_dsp, "DEFAULT_MAX_SECONDS", 0.5)
    cut = media.read(_tone(), "audio", {"audio_events"})
    assert cut.errors == {"audio_events": "audio_duration_limit"}
    assert cut.pcm is None
    malformed = media.read(_tone()[:-1], "audio", {"audio_events"})
    assert malformed.coverage == {"audio_events": "error"}


def test_real_video_frames_audio_and_cleanup(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    video = _video(tmp_path)
    from notsosafety.omni import media

    original = media._has_audio
    paths = []

    def has_audio(path):
        paths.append(Path(path))
        return original(path)

    monkeypatch.setattr(media, "_has_audio", has_audio)
    monkeypatch.setitem(sys.modules, "cv2", None)
    result = Media().read(video, "video", {"vision", "audio_events", "client_crasher"}, max_frames=3)
    assert result.coverage == {"vision": "ran", "audio_events": "ran", "client_crasher": "ran"}
    assert len(result.frames) == 3 and result.frames[0].timestamp_s == 0.0
    assert result.frames[-1].timestamp_s >= 0.9 and result.audio_duration_s > 0.9
    assert len(paths) == 1 and not paths[0].exists()


def test_video_independent_audio_and_missing_track(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    video = _video(tmp_path, sound=False)
    from notsosafety import audio_dsp
    from notsosafety import video as sampling

    monkeypatch.setattr(audio_dsp, "decode_audio_pcm", _unexpected)
    monkeypatch.setattr(sampling, "sample_video_frames", _unexpected)
    result = Media().read(video, "video", {"audio_events", "audio_jumpscare"})
    assert result.coverage == {"audio_events": "not_applicable", "audio_jumpscare": "not_applicable"}
    assert result.pcm is None and not result.frames
