"""Offline contract checks using only synthetic observations and generated pixels."""

from __future__ import annotations

import asyncio
import io
import json

import pytest

from notsosafety import AsyncScanner, Batching, Checks, Policy, ScanInput, Scanner
from notsosafety.omni.artifacts import threshold_table
from notsosafety.omni.devices import DeviceError
from notsosafety.omni.media import Frame, MediaResult

PHISH = "text/scam/phishing"
GORE = "vision/violence/gore"


def scores(family, **values):
    return {key: values.get(key, 0.01) for key in threshold_table() if key.startswith(family + "/")}


def test_downscaled_image_uses_scored_pixels_and_respects_each_policy(monkeypatch):
    pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    from notsosafety import video

    monkeypatch.setattr(video, "MAX_DELIVERY_PIXELS", 10_000)
    monkeypatch.setattr(video, "OVERSIZED_IMAGE_MAX_SIDE", 80)
    stream = io.BytesIO()
    image.new("RGB", (240, 180), "teal").save(stream, "JPEG")
    seen = []

    def score(pixels):
        seen.append(pixels.tobytes())
        return scores("vision", **{GORE: 0.72, "vision/medium/photo": 0.9})

    with Scanner(checks=Checks.only("vision", "oversized_image"), local_files_only=True) as scanner:
        monkeypatch.setattr(scanner.models, "vision", score)
        policies = [
            Policy("permitted", thresholds={GORE: 0.95}),
            Policy("blocked", thresholds={GORE: 0.5}),
            Policy("hold", thresholds={GORE: 0.5}, actions={GORE: "review"}),
        ]
        results = scanner.scan_policies(stream, policies=policies, return_downscaled_image=True,
                                        downscale={"image_format": "png"})
        with image.open(io.BytesIO(results["permitted"].downscaled_image.buffer)) as png:
            assert png.size == (80, 60) and seen == [png.tobytes()]
        for name in ("blocked", "hold"):
            assert results[name].downscaled_image is None
            assert any(hit.label == GORE for hit in results[name].flagged)

        # Recheck the encoded pixels even when the JPEG and analysis frame
        # have identical dimensions. An additional finding withholds the copy.
        scores_by_pass = iter((0.2, 0.99))
        monkeypatch.setattr(scanner.models, "vision", lambda _: scores(
            "vision", **{GORE: next(scores_by_pass), "vision/medium/photo": 0.9}))
        blocked = scanner.scan(stream, policy=policies[0], return_downscaled_image=True)
        assert blocked.downscaled_image is None and blocked.media.downscaled_image_error == "rescan_failed"

        def failed(_):
            raise ValueError("unavailable")

        monkeypatch.setattr(scanner.models, "vision", failed)
        partial = scanner.scan(stream, return_downscaled_image=True)
        assert partial.errors and partial.downscaled_image is None


def test_batch_order_isolation_and_preflight(monkeypatch):
    with Scanner(checks=Checks.only("text"), local_files_only=True) as scanner:
        calls = []

        def single(text):
            if text == "broken":
                raise ValueError("input contents")
            return scores("text", **{PHISH: 0.5})

        def batch(values):
            calls.append(values)
            return [single(text) for text in values]

        monkeypatch.setattr(scanner.models, "text_batch", batch)
        monkeypatch.setattr(scanner.models, "text", single)
        with pytest.raises(ValueError):
            scanner.scan_batch([ScanInput(text="a"), ScanInput(text="b", policy="unknown")])
        assert not calls
        items = [
            ScanInput(text="first", thresholds={PHISH: 0.6}),
            ScanInput(text="broken"),
            ScanInput(text="last", thresholds={PHISH: 0.4}),
        ]
        results = scanner.scan_batch(items)
        assert calls[0] == ["first", "broken", "last"]
        assert [r.decision for r in results] == ["clear", "incomplete", "block"]
        assert "input contents" not in repr(results)


def test_async_collection_and_close(monkeypatch):
    async def run():
        scanner = Scanner(checks=Checks.only("text"), batching=Batching(max_wait_ms=200, max_items=3))
        calls = []

        def batch(values):
            calls.append(sorted(values))
            return [scores("text", **{PHISH: float(value)}) for value in values]

        monkeypatch.setattr(scanner.models, "text_batch", batch)
        async with AsyncScanner(scanner) as client:
            results = await asyncio.gather(*(client.scan(text=v) for v in ("0", "1", "0.01")))
            assert [result.decision for result in results] == ["clear", "block", "clear"]
        scanner.close()
        assert calls == [["0", "0.01", "1"]]

    asyncio.run(run())


def test_cancel_pending_row(monkeypatch):
    async def run():
        scanner = Scanner(checks=Checks.only("text"), batching=Batching(max_wait_ms=100))
        calls = []

        def predict(value):
            calls.append(value)
            return scores("text")

        monkeypatch.setattr(scanner.models, "text", predict)
        async with AsyncScanner(scanner) as client:
            task = asyncio.create_task(client.scan(text="cancelled"))
            await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert (await client.scan(text="kept")).decision == "clear"
        assert calls == ["kept"]

    asyncio.run(run())


@pytest.mark.parametrize("value,expected", [(0.399, "gated"), (0.4, "ran"), (0.9, "ran")])
def test_gated_transcription(monkeypatch, value, expected):
    seen = []

    def transcribe(samples, rate):
        seen.append((len(samples), rate))
        return [{"start_s": 0.0, "end_s": 0.9, "text": "spoken words"}]

    with Scanner(checks=Checks.only("whisper"), network="connected", transcriber=transcribe) as scanner:
        monkeypatch.setattr(
            scanner.media,
            "read",
            lambda data, kind, keys, **kw: MediaResult(
                "audio", pcm=range(16000), audio_duration_s=1, coverage=dict.fromkeys(keys, "ran")
            ),
        )
        monkeypatch.setattr(
            scanner.models, "audio", lambda _: [(0, 1, scores("audio", **{"audio/speech/present": value}))]
        )
        monkeypatch.setattr(scanner.models, "text", lambda _: scores("text", **{PHISH: 1.0}))
        audio = b"RIFF1234WAVE"
        assert scanner.scan(audio, disable={"audio_events"}).coverage.whisper.status == "disabled"
        assert scanner.scan(audio, disable={"whisper"}).coverage.whisper.status == "disabled"
        result = scanner.scan(audio)
        assert result.coverage.whisper.status == expected
        assert result.coverage.whisper.threshold == 0.4
        assert scanner.speech.model is None
        assert "spoken words" not in json.dumps(result.to_dict())
        if expected == "gated":
            assert not seen and result.decision == "clear"
        else:
            assert seen == [(16000, 16000)]
            assert result.flagged[0].source == "audio_asr"
            assert result.flagged[0].end_s == 0.9


def test_always_transcribe_without_classifier(monkeypatch):
    checks = Checks(audio_events=False, whisper="always", hazards=False)
    with Scanner(
        checks=checks, network="connected", transcriber=lambda *_: [{"text": "test", "start": 5, "end": -2}]
    ) as scanner:
        monkeypatch.setattr(
            scanner.media,
            "read",
            lambda *a, **kw: MediaResult(
                "audio", pcm=range(16000), audio_duration_s=1, coverage={"whisper": "ran"}
            ),
        )
        result = scanner.scan(b"RIFF1234WAVE", disable={"audio_events"})
        assert result.coverage.whisper.status == "error"
        assert result.coverage.audio_events.status == "disabled"
        assert "audio_events" not in scanner.plan()["artifacts"]
        assert scanner.plan(kind="image")["whisper"]["enabled"] is False


def test_early_stop_finishes_hazards_and_ocr(monkeypatch):
    image = pytest.importorskip("PIL.Image").new("RGB", (8, 8), "white")
    checks = Checks.only("vision", "ocr", "flashing_epilepsy")
    with Scanner(checks=checks) as scanner:
        frames = (Frame(0, 0, image), Frame(1, 1, image, "a readable warning"))
        monkeypatch.setattr(
            scanner.media,
            "read",
            lambda *a, **kw: MediaResult(
                "video",
                frames,
                coverage=dict.fromkeys(checks.enabled, "ran"),
                hazards={"hazard/flashing_epilepsy": {"timestamp_s": 1.0}},
            ),
        )
        monkeypatch.setattr(scanner.models, "vision", lambda _: scores("vision", **{GORE: 1.0}))
        monkeypatch.setattr(scanner.models, "text", lambda _: scores("text", **{PHISH: 1.0}))
        video = b"1234ftypisom"
        result = scanner.scan(video, stop_on_flag=True, return_flagged_frames=True)
        assert result.coverage.vision.status == "stopped" and result.coverage.vision.scored == 1
        assert result.coverage.ocr.frames_checked == 2
        assert [frame.frame for frame in result.flagged_frames] == [0, 1]
        assert "hazard/flashing_epilepsy" in result.hazards
        with pytest.raises(ValueError):
            scanner.scan_policies(video, policies=["strict"], stop_on_flag=True)


def test_explicit_provider_failure_propagates(monkeypatch):
    with Scanner(checks=Checks.only("text")) as scanner:

        def fail(_):
            raise DeviceError("provider failed")

        monkeypatch.setattr(scanner.models, "text", fail)
        with pytest.raises(DeviceError):
            scanner.scan(text="hello")


@pytest.mark.parametrize("selection", [True, "language", "privacy", "all", {"person"}, {"email"}])
def test_missing_neural_heads_rejected(selection):
    with pytest.raises(ValueError, match="span head"):
        Scanner(censor=selection)


def test_message_masking_and_rescan(monkeypatch):
    pytest.importorskip("regex")
    with Scanner(
        checks=Checks.only("text"),
        censor={"custom", "ip_address"},
        censor_words=["straße"],
        censor_patterns=[r"\bCASE-\d{3}\b"],
        rescan_censored=True,
    ) as scanner:
        calls = []

        def score(text):
            calls.append(text)
            return scores("text", **{PHISH: float("CASE" in text)})

        monkeypatch.setattr(scanner.models, "text", score)
        text = "🍎 STRASSE CASE-123 10.0.0.1"
        results = scanner.scan_policies(text=text, policies=["strict", "standard"], censor_style="label")
        assert len(calls) == 2
        for result in results.values():
            assert result.decision == "block"
            assert result.rescan.resolved == [PHISH]
            assert result.censored_text == "🍎 [CUSTOM] [CUSTOM] [IP_ADDRESS]"
            assert result.spans[0].start == 2
            assert "STRASSE" not in repr(result) and "CASE-123" not in json.dumps(result.to_dict())
        assert (
            scanner.scan(text=text, censor={"ip_address"}).censored_text == "🍎 STRASSE CASE-123 ********"
        )
        assert "censored_text" not in scanner.scan(text=text, censor=False).to_dict()
        assert scanner.scan(text=text).censored_text == "🍎 ******* ******** ********"
        with pytest.raises(ValueError):
            scanner.scan(text=text, censor_patterns=[".*"])
        failed = scanner.scan(text="ok", censor_patterns=[r"\b"])
        assert failed.coverage.censor.status == "error" and failed.decision == "incomplete"
        assert not {"spans", "censored_text", "censorship"}.intersection(failed.to_dict())


@pytest.mark.parametrize(
    "style,copy",
    [
        ("remove", ""),
        ("label", "[IP_ADDRESS]"),
        ("partial", "********"),
        ("redact", "[REDACTED]"),
        ("mask", "********"),
    ],
)
def test_rule_only_replacements(monkeypatch, style, copy):
    with Scanner(checks=Checks.only("text"), censor={"ip_address"}) as scanner:
        monkeypatch.setattr(scanner.models, "text", lambda _: scores("text"))
        assert scanner.scan(text="10.0.0.1", censor_style=style).censored_text == copy


@pytest.mark.parametrize("limits", [{"max_pending_bytes": 4}, {"max_pending_items": 1}])
def test_batch_capacity_includes_running_calls(monkeypatch, limits):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from notsosafety import BatchFull

    entered, release = Event(), Event()

    def blocking(text):
        entered.set()
        assert release.wait(5)
        return scores("text")

    config = Batching(max_items=1, **limits)
    with Scanner(checks=Checks.only("text"), batching=config) as scanner, ThreadPoolExecutor(1) as pool:
        monkeypatch.setattr(scanner.models, "text", blocking)
        job = pool.submit(scanner.scan, text="a")
        try:
            assert entered.wait(5)
            with pytest.raises(BatchFull):
                scanner.scan(text="b")
        finally:
            release.set()
        result = job.result(timeout=5)
        assert result.decision == "clear"
        assert all(
            0 <= result.timings[k] <= result.timings.total_ms
            for k in ("queue_ms", "collect_ms", "batch_score_ms")
        )
        assert scanner.scan(text="c").decision == "clear"


def test_admission_recovers_after_inference_exception_and_cancelled_flush(monkeypatch):
    from concurrent.futures import CancelledError
    from threading import Event

    config = Batching(max_items=1, max_pending_items=1)
    with Scanner(checks=Checks.only("text"), batching=config) as scanner:
        calls = []
        stop = Event()
        execute = scanner._execute

        def flush(rows):
            stop.set()
            return execute(rows)

        def fail(text):
            calls.append(text)
            raise DeviceError("not available")

        monkeypatch.setattr(scanner.models, "text", fail)
        monkeypatch.setattr(scanner, "_execute", flush)
        with pytest.raises(CancelledError):
            scanner._single(None, "skipped", scanner._base, {}, stop)
        monkeypatch.setattr(scanner, "_execute", execute)
        with pytest.raises(DeviceError):
            scanner.scan(text="failed")
        assert calls == ["failed"]
        monkeypatch.setattr(scanner.models, "text", lambda _: scores("text"))
        assert scanner.scan(text="recovered").decision == "clear"
        assert scanner._collector.pending_bytes == scanner._collector.pending_items == 0


def test_audio_batch_windows_across_recordings(monkeypatch):
    np = pytest.importorskip("numpy")
    from types import SimpleNamespace

    batches = []

    def windows(pcm, size):
        for offset in range(0, len(pcm), size):
            values = pcm[offset : offset + size]
            yield np.asarray(values), [(i, i + 1) for i in range(offset, offset + len(values))]

    def predict(mel):
        batches.append(mel.tolist())
        return mel

    model = SimpleNamespace(
        frontend=SimpleNamespace(batches=windows),
        predict=predict,
        named=lambda score: scores("audio", **{"audio/speech/present": float(score)}),
    )
    with Scanner(checks=Checks.only("audio_events")) as scanner:
        monkeypatch.setattr(scanner.models, "_get", lambda stage: model)

        def read(data, *a, **kw):
            pcm = [0.5] * 7 if data.endswith(b"a") else [0.1, 0.2, 0.3]
            return MediaResult(
                "audio", pcm=pcm, audio_duration_s=len(pcm), coverage={"audio_events": "ran"}
            )

        monkeypatch.setattr(scanner.media, "read", read)
        first, second = scanner.scan_batch([b"RIFF1234WAVEa", b"RIFF1234WAVEb"])
        assert batches == [[0.5] * 7 + [0.1], [0.2, 0.3]]
        assert [r.scores_worst["audio/speech/present"] for r in (first, second)] == [0.5, 0.3]
        assert all(not r.errors for r in (first, second))


def test_reports_device_per_text_length_group(monkeypatch):
    from types import SimpleNamespace

    from notsosafety.omni import models

    with Scanner(checks=Checks.only("text"), local_files_only=True) as scanner:

        def predict(*, input_ids, attention_mask):
            if len(input_ids) == 1:
                scanner.devices._record("text", "coreml", "fp16", None, 10)
            else:
                scanner.devices._record("text", "cpu", "int8", "shape_or_export_unqualified", 0)
            return [scores("text") for _ in input_ids]

        def batches(tokenizer, texts):
            assert texts == ["short", "longer example", "other"]
            yield [0, 2], [1, 2], None
            yield [1], [3], None

        fake = SimpleNamespace(tokenizer=None, predict=predict, named=lambda row: row)
        monkeypatch.setattr(scanner.models, "_get", lambda family: fake)
        monkeypatch.setattr(models, "_text_batches", batches)
        rows = scanner.scan_batch([ScanInput(text=x) for x in ("short", "longer example", "other")])
        assert [row.settings.device for row in rows] == ["cpu", "coreml", "cpu"]
        assert [row.settings.devices.text.precision for row in rows] == ["int8", "fp16", "int8"]
        assert rows[0].settings.devices.text.fallback_reason == "shape_or_export_unqualified"
        assert "fallback_reason" not in rows[1].settings.devices.text
