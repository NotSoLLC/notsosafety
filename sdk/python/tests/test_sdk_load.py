"""Admission, concurrent routing and cooperative cancellation without network I/O."""

from __future__ import annotations

import asyncio
import json
import runpy
import subprocess
import sys
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from notsosafety import AsyncScanner, BatchFull, Batching, Checks, ScanInput, Scanner
from notsosafety.omni.artifacts import threshold_table
from notsosafety.omni.media import Frame, MediaResult


def scores(family):
    return {key: 0.01 for key in threshold_table() if key.startswith(family + "/")}


@pytest.fixture
def benchmark():
    project = Path(__file__).resolve().parents[1]
    root = project.parents[1] if project.parts[-2:] == ("sdk", "python") else project
    return runpy.run_path(str(root / "scripts/benchmark_sdk_load.py"))


def test_linux_load_memory_without_procps(monkeypatch, benchmark):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(subprocess, "check_output", lambda *_: pytest.fail("ps unavailable"))
    monkeypatch.setattr(Path, "read_bytes", lambda _: b"VmSize:\t8192 kB\nVmRSS:\t3584 kB\n")
    assert benchmark["rss_mib"]() == 3.5
    monkeypatch.setattr(Path, "read_bytes", lambda _: b"VmSize:\t8192 kB\n")
    assert benchmark["rss_mib"]() is None


def routes(device):
    return {
        stage: {
            "requested": device,
            "device": device,
            "provider": "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider",
            "precision": "fp32",
            **({"assigned_compute_nodes": 3} if device == "cuda" else {}),
        }
        for stage in ("text", "vision", "audio_events", "ocr.detection", "ocr.orientation", "ocr.recognition")
    }


@pytest.mark.parametrize(
    "change",
    [
        {"device": "cpu"},
        {"requested": "auto"},
        {"provider": "CPUExecutionProvider"},
        {"fallback_reason": "gpu_queue_busy"},
        {"routes": [{"device": "cpu"}]},
        {"assigned_compute_nodes": None},
        {"assigned_compute_nodes": True},
        {"assigned_compute_nodes": 0},
        {"assigned_compute_nodes": -1},
    ],
)
def test_load_requires_explicit_cuda_compute_on_every_stage(benchmark, change):
    placed = benchmark["placed"]
    gpu = routes("cuda")
    assert placed(gpu, "cuda")
    assert not placed(routes("cpu"), "cuda")
    assert not placed({"text": gpu["text"]}, "cuda")
    gpu["ocr.orientation"].update(change)
    assert not placed(gpu, "cuda")


def test_prompt_replay_detects_provider_change_with_identical_scores(benchmark):
    def response(device):
        return SimpleNamespace(
            decision="clear",
            coverage={},
            media={},
            hazards=[],
            by_source={},
            scores_worst={},
            flagged=[],
            errors=[],
            settings=SimpleNamespace(devices={"text": routes(device)["text"]}),
            timings=SimpleNamespace(queue_ms=1),
        )

    async def scan(**kwargs):
        return response("cpu")

    expected = [benchmark["stabilize"](response("cuda"))]
    result = asyncio.run(
        benchmark["probe"](SimpleNamespace(scan=scan), expected, [ScanInput(text="sample")], 1, 1)
    )
    assert result["changed_results"] == 1
    assert not result["failures"]


def test_sustained_metrics_keep_aggregate_counts(benchmark):
    traffic = benchmark["Traffic"]()
    for i in range(10000):
        traffic.record(4.501 if i < 9750 else 1050.125, 0.125, i == 1, i == 2, i < 10, 32)
    assert len(traffic) == 10000
    assert len(traffic.latency.bins) == 2
    assert len(traffic.queue.bins) == 1
    assert traffic.media_bytes == 320000
    assert traffic.overlap == 10
    result = traffic.stats(100)
    assert result["per_second_including_drain"] == 100
    assert result["changed"] == result["errors"] == 1
    assert result["latency"] == {
        "median_ms": 4.5, "p95_ms": 4.5, "p99_ms": 1050, "max_ms": round(1050.125, 2)
    }


@pytest.mark.parametrize("n", [1, 2, 3, 20, 100, 101])
def test_sustained_quantiles_match_sample_ranks(benchmark, n):
    observations = [float((i * 7) % 11) for i in range(n)]
    timings = benchmark["Timings"]()
    for value in observations:
        timings.add(value)
    assert timings.summary() == benchmark["summary"](observations)


def test_rounded_latency_bin_cannot_exceed_observed_maximum(benchmark):
    timings = benchmark["Timings"]()
    timings.add(5269.64)
    assert set(timings.summary().values()) == {5269.64}


def test_extended_soak_arguments(benchmark, monkeypatch, tmp_path):
    main = benchmark["main"]
    monkeypatch.setitem(main.__globals__, "configuration", lambda args: {})

    async def record(args, result):
        result.update(passed=True, duration=args.soak_seconds, waves=args.waves, progress=args.progress)

    monkeypatch.setitem(main.__globals__, "benchmark", record)
    path = tmp_path / "result.json"
    options = ["load", "--seconds", "60", "--soak-seconds", "43200", "--waves", "48", "--progress"]
    monkeypatch.setattr(sys, "argv", [*options, "--output", str(path)])
    assert main() == 0
    assert json.loads(path.read_text()) == {
        "passed": True, "duration": 43200, "waves": 48, "progress": True
    }
    for invalid in (options, ["load", "--progress", "--output", str(path)],
                    ["load", "--seconds", "60", "--soak-seconds", "86401"]):
        monkeypatch.setattr(sys, "argv", invalid)
        with pytest.raises(SystemExit, match="2"):
            main()


def test_cuda_rejection_returns_failed_report(benchmark, monkeypatch, capsys):
    main = benchmark["main"]
    monkeypatch.setitem(main.__globals__, "configuration", lambda args: {"device": args.device})

    def reject(bundle, **kwargs):
        assert kwargs["device"] == "cuda"
        assert kwargs["local_files_only"]
        raise benchmark["DeviceError"]("No GPU")

    monkeypatch.setattr(benchmark["ObservedScanner"], "from_pretrained", staticmethod(reject))
    monkeypatch.setattr(sys, "argv", ["load", "--device", "cuda"])
    assert main() == 1
    assert json.loads(capsys.readouterr().out) == {
        "device": "cuda",
        "passed": False,
        "placement_verified": False,
        "device_error": "No GPU",
    }


def test_load_baseline_checks_device_inputs_and_workload(benchmark, monkeypatch, tmp_path, capsys):
    main = benchmark["main"]
    monkeypatch.setitem(main.__globals__, "configuration", lambda args: {"device": args.device})
    uploads = ["a" * 64, "b" * 64]

    async def replay(args, result):
        placement = routes(args.device)
        stats = {"latency": {"p95_ms": 50}, "per_second_including_drain": 10}
        result.update(
            passed=True,
            placement=placement,
            placement_verified=True,
            warmup_ms=50 if args.device == "cpu" else 75,
            video={"latency_ms": 100},
            prompts=[{"requests": 64, "concurrency": n} for n in args.concurrency],
            sustained_http={
                "passed": True,
                "checks": {"placement": True},
                "placement": [placement, placement],
                "duration_s": args.soak_seconds,
                "upload_workers": 3,
                "prompt_workers": 4,
                "settle_seconds": 0,
                "waves": [{}],
                "upload_sha256": uploads,
                "descriptors": {},
                "rss_mib": {"peak": 200},
                "uploads": stats,
                "prompts": stats,
            },
        )

    monkeypatch.setitem(main.__globals__, "benchmark", replay)
    path = tmp_path / "baseline.json"
    common = ["load", "--seconds", "60", "--soak-seconds", "10"]
    monkeypatch.setattr(sys, "argv", [*common, "--output", str(path)])
    assert main() == 0
    baseline = json.loads(path.read_bytes())
    assert baseline["device"] == "cpu"
    candidate = [*common, "--device", "cuda", "--baseline", str(path)]
    monkeypatch.setattr(sys, "argv", candidate)
    assert main() == 0
    comparison = json.loads(capsys.readouterr().out)["cpu_baseline"]
    assert comparison["same_uploads"]
    assert comparison["delta_from_cpu"]["warmup_ms"] == 25
    uploads[1] = "c" * 64
    assert main() == 1
    assert not json.loads(capsys.readouterr().out)["cpu_baseline"]["same_uploads"]
    for extra in (["--output", str(path)], ["--upload-workers", "2"]):
        monkeypatch.setattr(sys, "argv", candidate + extra)
        with pytest.raises(SystemExit, match="2"):
            main()
    baseline["sustained_http"]["placement"][0] = routes("cuda")
    path.write_text(json.dumps(baseline))
    monkeypatch.setattr(sys, "argv", candidate)
    with pytest.raises(SystemExit, match="2"):
        main()


@pytest.mark.parametrize("method", ["scan", "scan_batch", "scan_policies"])
def test_cancel_before_copy_or_inference(method, monkeypatch):
    cancelled = Event()
    cancelled.set()
    scanner = Scanner(checks=Checks.only("text"))
    monkeypatch.setattr(scanner.models, "text", lambda text: pytest.fail("scored after cancellation"))
    with scanner, pytest.raises(CancelledError):
        if method == "scan_batch":
            scanner.scan_batch([ScanInput(text="sample")], _cancelled=cancelled)
        elif method == "scan_policies":
            scanner.scan_policies(text="sample", policies=["strict"], _cancelled=cancelled)
        else:
            scanner.scan(text="sample", _cancelled=cancelled)
    assert scanner._collector.pending_items == scanner._collector.pending_bytes == 0


def test_shared_admission_includes_policies_stop_explicit_batches_and_paths(monkeypatch, tmp_path):
    path = tmp_path / "local.bin"
    path.write_bytes(b"0123456789")
    with Scanner(
        checks=Checks.only("text"), batching=Batching(max_pending_items=2, max_pending_bytes=8)
    ) as client:
        monkeypatch.setattr(client.models, "text", lambda _: scores("text"))
        with pytest.raises(BatchFull):
            client.scan_batch([ScanInput(text="a")] * 3)
        with pytest.raises(BatchFull):
            client.scan_batch([ScanInput(text="a"), ScanInput(text="bc")])
        with pytest.raises(BatchFull):
            client.scan_policies(text="abc", policies=["relaxed"])
        with pytest.raises(BatchFull):
            client.scan(text="abc", stop_on_flag=True)
        with pytest.raises(BatchFull):
            client.scan(path)
        assert client.scan(text="ab").decision == "clear"
        assert client._collector.pending_items == client._collector.pending_bytes == 0


def test_prompt_lane_completes_while_media_is_blocked_and_close_waits(monkeypatch):
    entered, release, close_called = Event(), Event(), Event()
    scanner = Scanner(checks=Checks.only("text", "vision"), batching=Batching(max_wait_ms=2))

    def read(*args, **kwargs):
        scanner.devices._record("ocr.detection", "cpu", "fp32", None, 0)
        entered.set()
        assert release.wait(5)
        return MediaResult("image", coverage={"vision": "error"}, errors={"vision": "broken_image"})

    def classify(_):
        scanner.devices._record("text", "cpu", "int8", None, 0)
        return scores("text")

    def close():
        close_called.set()
        scanner.close()

    monkeypatch.setattr(scanner.media, "read", read)
    monkeypatch.setattr(scanner.models, "text", classify)
    with scanner, ThreadPoolExecutor(4) as pool:
        pending = pool.submit(scanner.scan, b"\x89PNG\r\n\x1a\n")
        try:
            assert entered.wait(2)
            quick = pool.submit(scanner.scan, text="test").result(timeout=2)
            assert quick.decision == "clear"
            assert set(quick.settings.devices) == {"text"}
            closing = pool.submit(close)
            assert close_called.wait(1)
            assert not closing.done()
        finally:
            release.set()
        assert set(pending.result(timeout=2).settings.devices) == {"ocr.detection"}
        closing.result(timeout=2)
        with pytest.raises(RuntimeError, match="closed"):
            scanner.scan(text="too late")


@pytest.mark.parametrize("mode", ["single", "batch", "policies"])
def test_async_cancel_in_progress_retains_admission_and_skips_scoring(monkeypatch, mode):
    entered, release, scored = Event(), Event(), Event()

    def read(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return MediaResult("image", coverage={"vision": "ran"})

    async def run():
        scanner = Scanner(checks=Checks.only("text", "vision"), batching=Batching(max_pending_items=1))
        monkeypatch.setattr(scanner.media, "read", read)

        def classify(text):
            scored.set()
            return scores("text")

        monkeypatch.setattr(scanner.models, "text", classify)
        payload = b"\x89PNG\r\n\x1a\n"
        async with AsyncScanner(scanner) as client:
            if mode == "batch":
                operation = client.scan_batch([ScanInput(payload, text="caption")])
            elif mode == "policies":
                operation = client.scan_policies(payload, text="caption", policies=["strict"])
            else:
                operation = client.scan(payload, text="caption")
            task = asyncio.create_task(operation)
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                with pytest.raises(BatchFull):
                    await client.scan(text="not admitted")
            finally:
                release.set()
            for _ in range(200):
                if not scanner._collector.pending_items:
                    break
                await asyncio.sleep(0.005)
            assert not scored.is_set()
            assert scanner._collector.pending_items == scanner._collector.pending_bytes == 0
            assert (await client.scan(text="new work")).decision == "clear"

    asyncio.run(run())


def test_cancellation_during_first_vision_batch_skips_later_frames(monkeypatch):
    image = pytest.importorskip("PIL.Image")
    frames = tuple(Frame(i, float(i), image.new("RGB", (10, 10))) for i in range(12))
    stopped = Event()
    seen = []

    def classify(values):
        seen.append(len(values))
        stopped.set()
        return [scores("vision") for _ in values]

    with Scanner(checks=Checks.only("vision"), batching=Batching(vision_tiles=3)) as scanner:
        monkeypatch.setattr(scanner.models, "vision_batch", classify)
        monkeypatch.setattr(
            scanner.media,
            "read",
            lambda *a, **k: MediaResult("video", frames=frames, coverage={"vision": "ran"}),
        )
        with pytest.raises(CancelledError):
            scanner.scan(b"\x00\x00\x00\x18ftypisom", _cancelled=stopped)
        assert seen == [3]


def test_async_close_drains_cancelled_worker_after_scanner_locks_release(monkeypatch):
    entered, release = Event(), Event()

    def detached(*args):
        entered.set()
        assert release.wait(5)

    async def run():
        scanner = Scanner(checks=Checks.only("text"))
        client = AsyncScanner(scanner)
        native_closed = asyncio.Event()
        call = client._call

        async def observed_close(fn):
            await call(fn)
            native_closed.set()

        monkeypatch.setattr(scanner, "_single", detached)
        monkeypatch.setattr(client, "_call", observed_close)
        task = asyncio.create_task(client.scan(text="queued"))
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            closing = asyncio.create_task(client.close())
            await asyncio.wait_for(native_closed.wait(), 2)
            assert not closing.done()
            assert scanner._collector.pending_items == 1
            with pytest.raises(RuntimeError, match="closed"):
                await client.scan(text="too late")
        finally:
            release.set()
        await asyncio.wait_for(closing, 2)
        assert scanner._collector.pending_items == scanner._collector.pending_bytes == 0
        await client.close()

    asyncio.run(run())


def test_pending_media_tasks_leave_executor_slots_for_short_prompts(monkeypatch):
    entered, release = Event(), Event()

    def read(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return MediaResult("image", coverage={"vision": "error"}, errors={"vision": "broken_image"})

    async def run():
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(6))
        scanner = Scanner(checks=Checks.only("vision", "text"))
        monkeypatch.setattr(scanner.media, "read", read)
        monkeypatch.setattr(scanner.models, "text", lambda _: scores("text"))
        async with AsyncScanner(scanner) as client:
            tasks = [asyncio.create_task(client.scan(b"\x89PNG\r\n\x1a\n")) for _ in range(32)]
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                result = await asyncio.wait_for(client.scan(text="now"), timeout=2)
                assert result.decision == "clear"
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                release.set()
        assert scanner._collector.pending_items == scanner._collector.pending_bytes == 0

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["single", "batch", "policies"])
def test_cancel_executor_backlog_frees_capacity_before_worker_starts(monkeypatch, mode):
    entered, release = Event(), Event()

    def block_worker():
        entered.set()
        assert release.wait(5)

    async def run():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(1))
        blocker = loop.run_in_executor(None, block_worker)
        assert entered.wait(2)
        scanner = Scanner(checks=Checks.only("text", "vision"), batching=Batching(max_pending_items=1))
        monkeypatch.setattr(scanner.models, "text", lambda _: scores("text"))
        decoded = Event()
        monkeypatch.setattr(scanner.media, "read", lambda *a, **k: decoded.set())
        async with AsyncScanner(scanner) as client:
            try:
                payload = bytearray(b"\x89PNG\r\n\x1a\n")
                if mode == "single":
                    operation = client.scan(payload)
                elif mode == "batch":
                    operation = client.scan_batch([payload])
                else:
                    operation = client.scan_policies(payload, policies=["strict"])
                task = asyncio.create_task(operation)
                await asyncio.sleep(0)
                assert scanner._collector.pending_bytes == len(payload)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert scanner._collector.pending_items == scanner._collector.pending_bytes == 0
                assert scanner.scan(text="new work").decision == "clear"
            finally:
                release.set()
                await blocker
        assert client._active == 0
        assert not decoded.is_set()

    asyncio.run(run())


def test_interrupted_batch_leader_wakes_sibling_and_allows_reuse(monkeypatch):
    from time import monotonic, sleep

    def interrupt(_):
        raise asyncio.CancelledError

    config = Batching(max_wait_ms=1000, max_items=2)
    with Scanner(checks=Checks.only("text"), batching=config) as scanner, ThreadPoolExecutor(1) as pool:
        monkeypatch.setattr(scanner.models, "text_batch", interrupt)
        monkeypatch.setattr(scanner.models, "text", lambda _: scores("text"))
        first = pool.submit(scanner.scan, text="first")
        collector = scanner._collector
        deadline = monotonic() + 0.8
        while True:
            with collector.condition:
                if collector.pending:
                    sibling = collector.pending[True][0][1]
                    break
            assert monotonic() < deadline
            sleep(0.002)
        try:
            with pytest.raises(asyncio.CancelledError):
                scanner.scan(text="second")
            with pytest.raises(asyncio.CancelledError):
                first.result(timeout=1)
        finally:
            # A regression must fail the test without hanging executor shutdown.
            sibling.cancel()
        assert collector.pending_items == collector.pending_bytes == 0
        assert scanner.scan_batch([ScanInput(text="new work")])[0].decision == "clear"


def test_cancelled_close_waiter_does_not_abandon_shutdown_behind_busy_executor():
    async def run():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(1))
        busy, release = Event(), Event()

        def block():
            busy.set()
            assert release.wait(4)

        scanner = Scanner(checks=Checks.only("text"), local_files_only=True)
        client = AsyncScanner(scanner)
        blocker = loop.run_in_executor(None, block)
        assert busy.wait(1)
        try:
            closing = asyncio.create_task(client.close())
            await asyncio.sleep(0)
            closing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await closing
            with pytest.raises(RuntimeError, match="closed"):
                scanner.scan(text="cannot be accepted")
        finally:
            release.set()
            await blocker
        # No second close should be required to trigger session cleanup.
        for _ in range(100):
            if scanner.models._closed:
                break
            await asyncio.sleep(0.005)
        assert scanner.models._closed
        await asyncio.gather(client.close(), client.close())

    asyncio.run(run())


@pytest.mark.parametrize("media", [False, True])
def test_ready_groups_keep_fifo_position_across_polls_and_cancellations(monkeypatch, media):
    from time import monotonic, sleep

    order = []

    def classify(value):
        order.append(value)
        return scores("text")

    def read(data, *args, **kwargs):
        order.append(data[-1:].decode())
        return MediaResult("image", coverage={"vision": "error"}, errors={"vision": "test"})

    with Scanner(checks=Checks.only("text", "vision")) as scanner:
        lane = scanner._lock if media else scanner._prompts
        monkeypatch.setattr(scanner.media, "read", read)
        monkeypatch.setattr(scanner.models, "text", classify)
        cancelled = [Event() for _ in range(5)]

        def submit(i):
            value = str(i)
            if media:
                return scanner.scan(b"\x89PNG\r\n\x1a\n" + value.encode(), _cancelled=cancelled[i])
            return scanner.scan(text=value, _cancelled=cancelled[i])

        with ThreadPoolExecutor(5) as pool:
            futures = []
            with lane:
                # Place every group in a known order, independent of scheduling.
                for i in range(5):
                    futures.append(pool.submit(submit, i))
                    deadline = monotonic() + 2
                    while True:
                        with lane.condition:
                            if len(lane.waiting) == i + 1:
                                break
                        assert monotonic() < deadline
                        sleep(0.002)
                # Removing the first and a middle entry must not strand callers.
                for i in (0, 2):
                    cancelled[i].set()
                    with pytest.raises(CancelledError):
                        futures[i].result(timeout=1)
                # The owner must still be able to re-enter ahead of blocked callers.
                with lane:
                    assert len(lane.waiting) == 3
            for i in (1, 3, 4):
                futures[i].result(timeout=2)
        assert order == ["1", "3", "4"]
        assert not lane.waiting
        assert scanner._collector.pending_items == scanner._collector.pending_bytes == 0
