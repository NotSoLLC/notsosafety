"""Remote callers can run these transport tests with just the base wheel and pytest."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from email.parser import BytesParser
from email.policy import strict

import httpx
import pytest

from notsosafety import AsyncScanner, Policy, RemoteError, ScanInput, Scanner

URL = "https://scanner.test/api"
PNG = b"\x89PNG\r\n\x1a\n\x00\xff\r\n\r\n\x89"


def result(decision="clear", policy="standard"):
    return {
        "schema_version": 1,
        "decision": decision,
        "settings": {
            "policy": policy,
            "policy_revision": "1",
            "bundle": "small",
            "devices": {},
        },
        "media": {"kind": "text"},
        "coverage": {"text": {"status": "ran"}},
        "by_source": {},
        "scores_worst": {},
        "timings": {"total_ms": 0},
        "flagged": [{"action": decision, "label": "example", "source": "prompt"}]
        if decision in ("review", "block")
        else [],
        "errors": [{"stage": "text", "reason": "failed"}] if decision == "incomplete" else [],
        "hazards": [],
    }


def multipart(request):
    raw = b"Content-Type: " + request.headers["content-type"].encode() + b"\r\n\r\n" + request.content
    message = BytesParser(policy=strict).parsebytes(raw)
    parts = {
        p.get_param("name", header="content-disposition"): p.get_payload(decode=True)
        for p in message.iter_parts()
    }
    return json.loads(parts.pop("options")), parts


def test_request_content_ranges_order_and_credentials(tmp_path):
    calls = []

    def serve(request):
        assert request.method == "POST" and request.headers["Authorization"] == "Bearer key"
        assert b"private" not in request.content
        calls.append(request.url.path)
        if request.url.path.endswith("/plan"):
            assert json.loads(request.content) == {"kind": "video", "has_audio": False}
            return httpx.Response(200, json={"checks": ["text"], "capabilities": {}})
        if request.url.path.endswith("/batch"):
            options, files = multipart(request)
            assert files == {"file_0": b"hello", "file_2": b"view", "file_3": b"bytes"}
            assert options["items"][0] == {"filename": "card.png"}
            assert options["items"][1] == {"text": "caption"}
            assert options["items"][2] == {"disable": ["malware"]}
            assert options["policy"] == "strict"
            return httpx.Response(
                200,
                json=[result(s, "strict") for s in ("clear", "review", "block", "incomplete")],
            )
        if request.url.path.endswith("/policies"):
            options, files = multipart(request)
            assert files == {"file": b"bytes"}
            assert options["policies"][1]["name"] == "custom"
            assert options["policies"][1]["source_thresholds"] == {}
            return httpx.Response(
                200,
                json={
                    "custom": result(policy="custom"),
                    "strict": result(policy="strict"),
                },
            )
        assert json.loads(request.content) == {"text": "test", "censor": ["email"]}
        return httpx.Response(
            200,
            json={
                **result(),
                "coverage": {"censor": {"status": "ran"}},
                "censored_text": "test",
                "spans": [],
                "censorship": {
                    "selected": ["email"],
                    "censored": [],
                    "bypassed": [],
                    "spans": [],
                },
            },
        )

    source = tmp_path / "private" / "card.png"
    source.parent.mkdir()
    source.write_bytes(b"hello")
    buffer = io.BytesIO(b"bytes")
    buffer.seek(3)
    with Scanner.remote(base_url=URL, api_key="key", transport=httpx.MockTransport(serve)) as client:
        assert client.plan(kind="video", has_audio=False)["checks"] == ["text"]
        assert client.scan(text="test", censor={"email"}).censored_text == "test"
        responses = client.scan_batch(
            [
                source,
                ScanInput(text="caption"),
                ScanInput(memoryview(b"vXiXeXwX")[::2], disable=("malware",)),
                buffer,
            ],
            policy="strict",
        )
        assert [item.decision for item in responses] == [
            "clear",
            "review",
            "block",
            "incomplete",
        ]
        assert responses[-1].coverage.text.status == "ran"
        policies = client.scan_policies(buffer, policies=["strict", Policy("custom")])
        assert list(policies) == ["strict", "custom"]
    assert buffer.tell() == 3 and not buffer.closed
    assert calls == [
        "/api/v1/plan",
        "/api/v1/scan",
        "/api/v1/scan/batch",
        "/api/v1/scan/policies",
    ]
    client.close()


def parts(payload, png=PNG, part_id="frame-0", mime="image/png"):
    return httpx.Response(
        200,
        headers={"content-type": "multipart/mixed; boundary=sample"},
        content=b"--sample\r\nContent-Type: application/json\r\n\r\n"
        + json.dumps(payload).encode()
        + f"\r\n--sample\r\nContent-Type: {mime}\r\nContent-ID: <{part_id}>\r\n\r\n".encode()
        + png
        + b"\r\n--sample--\r\n",
    )


def test_downscaled_image_checks_metadata_permission_and_verdict():
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAwAAAAICAIAAABChommAAAAFElEQVR4nGP8v5SBIGAirGS4KwIA7c4BtHtYTncAAAAASUVORK5CYII="
    )
    entry = dict(part_id="downscaled-image", mime_type="image/png", width=12, height=8)
    item = dict(
        result("block"), media={"kind": "image"}, downscaled_image=entry,
        coverage={"oversized_image": {"status": "ran", "detected": True}},
        flagged=[dict(label="hazard/oversized_image", action="block", source="oversized_image")],
        hazards=["hazard/oversized_image"],
    )
    transport = httpx.MockTransport(lambda _: parts(item, png, "downscaled-image"))
    with Scanner.remote(base_url=URL, transport=transport) as client:
        output = client.scan(b"still", return_downscaled_image=True)
        assert output.downscaled_image.buffer == png
        assert client.scan(b"still", return_downscaled_media=True).downscaled_media.buffer == png
        for limit in ({"max_image_side": 10}, {"max_image_bytes": len(png) - 1}, {"image_format": "jpeg"}):
            with pytest.raises(RemoteError):
                client.scan(b"still", return_downscaled_media=True, downscale=limit)
        with pytest.raises(RemoteError):
            client.scan(b"still", return_downscaled_media=True, return_downscaled_image=False)
        assert "part_id" not in json.dumps(output.to_dict())
        with pytest.raises(RemoteError):
            client.scan(b"still")
        with pytest.raises(RemoteError):
            client.scan(b"still", return_flagged_frames=True)
        entry["height"] = 9
        with pytest.raises(RemoteError):
            client.scan(b"still", return_downscaled_image=True)
        entry["height"] = 8
        item["flagged"].append(dict(label="other", action="review", source="image"))
        with pytest.raises(RemoteError):
            client.scan(b"still", return_downscaled_image=True)


def test_downscaled_webp_response_matches_header_and_dimensions():
    webp = base64.b64decode("UklGRh4AAABXRUJQVlA4TBEAAAAvC8ABAAdQnUqUt/+BiOh/AAA=")
    entry = dict(part_id="downscaled-image", mime_type="image/webp", width=12, height=8)
    item = dict(result(), media={"kind": "image"}, downscaled_image=entry,
                coverage={"oversized_image": {"status": "ran", "detected": False}})
    mime = "image/webp"
    transport = httpx.MockTransport(lambda _: parts(item, webp, "downscaled-image", mime))
    with Scanner.remote(base_url=URL, transport=transport, return_downscaled_media=True) as client:
        output = client.scan(b"still", downscale={"image_format": "webp", "image_quality": "passthrough"})
        assert output.downscaled_image.buffer == webp and output.downscaled_image.mime_type == mime
        entry["height"] = 9
        with pytest.raises(RemoteError):
            client.scan(b"still")
        entry["height"] = 8
        mime = "image/jpeg"
        with pytest.raises(RemoteError):
            client.scan(b"still")
        entry["mime_type"] = mime
        with pytest.raises(RemoteError):
            client.scan(b"still")
        mime = entry["mime_type"] = "image/webp"
        webp = webp[:-1]
        with pytest.raises(RemoteError):
            client.scan(b"still")


@pytest.mark.parametrize("fmt,mime,header", [
    ("mp4", "video/mp4", "000000186674797069736f6d0000020069736f6d69736f32"),
    ("mov", "video/quicktime", "0000001466747970717420200000020071742020"),
    ("webm", "video/webm", "1a45dfa39f4286810142f7810142f2810442f381084282847765626d4287810442858102"),
    ("mkv", "video/x-matroska", "1a45dfa3a34286810142f7810142f2810442f381084282886d6174726f736b614287810442858102"),
])
def test_video_response_checks_container_mime_and_requested_format(fmt, mime, header):
    data = bytes.fromhex(header)
    entry = dict(part_id="downscaled-video", mime_type=mime, width=96, height=54, duration_s=1, has_audio=False)
    item = dict(result(), media={"kind": "video"}, downscaled_video=entry,
                coverage={"client_crasher": {"status": "ran", "detected": False}})
    transport = httpx.MockTransport(lambda _: parts(item, data, "downscaled-video", mime))
    with Scanner.remote(base_url=URL, transport=transport, return_downscaled_media=True) as client:
        assert client.scan(b"clip").downscaled_video.mime_type == mime
        assert client.scan(b"clip", downscale={"video_format": fmt, "video_quality": 75}).downscaled_media.buffer == data
        wrong = "mp4" if fmt != "mp4" else "webm"
        with pytest.raises(RemoteError):
            client.scan(b"clip", downscale={"video_format": wrong})
        entry["mime_type"] = f"video/{wrong}"
        with pytest.raises(RemoteError):
            client.scan(b"clip")
        mime = entry["mime_type"]
        with pytest.raises(RemoteError):
            client.scan(b"clip")


def test_animation_response_checks_frame_count_container_and_coverage():
    data = base64.b64decode(
        "R0lGODlhDAAIAIEAAAAAAP8AAAAAAAAAACH/C05FVFNDQVBFMi4wAwEAAAAh+QQJCgAAACwAAAAADAAIAAAIEgADCBxIsKDB"
        "gwgTKlzIsGHBgAAh+QQJFAAAACwAAAAADAAIAIEAAAAAgAAAAAAAAAAIEgADCBxIsKDBgwgTKlzIsGHBgAA7"
    )
    item = dict(result(), media={"kind": "animation", "frame_count": 2, "mime_type": "image/gif"},
                downscaled_image=dict(part_id="downscaled-image", mime_type="image/gif", width=12, height=8),
                coverage={"client_crasher": {"status": "ran", "detected": False}})
    transport = httpx.MockTransport(lambda _: parts(item, data, "downscaled-image", "image/gif"))
    with Scanner.remote(base_url=URL, transport=transport, return_downscaled_media=True) as client:
        assert client.scan(b"animation").downscaled_media.buffer == data
        with pytest.raises(RemoteError):
            client.scan(b"animation", downscale={"image_format": "webp"})
        item["media"]["frame_count"] = 3
        with pytest.raises(RemoteError):
            client.scan(b"animation")
        item["media"]["frame_count"] = 2
        item["coverage"]["client_crasher"]["detected"] = True
        with pytest.raises(RemoteError):
            client.scan(b"animation")
        item["coverage"]["client_crasher"]["detected"] = False
        data = data[:-10] + b";"
        with pytest.raises(RemoteError):
            client.scan(b"animation")


def test_binary_parts_and_frame_validation():
    item = result("block")
    item["flagged"] = [{"frame": 2, "label": "example", "source": "video_frame", "action": "block"}]
    item["frame_summary"] = {"returned": 1, "matched": 1, "truncated": False}
    frame = {
        "part_id": "frame-0",
        "frame": 2,
        "timestamp_s": 1.5,
        "scores": {},
        "by_source": {},
        "flagged_indices": [0],
        "mime_type": "image/png",
    }
    item["flagged_frames"] = [frame]
    with Scanner.remote(base_url=URL, transport=httpx.MockTransport(lambda _: parts(item))) as client:
        out = client.scan(b"clip", return_flagged_frames=True)
        assert out.flagged_frames[0].buffer == PNG
        assert out.flagged_frames[0].flagged == out.flagged
        assert "part_id" not in json.dumps(out.to_dict()) and "buffer" not in repr(out)
        with pytest.raises(RemoteError):
            client.scan(b"clip")
        frame["flagged_indices"] = [-1]
        with pytest.raises(RemoteError):
            client.scan(b"clip", return_flagged_frames=True)
        frame["flagged_indices"] = [0]
        frame["part_id"] = "absent"
        with pytest.raises(RemoteError):
            client.scan(b"clip", return_flagged_frames=True)


@pytest.mark.parametrize("code", [307, 401, 403, 422, 503])
def test_http_errors_do_not_redirect_or_dump_body(code):
    calls = []

    def serve(request):
        calls.append(request.url)
        return httpx.Response(code, text="private", headers={"Location": "https://other.test/"})

    with Scanner.remote(base_url=URL, transport=httpx.MockTransport(serve)) as client:
        with pytest.raises(RemoteError) as caught:
            client.scan(text="private")
        assert caught.value.status_code == code and "private" not in str(caught.value)
        assert len(calls) == 1


def test_bad_requests_and_malformed_response():
    for bad in ("", "file:///tmp/scan", "https://key@host/", "http://host?a=1"):
        with pytest.raises(ValueError):
            Scanner.remote(base_url=bad)
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"decision": "clear"}))
    with Scanner.remote(base_url=URL, transport=transport) as client:
        with pytest.raises(RemoteError):
            client.scan(text="ignored")
        with pytest.raises(TypeError):
            client.scan(text="x", device="cpu")
        with pytest.raises(ValueError):
            client.scan_policies(b"file", policies=["strict", "strict"])
        with pytest.raises(ValueError):
            client.scan(b"")


def test_async_cancellation_is_isolated_from_concurrent_upload():
    async def run():
        started = asyncio.Event()

        async def serve(request):
            if request.headers["content-type"].startswith("multipart"):
                metadata, files = multipart(request)
                assert files == {"file": b"selected"} and metadata["filename"] == "clip.mp4"
            elif json.loads(request.content)["text"] == "wait":
                started.set()
                await asyncio.Event().wait()
            return httpx.Response(200, json=result())

        # Use the normal deadline so a slow upload cannot win a race with cancellation.
        async with AsyncScanner.remote(base_url=URL, transport=httpx.MockTransport(serve)) as client:
            task = asyncio.create_task(client.scan(text="wait"))
            await asyncio.wait_for(started.wait(), timeout=5)
            other = await client.scan(memoryview(b"XselectedX")[1:-1], filename=r"C:\private\clip.mp4")
            assert other.decision == "clear"
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert (await client.scan(text="alive")).decision == "clear"
        await client.close()

    asyncio.run(run())


def test_async_timeout_allows_reuse():
    async def serve(request):
        if json.loads(request.content)["text"] == "wait":
            await asyncio.Event().wait()
        return httpx.Response(200, json=result())

    async def run():
        async with AsyncScanner.remote(
            base_url=URL, timeout=1, transport=httpx.MockTransport(serve)
        ) as client:
            with pytest.raises(RemoteError, match="timed out"):
                await asyncio.wait_for(client.scan(text="wait"), timeout=5)
            assert (await client.scan(text="alive")).decision == "clear"

    asyncio.run(run())


@pytest.mark.parametrize(
    "invalid",
    [
        {"scores_worst": {"a": 1.001}},
        {"by_source": {"prompt": {"a": True}}},
        {"censored_text": "unverified", "spans": []},
        {"timings": {"total_ms": -1}},
        {"timings": {"total_ms": 1, "queue_ms": -1}},
        {"decision": "block"},
        {"decision": "review"},
        {"decision": "incomplete"},
        {"decision": "review", "flagged": [{"action": "block", "label": "test", "source": "prompt"}]},
        {
            "decision": "block",
            "flagged": [{"action": "block", "label": "test", "source": "image", "frame": True}],
        },
        {"coverage": {"text": {"status": "disabled"}}},
        {"errors": [{"stage": "text", "reason": "failed"}]},
        {"flagged": [{"action": "block", "source": "prompt", "label": "test"}]},
        {"coverage": {"censor": {"status": "ran"}}},
    ],
)
def test_invalid_response_fields(invalid):
    def serve(request):
        return httpx.Response(200, json={**result(), **invalid})

    with (
        Scanner.remote(base_url=URL, transport=httpx.MockTransport(serve)) as client,
        pytest.raises(RemoteError, match="Invalid NotSoSafety response"),
    ):
        client.scan(text="test")


def test_policy_association_and_protocol_version():
    def serve(request):
        if request.url.path.endswith("/plan"):
            return httpx.Response(200, json={"checks": [], "capabilities": {"schema_version": 2}})
        if request.url.path.endswith("/batch"):
            return httpx.Response(200, json=[result(), result()])
        return httpx.Response(200, json=result())

    with Scanner.remote(base_url=URL, transport=httpx.MockTransport(serve)) as client:
        with pytest.raises(RemoteError):
            client.plan()
        with pytest.raises(RemoteError):
            client.scan(text="test", policy=Policy("team"))
        with pytest.raises(RemoteError):
            client.scan_batch([ScanInput(text="a"), ScanInput(text="b", policy="strict")])
        with pytest.raises(RemoteError):
            client.scan_batch([ScanInput(text="a"), ScanInput(text="b")], policy="strict")


def test_sync_base_transport_is_closed_once_and_unclosed_scanner_releases_resources():
    import gc
    import weakref
    from concurrent.futures import CancelledError
    from threading import Event

    class Transport(httpx.BaseTransport):
        def __init__(self):
            self.closed = self.calls = 0

        def handle_request(self, request):
            self.calls += 1
            assert multipart(request)[1] == {"file": b"bytes"}
            return httpx.Response(200, json=result())

        def close(self):
            self.closed += 1

    transport = Transport()
    client = Scanner.remote(base_url=URL, transport=transport)
    event = Event()
    event.set()
    with pytest.raises(CancelledError):
        client.scan(b"bytes", cancel_event=event)
    with pytest.raises(TypeError):
        client.scan(b"bytes", cancel_event="invalid")
    assert transport.calls == 0
    assert client.scan(b"bytes").decision == "clear"
    ref = weakref.ref(client)
    del client
    gc.collect()
    assert ref() is None and transport.closed == 1
    unused = Transport()
    client = Scanner.remote(base_url=URL, transport=unused)
    client.close()
    client.close()
    assert unused.closed == 1


def test_async_timeout_covers_slow_response_and_closes_body():
    class Trickle(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            while True:
                await asyncio.sleep(0.01)
                yield b" "

        async def aclose(self):
            self.closed = True

    async def run():
        stream = Trickle()

        async def serve(request):
            if json.loads(request.content)["text"] == "slow":
                return httpx.Response(200, stream=stream, headers={"content-type": "application/json"})
            return httpx.Response(200, json=result())

        async with AsyncScanner.remote(
            base_url=URL, timeout=0.15, transport=httpx.MockTransport(serve)
        ) as client:
            with pytest.raises(RemoteError, match="timed out"):
                await asyncio.wait_for(client.scan(text="slow"), 2)
            assert stream.closed
            assert (await client.scan(text="ok")).decision == "clear"
        await client.close()
        with pytest.raises(RemoteError, match="closed"):
            await client.plan()

    asyncio.run(run())


def test_limit_includes_multipart_framing_and_response_headers(monkeypatch):
    from notsosafety.omni import remote

    def serve(_):
        return httpx.Response(200, headers={"Content-Length": str(64 * 1024**2 + 1)}, json=result())

    with Scanner.remote(base_url=URL, transport=httpx.MockTransport(serve)) as client:
        monkeypatch.setattr(remote, "_MAX_UPLOAD", 128)
        with pytest.raises(ValueError, match="Upload exceeds"):
            client.scan(b"u" * 100)
        with pytest.raises(RemoteError, match="oversized"):
            client.scan(text="ok")


def test_remote_batch_transport_writes_bounded_chunks_without_losing_offsets():
    class Capture(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            chunks = [part async for part in request.stream]
            assert max(map(len, chunks)) <= 65536
            assert sum(map(len, chunks)) == int(request.headers["content-length"])
            body = b"".join(chunks)
            assert b"private" not in body
            assert body.count(b"x" * 200000) == 2
            return httpx.Response(200, json=[result(), result()])

    async def run():
        data = bytearray(b"private" + b"x" * 200000 + b"private")
        stream = io.BytesIO(b"x" * 200000)
        stream.seek(200000)
        async with AsyncScanner.remote(base_url=URL, transport=Capture()) as scanner:
            items = await scanner.scan_batch([memoryview(data)[7:-7], stream])
            assert len(items) == 2 and stream.tell() == 200000
        data.clear()
        stream.close()

    asyncio.run(run())


def _sample(policy, frame, key):
    item = result("block", policy)
    item["flagged"] = [
        {"frame": frame, "timestamp_s": 1.0, "label": "example", "source": "video_frame", "action": "block"}
    ]
    item["frame_summary"] = {"returned": 1, "matched": 1, "truncated": False}
    item["flagged_frames"] = [
        {
            "frame": frame,
            "timestamp_s": 1.0,
            "scores": {},
            "by_source": {},
            "flagged_indices": [0],
            "mime_type": "image/png",
            "part_id": key,
        }
    ]
    return item


def test_multipart_associations_across_policies_use_one_request_budget():
    items = {"strict": _sample("strict", 2, "frame-0"), "standard": _sample("standard", 3, "frame-1")}
    extra = b"\r\n--sample\r\nContent-Type: image/png\r\nContent-ID: <frame-1>\r\n\r\n" + PNG
    payload = PNG + extra

    def serve(_):
        return parts(items, payload)

    with Scanner.remote(base_url=URL, transport=httpx.MockTransport(serve)) as client:

        def compare(**opts):
            return client.scan_policies(b"clip", policies=list(items), return_flagged_frames=True, **opts)

        assert [x.flagged_frames[0].frame for x in compare().values()] == [2, 3]
        for opts in ({"max_flagged_frames": 1}, {"max_flagged_bytes": len(PNG)}):
            with pytest.raises(RemoteError):
                compare(**opts)
        items["standard"] = _sample("standard", 2, "frame-1")
        with pytest.raises(RemoteError):
            compare()
        payload = PNG
        items["standard"] = _sample("standard", 3, "frame-0")
        with pytest.raises(RemoteError):
            compare()
        items["standard"] = _sample("standard", 2, "frame-0")
        assert len(compare(max_flagged_frames=1, max_flagged_bytes=len(PNG))) == 2
        items["standard"]["flagged_frames"][0]["scores"] = {"changed": 0.5}
        with pytest.raises(RemoteError):
            compare()


def test_reject_ambiguous_mime_headers_and_incomplete_frame_metadata():
    sample = _sample("standard", 2, "frame-0")
    duplicate = b"Content-ID: <frame-0>\r\nContent-ID: <extra>"

    def serve(_):
        response = parts(sample)
        return httpx.Response(
            200,
            headers={"content-type": response.headers["content-type"]},
            content=response.content.replace(b"Content-ID: <frame-0>", replacement),
        )

    with Scanner.remote(base_url=URL, transport=httpx.MockTransport(serve)) as client:
        for replacement in (duplicate, b"Content-ID: <frame-0>\r\nContent-Transfer-Encoding: base64"):
            with pytest.raises(RemoteError):
                client.scan(b"test", return_flagged_frames=True)
        replacement = b"Content-ID: <frame-0>"
        sample["flagged"].append(dict(sample["flagged"][0]))
        with pytest.raises(RemoteError):
            client.scan(b"test", return_flagged_frames=True)
        entry = sample["flagged_frames"][0]
        entry["flagged_indices"] = [0, 0]
        with pytest.raises(RemoteError):
            client.scan(b"test", return_flagged_frames=True)
        entry["flagged_indices"] = [0, 1]
        assert len(client.scan(b"test", return_flagged_frames=True).flagged_frames[0].flagged) == 2
        entry["buffer"] = "untrusted"
        with pytest.raises(RemoteError):
            client.scan(b"test", return_flagged_frames=True)
