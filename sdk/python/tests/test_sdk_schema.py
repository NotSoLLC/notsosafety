"""The same synthetic link finding is consumed by both client packages."""

import json
from pathlib import Path

import pytest

from notsosafety import Checks, Scanner

PROJECT = Path(__file__).resolve().parents[1]
if PROJECT.parts[-2:] == ("sdk", "python"):
    SCHEMAS = PROJECT.parents[1] / "schema"
    FIXTURES = PROJECT.parent / "typescript/tests"
else:
    SCHEMAS = PROJECT / "sdk/schema"
    FIXTURES = PROJECT / "sdk/typescript/tests"


def test_v1_fixture_and_schema():
    validator = pytest.importorskip("jsonschema").Draft202012Validator
    schema = json.loads(
        (SCHEMAS / "scan-result-v1.json").read_text(encoding="utf-8")
    )
    fixture = json.loads(
        (FIXTURES / "scan-result-v1.json").read_text(encoding="utf-8")
    )
    validator.check_schema(schema)
    with Scanner(
        checks=Checks.only("links"),
        link_provider={"bad.test": "malicious"},
        local_files_only=True,
        device="cpu",
    ) as scanner:
        actual = scanner.scan(text="https://bad.test/example").to_dict()
        validator(schema).validate(actual)
        assert all(value >= 0 for value in actual["timings"].values())
        actual["timings"] = {"total_ms": 0}
        assert actual == fixture
        for update in (
            {"decision": "clear"},
            {"flagged": []},
            {"timings": {"total_ms": 2, "queue_ms": -1}},
            {"spans": []},
            {"downscaled_image": {"width": 12, "height": 8, "mime_type": "image/png"}},
        ):
            assert not validator(schema).is_valid({**actual, **update})
        validator(schema).validate(scanner.scan(b"benign").to_dict())


def test_request_schema_matches_client_options():
    from notsosafety import DownscaleSettings, Policy, ScanInput
    from notsosafety.omni import checks, remote

    validator = pytest.importorskip("jsonschema").Draft202012Validator
    schema = json.loads(
        (SCHEMAS / "scan-request-v1.json").read_text(encoding="utf-8")
    )
    fixture = json.loads(
        (FIXTURES / "scan-inputs-v1.json").read_text(encoding="utf-8")
    )
    validator.check_schema(schema)
    definitions = schema["$defs"]
    limits = definitions["downscale"]["properties"]
    assert {name: rule.get("maximum", rule.get("default")) for name, rule in limits.items()} == vars(DownscaleSettings())
    for name, rule in limits.items():
        if "maximum" not in rule:
            continue
        for invalid in (True, rule["minimum"] - 1, rule["maximum"] + 1):
            with pytest.raises(ValueError):
                DownscaleSettings(**{name: invalid})
    for name, invalid_values in (("image_format", ["gif", "jpg", None, 1, []]),
                                 ("video_format", ["avi", "h264", None, 1, []]),
                                 ("image_quality", [True, 0, 101, "90", None, 75.5]),
                                 ("video_quality", [True, 0, 101, "90", None, 75.5])):
        for invalid in invalid_values:
            with pytest.raises(ValueError):
                DownscaleSettings(**{name: invalid})
            assert not validator(definitions["downscale"]).is_valid({name: invalid})
    assert set(definitions["disable"]["items"]["enum"]) == checks.SUPPORTED | checks.PARENTS.keys()
    names = set().union(
        *(
            definitions[key]["properties"]
            for key in ("input", "selection", "options", "scan")
        )
    )
    assert names == remote._SCAN_OPTIONS | {"policy"}
    policy = Policy("custom", source_thresholds={"prompt": {"text/scam/phishing": 0.5}})
    requests = {
        "plan": remote._Request(
            remote._PLAN, kind="video", has_audio=True, policy="relaxed"
        ),
        "scan": remote._Request(
            remote._SCAN,
            b"png",
            filename="card.png",
            disable={"oversized_image"},
            return_downscaled_media=True,
            downscale=DownscaleSettings(max_image_side=2048, image_format="webp", image_quality=85,
                                        max_video_bytes=8 * 1024**2, video_format="webm", video_quality=80),
            return_downscaled_image=True,
            text="Hi",
            scene_threshold=None,
            policy=policy,
            censor={"phone", "address"},
            contact_rules={"address"},
        ),
        "batch": remote._Request(
            remote._BATCH, [ScanInput(text="Hi", policy=policy), b"png"]
        ),
        "policies": remote._Request(
            remote._POLICIES, b"clip", policies=["strict", policy]
        ),
    }
    for name, request in requests.items():
        check = validator({**schema, "$ref": "#/$defs/" + name})
        assert definitions[name]["title"] == "POST /" + request.route
        check.validate(request.options)
        if name == "batch":
            check.validate(fixture)
        for extra in ({"device": "cpu"}, {"path": "file"}, {"api_key": "example"}):
            assert not check.is_valid({**request.options, **extra})


@pytest.mark.parametrize(
    "route,payload",
    [
        ("scan", {"text": "  "}),
        ("scan", {"thresholds": {"text/scam/phishing": 1.2}}),
        ("scan", {"policy": {"name": "strict"}}),
        ("scan", {"contact_rules": ["person"]}),
        ("scan", {"max_flagged_bytes": 16777217}),
        ("scan", {"return_downscaled_image": 1}),
        ("scan", {"return_downscaled_media": "true"}),
        ("scan", {"downscale": {"max_video_fps": 61}}),
        ("scan", {"downscale": {"unknown": 1}}),
        ("scan", {"return_downscaled_video": "yes"}),
        ("batch", {"items": [{"filename": "clip", "device": "cpu"}]}),
        ("batch", {"items": [{}] * 33}),
        ("policies", {"policies": ["standard", "standard"]}),
        ("policies", {"policies": ["strict"], "stop_on_flag": True}),
        ("plan", {"kind": "link"}),
    ],
)
def test_invalid_request_options(route, payload):
    validator = pytest.importorskip("jsonschema").Draft202012Validator
    schema = json.loads(
        (SCHEMAS / "scan-request-v1.json").read_text(encoding="utf-8")
    )
    assert not validator({**schema, "$ref": "#/$defs/" + route}).is_valid(payload)
