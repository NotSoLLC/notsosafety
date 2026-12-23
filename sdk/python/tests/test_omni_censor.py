"""Local text masking contracts. Opt in to real packs with NOTSOSAFETY_TEST_CENSOR_DIR."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from notsosafety import Checks, Scanner
from notsosafety.censor_rules import (
    NEURAL_KINDS,
    apply_replacements,
    find_structured_rule_spans,
)
from notsosafety.contact_rules import apply_contact_rules
from notsosafety.omni.artifacts import MODELS, threshold_table
from notsosafety.omni.masking import Masking
from notsosafety.omni.model_censor import _TAPS, CensorPack

_CACHE = os.getenv("NOTSOSAFETY_TEST_CACHE")
_PACKS = os.getenv("NOTSOSAFETY_TEST_CENSOR_DIR")


def fake_metadata(tmp_path):
    spec = MODELS["text"]
    graph = spec["files"]["onnx/notsosafety-text-small.int8.onnx"]["sha256"]
    meta = {
        "format": "notsosafety-text-censor/1",
        "revision": spec["revision"],
        "size": "small",
        "source_sha256": graph,
        "tokenizer_sha256": spec["files"]["onnx/tokenizer.json"]["sha256"],
        "hidden_size": 384,
        "layer": 11,
        "window": 256,
        "overlap": 64,
        "kinds": list(NEURAL_KINDS),
        "tags": ["O", "B", "I"],
        "decoder": "constrained_bio",
        "overlap_policy": "slur_over_insult",
        "thresholds": dict.fromkeys(NEURAL_KINDS, 0.5),
        "validation": {"score_max_abs": 0.0, "span_max_abs": 0.00001, "messages": 16},
        "evaluation": dict.fromkeys((*NEURAL_KINDS, "all", "censor_true"), 0.5),
        "diagnostic_rows": 100,
        "files": {
            "encoder.onnx": {"size": 3, "sha256": _TAPS[graph][1]},
            "classifier.onnx": {"size": 3, "sha256": "0" * 64},
        },
    }
    path = tmp_path / "small" / "censor.json"
    path.parent.mkdir()
    path.write_text(json.dumps(meta))
    return path, meta


@pytest.mark.parametrize(
    "key,wrong",
    [
        ("source_sha256", "0" * 64),
        ("revision", "bad"),
        ("tokenizer_sha256", "1" * 64),
        ("size", "base"),
        ("hidden_size", 768),
        ("layer", 12),
        ("kinds", list(reversed(NEURAL_KINDS))),
        ("tags", ["I", "O", "B"]),
        ("overlap", 255),
        ("thresholds", {"person": 0.5}),
        ("decoder", "unknown"),
        ("validation", {"score_max_abs": 0.1}),
        ("evaluation", {}),
    ],
)
def test_incompatible_head_fails_at_construction(tmp_path, key, wrong):
    path, meta = fake_metadata(tmp_path)
    path.write_text(json.dumps({**meta, key: wrong}))
    with pytest.raises(ValueError, match="incompatible"):
        Scanner(checks=Checks.only("text"), censor=True, censor_dir=tmp_path)


def test_pack_invalid_device_and_corruption(tmp_path):
    fake_metadata(tmp_path)
    with pytest.raises(ValueError, match="CPU"):
        CensorPack(tmp_path, {**MODELS["text"], "precision": "fp16"})
    pack = CensorPack(tmp_path, MODELS["text"])
    (tmp_path / "small" / "encoder.onnx").write_bytes(b"bad")
    with pytest.raises(ValueError, match="corrupt"):
        pack.verify()


def test_six_label_head_and_exact_overrides():
    pytest.importorskip("regex")
    mask = Masking(
        censor=True,
        censor_words=["example"],
        available_neural_kinds=frozenset(NEURAL_KINDS[:6]),
    )
    assert mask.neural and mask.selected == {"profanity", "slur", "custom"}
    assert mask.override({"censor": {"email"}}).selected == {"email"}
    assert mask.override({"censor": {"phone"}, "censor_words": ["word"]}).selected == {
        "phone",
        "custom",
    }
    assert not mask.override({"censor": False}).selected
    for preset in ("privacy", "language", "all", {"date_of_birth"}):
        with pytest.raises(ValueError, match="span head"):
            mask.override({"censor": preset})


def _scores():
    return {k: float(k == "text/scam/phishing") for k in threshold_table({"text": "small"})}


def test_shared_scoring_bypass_and_rule_only_skip(tmp_path):
    fake_metadata(tmp_path)
    msg = "🍎 Damn, you idiot!"
    with Scanner(censor=True, censor_dir=tmp_path, checks=Checks.only("text")) as scanner:
        scanner.models.text_spans = Mock(
            return_value=(
                _scores(),
                [
                    {"kind": "profanity", "start": 2, "end": 6, "score": 0.99},
                    {"kind": "insult", "start": 12, "end": 17, "score": 0.98},
                ],
            )
        )
        scanner.models.text = Mock(return_value=_scores())
        results = scanner.scan_policies(text=msg, policies=["relaxed", "standard", "strict"])
        scanner.models.text_spans.assert_called_once_with(msg)
        scanner.models.text.assert_not_called()
        for result in results.values():
            assert result.decision == "block" and result.censored_text == "🍎 ****, you idiot!"
            assert result.censorship.censored == ["profanity"]
            assert result.censorship.bypassed == ["insult"]
            assert len(result.spans) == 1 and len(result.censorship.spans) == 2
            assert result.censorship.spans[1].reason == "not_selected"
        assert scanner.scan(text=msg, censor=False).censored_text is None
        assert scanner.scan(text=msg, censor={"ip_address"}).censored_text == msg
        scanner.models.text_spans.assert_called_once()
        assert scanner.models.text.call_count == 2


def test_contact_supplement_and_failure_privacy(tmp_path):
    fake_metadata(tmp_path)
    msg = "📧 alex@example.org"
    with Scanner(censor={"email"}, censor_dir=tmp_path, checks=Checks.only("text")) as scanner:
        scanner.models.text_spans = Mock(
            return_value=(
                _scores(),
                [{"kind": "email", "start": 2, "end": 6, "score": 0.95}],
            )
        )
        assert scanner.scan(text=msg).censored_text == "📧 ****@example.org"
        assisted = scanner.scan(text=msg, contact_rules={"email"}, censor_style="label")
        assert assisted.censored_text == "📧 [EMAIL]"
        assert assisted.spans[0].evidence[0]["score"] == 0.95
        assert "alex" not in json.dumps(assisted.to_dict())
        scanner.models.text_spans.return_value = (_scores(), None)
        failed = scanner.scan(text=msg, contact_rules={"email"})
        assert failed.coverage.text.status == "ran" and failed.decision == "block"
        assert failed.coverage.censor.status == "error"
        assert not {"censored_text", "spans", "censorship"} & failed.to_dict().keys()


@pytest.mark.parametrize(
    "kind, target, fragment",
    [
        ("phone", "+44 (0)20 7946 0018", "7946"),
        ("phone", "+81 3-1234-5678", "1234"),
        ("phone", "٢٠٢-٥٥٥-٠١٢٣", "٥٥٥"),
        ("address", "22 Snow Road, Apt 2", "Snow"),
        ("address", "Calle Ilusión 44, piso 3", "Ilusión"),
        ("address", "Av. Estrela, 47, ap. 28", "Estrela"),
        ("address", "ул. Синих Облаков, д. 23", "Облаков"),
        ("address", "雪雲市風砂路5号", "風砂"),
        ("address", "달무리시 꽃나무길 47", "꽃나무"),
    ],
)
def test_contact_expansion_requires_matching_model_fragment(kind, target, fragment):
    text = f"🌿 e\u0301 {target}! {target}."
    a = text.index(fragment)
    hit = {"kind": kind, "start": a, "end": a + len(fragment), "score": 0.93}
    opts = {"kinds": {kind}, "rules": {kind}}
    assert apply_contact_rules(text, [], **opts) == []
    assert apply_contact_rules(text, [hit], kinds={kind}) == [hit]
    assert apply_contact_rules(text, [hit], kinds={"person"}, rules={kind}) == []
    other = dict(hit, kind="person")
    assert apply_contact_rules(text, [other], kinds={kind, "person"}, rules={kind}) == [other]
    result = apply_contact_rules(text, [hit], **opts)
    assert len(result) == 1 and result[0]["method"] == "pattern"
    assert result[0]["evidence"] == [hit] and "score" not in result[0]
    assert apply_replacements(text, result, style="label") == f"🌿 e\u0301 [{kind.upper()}]! {target}."
    assert apply_contact_rules(text, result, **opts) == result


@pytest.mark.parametrize(
    "kind, text, fragment",
    [
        ("phone", "Order 202-555-0123", "555"),
        ("phone", "IP 192.168.150.111", "168"),
        ("phone", "202\n555 0123", "555"),
        ("phone", "+1 202 555 01234", "555"),
        ("phone", "ID #2025550123", "555"),
        ("address", "12 Rose Street", "12"),
        ("address", "42 Roadmap issues", "Road"),
        ("address", "14 Fine\nStreet", "Fine"),
        ("address", "123 " + "Quiet " * 2000 + "Road", "Quiet"),
    ],
)
def test_contact_lookalikes_never_expand(kind, text, fragment):
    a = text.index(fragment)
    hit = {"kind": kind, "start": a, "end": a + len(fragment), "score": 0.9}
    assert apply_contact_rules(text, [hit], kinds={kind}, rules={kind}) == [hit]


def test_contact_rules_keep_policy_and_default_independent(tmp_path):
    fake_metadata(tmp_path)
    msg = "☎ +44 20 7946 0018. 📍 42 Rose Street."
    hits = [
        {"kind": k, "start": msg.index(s), "end": msg.index(s) + len(s), "score": 0.9}
        for k, s in (("phone", "7946"), ("address", "Rose"))
    ]
    with Scanner(censor="privacy", censor_dir=tmp_path, checks=Checks.only("text")) as scanner:
        scanner.models.text_spans = Mock(return_value=(_scores(), hits))
        raw = scanner.scan(text=msg)
        assisted = scanner.scan(text=msg, contact_rules={"phone", "address"}, censor_style="label")
        assert assisted.censored_text == "☎ [PHONE]. 📍 [ADDRESS]."
        assert "Rose" not in json.dumps(assisted.to_dict())
        assert raw.decision == assisted.decision == "block"
        assert (
            scanner.scan(text=msg).censored_text
            == raw.censored_text
            == "☎ +44 20 **** 0018. 📍 42 **** Street."
        )
        assert scanner.scan(text=msg, censor=True, contact_rules={"phone", "address"}).censored_text == msg


@pytest.mark.parametrize("rules", ["phone", {"unknown"}, {"phone": True}, [None], None])
def test_contact_rule_configuration_validation(rules):
    with pytest.raises(ValueError, match="contact rule"):
        Masking(contact_rules=rules)


@pytest.mark.parametrize("kind,text", [("email", "a@example.org b@example.org"), ("phone", "secret 5550123")])
def test_partial_masks_malformed_contact_predictions(kind, text):
    hit = {"kind": kind, "start": 0, "end": len(text)}
    assert apply_replacements(text, [hit], style="partial") == "*" * len(text)


@pytest.mark.parametrize(
    "kind, message, expected",
    [
        (
            "ip_address",
            "IPv6 [2001:db8::12] and 192.0.2.42.",
            ["2001:db8::12", "192.0.2.42"],
        ),
        ("ip_address", "Version 1.2.3.4 and 999.4.1.3", []),
        ("financial", "Card number: 0000 0000 0000 0000", ["0000 0000 0000 0000"]),
        (
            "financial",
            "IBAN GB82 WEST 1234 5698 7654 32",
            ["GB82 WEST 1234 5698 7654 32"],
        ),
        ("financial", "Order number 00000000000 and 20.00", []),
        ("coordinates", "Meet at 0.001° N, 0.001° W.", ["0.001° N, 0.001° W"]),
        ("government_id", "Vehículo, placa 123-45-6789", []),
        ("government_id", "Pasaporte n.º ZZ0000000", ["ZZ0000000"]),
    ],
)
def test_structured_privacy(kind, message, expected):
    spans = sorted(find_structured_rule_spans(message, {kind}), key=lambda s: s["start"])
    assert [message[s["start"] : s["end"]] for s in spans] == expected


def test_subword_boundaries_and_overlap():
    np = pytest.importorskip("numpy")
    from notsosafety.text_censor import decode_neural

    kinds = ["slur", "insult"]
    logits = np.asarray([[0, 10, 0, 0, 10, 0], [0, 0, 10, 0, 0, 10]], dtype=np.float32)
    spans = decode_neural("🍎 word", [(1, 4), (4, 6)], logits, kinds, dict.fromkeys(kinds, 0.5))
    assert len(spans) == 1 and spans[0]["kind"] == "slur"
    assert (spans[0]["start"], spans[0]["end"]) == (2, 6)
    logits[0, 0] = np.nan
    with pytest.raises(ValueError):
        decode_neural("🍎 word", [(1, 4), (4, 6)], logits, kinds, dict.fromkeys(kinds, 0.5))


def test_ownership_and_decoding_across_overlapping_windows(tmp_path):
    np = pytest.importorskip("numpy")
    fake_metadata(tmp_path)
    pack = CensorPack(tmp_path, MODELS["text"])
    text = "a" * 600

    class Tokens:
        def __init__(self):
            self.ids = [0, *range(1, 601), 601]
            self.offsets = [(0, 0), *((i, i + 1) for i in range(600)), (0, 0)]
            self.special_tokens_mask = [1, *([0] * 600), 1]

        def __len__(self):
            return len(self.ids)

    def run(names, inputs):
        ids = inputs["input_ids"]
        assert len(names) == 1 and ids.shape[1] <= 256
        return [np.broadcast_to(ids[..., None], (*ids.shape, 384))]

    def classify(names, inputs):
        np.testing.assert_array_equal(inputs["hidden"][:, 0], np.arange(1, 601))
        out = np.zeros((600, 3 * len(NEURAL_KINDS)), dtype=np.float32)
        out[:, ::3] = 8
        # The first window owns tokens 0..221. The second continues the word.
        out[221, 1] = 18
        out[222:225, 2] = 18
        return [out]

    model = Mock()
    model.tokenizer.encode.return_value = Tokens()
    model.session.run.side_effect = run
    model.predict.return_value = np.zeros((1, 19), dtype=np.float32)
    model.named.return_value = _scores()
    pack._session = Mock()
    pack._session.run.side_effect = classify
    scores, spans = pack.score(model, text, limit=2048, threads=2)
    assert scores == _scores()
    assert [(s["start"], s["end"]) for s in spans] == [(221, 225)]
    assert model.session.run.call_count == 3
    model.predict.assert_called_once()
    pack._session.run.assert_called_once()
    pack._session.run.side_effect = ValueError("sensitive backend detail")
    assert pack.score(model, text, limit=2048, threads=2) == (_scores(), None)


@pytest.mark.skipif(
    not (_PACKS and _CACHE),
    reason="Set NOTSOSAFETY_TEST_CENSOR_DIR and NOTSOSAFETY_TEST_CACHE",
)
@pytest.mark.parametrize(
    "bundle,text_size",
    [("nano", "small"), ("small", "small"), ("large", "base"), ("small", "base")],
)
def test_real_cpu_masking_matches_ordinary_scan(bundle, text_size):
    common = {
        "bundle": bundle,
        "text": text_size,
        "checks": Checks.only("text"),
        "cache_dir": _CACHE,
        "local_files_only": True,
        "device": "cpu",
    }
    message = "Damn, you idiot!"
    with Scanner(**common) as original:
        before = original.scan(text=message)
        assert before.coverage.text.status == "ran"
    with Scanner(**common, censor_dir=Path(_PACKS)) as scanner:
        scanner.prefetch()
        assert scanner.scan(text=message).by_source == before.by_source
        assert scanner._censor._session is None
        session = scanner.models._get("text").session
        with patch.object(session, "run", wraps=session.run) as run:
            masked = scanner.scan(text=message, censor=True)
            run.assert_called_once()
        assert masked.coverage.censor.status == "ran"
        assert masked.decision == before.decision and masked.by_source == before.by_source
        assert masked.censored_text.startswith("****,")
        for mode in ("all", "privacy", "language", {"email", "profanity"}):
            result = scanner.scan(text=message, censor=mode)
            assert result.by_source == before.by_source and result.coverage.censor.status == "ran"
        assert scanner.scan(text=message).censored_text is None
        long = "hello " * 270 + "alex@example.org"
        r = scanner.scan(text=long, censor={"email"}, contact_rules={"email"})
        assert r.coverage.censor.status == "ran" and "alex" not in r.censored_text
        overflow = scanner.scan(text="hello " * 3000, censor=True)
        assert overflow.coverage.censor.status == "error"
        assert not {"censored_text", "spans", "censorship"} & overflow.to_dict().keys()


def _verification_fixture(tmp_path):
    path, meta = fake_metadata(tmp_path)
    secondary = json.loads(path.read_text())
    secondary["files"]["classifier.onnx"]["sha256"] = "1" * 64
    meta.update(
        format="notsosafety-text-censor/2",
        verifier={"kind": "insult", "match": "start", "config": secondary},
    )
    meta["files"]["verifier.onnx"] = dict(secondary["files"]["classifier.onnx"])
    path.write_text(json.dumps(meta))
    return path, meta


@pytest.mark.parametrize(
    "field",
    ["format", "kind", "match", "revision", "tokenizer_sha256", "file", "nested"],
)
def test_verifier_requires_matching_graph_and_token_schema(tmp_path, field):
    path, meta = _verification_fixture(tmp_path)
    verifier = meta["verifier"]
    if field == "format":
        meta["format"] = "notsosafety-text-censor/1"
    elif field == "file":
        meta["files"]["verifier.onnx"]["sha256"] = "2" * 64
    elif field == "nested":
        verifier["config"]["format"] = meta["format"]
    elif field in ("kind", "match"):
        verifier[field] = "other"
    else:
        verifier["config"][field] = "other"
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="incompatible"):
        CensorPack(tmp_path, MODELS["text"])


def test_insult_requires_same_start_without_changing_other_labels(tmp_path):
    np = pytest.importorskip("numpy")
    _verification_fixture(tmp_path)
    pack = CensorPack(tmp_path, MODELS["text"])
    pack._session = Mock()
    pack._verifier = Mock()
    vectors = np.zeros((4, 384), dtype=np.float32)
    text = "🍎 one two six end"
    offsets = [(2, 5), (6, 9), (10, 13), (14, 17)]

    def scores(*entries):
        logits = np.zeros((4, 3 * len(NEURAL_KINDS)), dtype=np.float32)
        logits[:, ::3] = 8
        for position, kind, tag in entries:
            logits[position, 3 * NEURAL_KINDS.index(kind) + tag] = 18
        return [logits]

    pack._session.run.return_value = scores((0, "profanity", 1))
    assert [s["kind"] for s in pack._spans(text, offsets, vectors, 2)] == ["profanity"]
    pack._verifier.run.assert_not_called()
    pack._session.run.return_value = scores((0, "profanity", 1), (1, "insult", 1), (3, "insult", 1))
    pack._verifier.run.return_value = scores((1, "insult", 1), (2, "insult", 2), (3, "profanity", 1))
    spans = pack._spans(text, offsets, vectors, 2)
    assert sorted((s["kind"], s["start"], s["end"]) for s in spans) == [
        ("insult", 6, 9),
        ("profanity", 2, 5),
    ]
    assert pack._verifier.run.call_args.args[1]["hidden"] is vectors
    pack.close()
    assert pack._session is None and pack._verifier is None


def test_verifier_mismatch_fails_before_reporting_masks(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    _, meta = _verification_fixture(tmp_path)
    pack = CensorPack(tmp_path, MODELS["text"])
    mocked = Mock()
    mocked.get_modelmeta.return_value.custom_metadata_map = {"censor": "{}"}
    stub = SimpleNamespace(SessionOptions=SimpleNamespace, InferenceSession=Mock(return_value=mocked))
    monkeypatch.setitem(sys.modules, "onnxruntime", stub)
    with patch.object(pack, "_file", side_effect=lambda name: tmp_path / name) as opened:
        pack.verify()
        assert opened.call_args.args == ("verifier.onnx",)
        with pytest.raises(ValueError, match="metadata"):
            pack._classifier(2, verify=True)
        assert pack._verifier is None
        config = meta["verifier"]["config"]
        mocked.get_modelmeta.return_value.custom_metadata_map["censor"] = json.dumps(
            {key: value for key, value in config.items() if key not in ("files", "validation")}
        )
        assert pack._classifier(2, verify=True) is mocked
        assert pack._session is None


def separate_metadata(tmp_path):
    from notsosafety.omni.model_censor import _MASK_TOKENIZER, _SEPARATE

    path, meta = fake_metadata(tmp_path)
    _, _, revision, source = _SEPARATE["small"]
    meta.update(revision=revision, source_sha256=source, tokenizer_sha256=_MASK_TOKENIZER)
    meta["files"]["encoder.onnx"]["sha256"] = _TAPS[source][1]
    path.write_text(json.dumps(meta))
    return path, meta


@pytest.mark.parametrize("field", ["tokenizer_sha256", "source_sha256", "revision", "encoder"])
def test_separate_masking_requires_exact_encoder_pair(tmp_path, field):
    path, meta = separate_metadata(tmp_path)
    assert CensorPack(tmp_path, MODELS["text"]).separate_encoder
    if field == "encoder":
        meta["files"]["encoder.onnx"]["sha256"] = "0" * 64
    else:
        meta[field] = "1" * 64
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="incompatible"):
        CensorPack(tmp_path, MODELS["text"])


def test_separate_encoder_never_contributes_moderation_scores(tmp_path):
    np = pytest.importorskip("numpy")
    separate_metadata(tmp_path)
    pack = CensorPack(tmp_path, MODELS["text"])

    class Tokens:
        def __init__(self):
            self.ids = [2, 3, 1]
            self.offsets = [(0, 0), (0, 4), (0, 0)]
            self.special_tokens_mask = [1, 0, 1]

        def __len__(self):
            return 3

    model = Mock()
    model.tokenizer.encode.return_value = Tokens()
    model.predict.return_value = np.full((1, 19), 0.42)
    model.named.return_value = _scores()
    encoder = Mock()
    encoder.run.return_value = [np.zeros((1, 3, 384), dtype=np.float32)]
    pack._encoder_session = encoder
    with patch.object(pack, "_spans", return_value=[]):
        assert pack.score(model, "word", limit=2048, threads=1) == (_scores(), [])
    assert encoder.run.call_args.args[0] == ["/model/backbone/layers.10/Add_1_output_0"]
    assert encoder.run.call_args.args[2].only_execute_path_to_fetches
    model.session.run.assert_not_called()
    np.testing.assert_array_equal(model.named.call_args.args[0], model.predict.return_value[0])
    encoder.run.side_effect = RuntimeError("mask encoder failure")
    assert pack.score(model, "word", limit=2048, threads=1) == (_scores(), None)
    assert model.predict.call_count == 2
    pack.close()
    assert pack._encoder_session is None


def exclusion_fixture(tmp_path, keys=None, *, size="base"):
    import hashlib

    from notsosafety.omni.artifacts import model_specs, resolve_sizes

    root = tmp_path / size
    spec = model_specs(resolve_sizes(text=size))["text"]
    _, meta = fake_metadata(tmp_path)
    root.mkdir(exist_ok=True)
    source = spec["files"][f"onnx/notsosafety-text-{size}.int8.onnx"]["sha256"]
    meta.update(
        revision=spec["revision"],
        size=size,
        source_sha256=source,
        hidden_size=_TAPS[source][0],
        tokenizer_sha256=spec["files"]["onnx/tokenizer.json"]["sha256"],
    )
    meta["files"]["encoder.onnx"]["sha256"] = _TAPS[source][1]
    if keys is None:
        keys = [hashlib.sha256("whole-word-v1:café".encode()).hexdigest()]
    data = json.dumps(keys).encode()
    (root / "exclusions.json").write_bytes(data)
    wrapper = {
        "format": "notsosafety-text-censor/3",
        "classifier": meta,
        "insult_exclusions": {
            "algorithm": "whole-word-v1",
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        },
    }
    (root / "censor.json").write_text(json.dumps(wrapper))
    return spec, wrapper


@pytest.mark.parametrize("size", ["small", "base"])
@pytest.mark.parametrize("keys", [[], {}, ["café"], [0], ["a" * 64] * 2, ["b" * 64, "a" * 64]])
def test_invalid_exclusion_table(tmp_path, keys, size):
    spec, _ = exclusion_fixture(tmp_path, keys, size=size)
    with pytest.raises(ValueError, match="incompatible"):
        CensorPack(tmp_path, spec)


@pytest.mark.parametrize("field", ["algorithm", "size", "sha256", "revision", "format", "extra", "trailing"])
def test_exclusions_are_bound_to_a_checked_pack(tmp_path, field):
    spec, wrapper = exclusion_fixture(tmp_path)
    if field == "trailing":
        with (tmp_path / "base/exclusions.json").open("ab") as out:
            out.write(b" ")
    elif field in ("revision", "format"):
        wrapper["classifier"][field] = "wrong"
    elif field == "extra":
        wrapper["unrecognized"] = True
    else:
        wrapper["insult_exclusions"][field] = 1024**2 + 1 if field == "size" else "wrong"
    (tmp_path / "base/censor.json").write_text(json.dumps(wrapper))
    with pytest.raises(ValueError, match="incompatible"):
        CensorPack(tmp_path, spec)


@pytest.mark.parametrize("size", ["small", "base"])
def test_exclusions_match_only_whole_words_and_only_insults(tmp_path, size):
    np = pytest.importorskip("numpy")
    spec, wrapper = exclusion_fixture(tmp_path, size=size)
    pack = CensorPack(tmp_path, spec)
    assert pack.describe()["format"] == wrapper["format"]
    assert pack.describe()["insult_exclusions_sha256"] == wrapper["insult_exclusions"]["sha256"]
    pack._session = Mock()
    pack._session.run.return_value = [None]
    text = "CAFÉ cafe\u0301 café2 a_café café\u0300 encore"
    spans = [
        {"kind": kind, "start": start, "end": end}
        for kind, start, end in (
            ("insult", 0, 4),
            ("insult", 5, 10),
            ("insult", 11, 15),
            ("insult", 19, 23),
            ("insult", 24, 28),
            ("insult", 30, 36),
            ("profanity", 0, 4),
        )
    ]
    assert [text[s["start"] : s["end"]] for s in spans] == [
        "CAFÉ",
        "cafe\u0301",
        "café",
        "café",
        "café",
        "encore",
        "CAFÉ",
    ]
    with patch("notsosafety.text_censor.decode_neural", return_value=spans):
        assert pack._spans(text, [], np.zeros((1, 768)), 1) == spans[2:]
