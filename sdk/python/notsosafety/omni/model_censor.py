"""Optional local CPU token classifiers matched to a specific Text export."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from threading import Lock

from ..censor_rules import NEURAL_KINDS
from .artifacts import _copy_verified

# The extra graph output exposes a residual already computed by the encoder.
# These fingerprints are for graphs with exactly that output added.
_TAPS = {
    "32a1f9a2efaa8f680aadb83ff0bf0ea9ebd9411e7c7010c7b1580f7864c188f0": (
        384,
        "6530571def27edee25a690a611a35a62ee09bbe1c333bb3f1bd1cc04c4def669",
    ),
    "5cdf7746aa4e7e826f5987c4c62fdb3e28b109c7fbf11e0b56999ac40c527002": (
        768,
        "4e0a0ea7a36508eea35376e1b0b23d9bad4dcf1144e88d3762ac9f0dc76f810c",
    ),
    "bae5d31d082ef5722e5dbe3035c3c410dfc14610a7b1b294cbdb39ae2aa67bc4": (
        384,
        "eecceba014f8f33ee83b78062a1407db4753cd76ccb61a9b1daf2f43ab8e3dcb",
    ),
    "b844b45645970d1fd00aee4c58f8ea5673e8da58b1cebdf6fbe6de7b4fcd3388": (
        768,
        "cbfe448d0e5c9a6fc7914987eecd0c25fd9b1010da90628af9b3394400e45630",
    ),
    "3b9804da68ff9fa249f8e6bdfcf18dde554b824684ce80ca1c04a8555569b8cc": (
        384,
        "dc46ffd68bef77427ef6b179dca480cc8dde6a26b6fb3a1dfdd3982829a32837",
    ),
    "7d1ca50f857bbe0ab8f33e2c489e0febbd34cbfbc5717f681b81d932845e24a9": (
        768,
        "b9b9abe3c49fa6df29edb117a721edeebfe636789d685377ea5b79d27fcb6db0",
    ),
}
_OUTPUT = "/model/backbone/layers.10/Add_1_output_0"


def _exclusions(folder, wrapper):
    """Read a bounded, integrity-checked set of exact word keys from a local pack."""
    spec = wrapper["insult_exclusions"]
    classifier = wrapper["classifier"]
    if (
        set(wrapper) != {"format", "classifier", "insult_exclusions"}
        or classifier["format"] != "notsosafety-text-censor/1"
        or classifier["size"] not in ("small", "base")
        or "insult" not in classifier["kinds"]
        or set(spec) != {"algorithm", "size", "sha256"}
        or spec["algorithm"] != "whole-word-v1"
        or type(spec["size"]) is not int
        or not 0 < spec["size"] <= 1024**2
    ):
        raise ValueError("Invalid whole-word exclusion metadata")
    with (folder / "exclusions.json").open("rb") as stream:
        payload = stream.read(spec["size"] + 1)
    if len(payload) != spec["size"] or hashlib.sha256(payload).hexdigest() != spec["sha256"]:
        raise ValueError("Mismatched whole-word exclusions")
    keys = json.loads(payload)
    if (
        not isinstance(keys, list)
        or not keys
        or any(not isinstance(k, str) or not re.fullmatch("[a-f0-9]{64}", k) for k in keys)
        or keys != sorted(set(keys))
    ):
        raise ValueError("Malformed whole-word exclusions")
    return frozenset(keys)


def _excluded(text, start, end, keys):
    def part(c):
        return c.isalnum() or c == "_" or unicodedata.category(c).startswith("M")

    if not 0 <= start < end <= len(text):
        raise ValueError("Invalid character interval")
    if (start and part(text[start - 1])) or (end < len(text) and part(text[end])):
        return False
    word = unicodedata.normalize("NFKC", text[start:end]).casefold()
    if sum(c.isalpha() for c in word) < 2 or any(
        not c.isalpha() and not unicodedata.category(c).startswith("M") for c in word
    ):
        return False
    return hashlib.sha256(("whole-word-v1:" + word).encode()).hexdigest() in keys


# These pinned tokenizer files differ in formatting but parse to identical data.
# The earlier tapped graph is valid only for its own classifiers. Its scores
# must never replace those from the scanner's selected moderation checkpoint.
_MASK_TOKENIZER = "6b99d3bf966298a637beb18cdd0ff760c73cc6e77bf5d354fd1ce14dd164f0ff"
_SCORE_TOKENIZER = "92f1a88cf1ab1d4e2e7bf549f0ca3fb22c2a2b7026c719a521f84bdd253e0bac"
_SEPARATE = {
    "small": (
        "61a32a90eb5c8296c059de5dbc71fb0ead941b17",
        "3b9804da68ff9fa249f8e6bdfcf18dde554b824684ce80ca1c04a8555569b8cc",
        "0194ad766d2ff796cbe4d9ce6cbb15fe5b28a90d",
        "32a1f9a2efaa8f680aadb83ff0bf0ea9ebd9411e7c7010c7b1580f7864c188f0",
    ),
    "base": (
        "8c9f4319b2c4438679ee054e227440ede8457298",
        "7d1ca50f857bbe0ab8f33e2c489e0febbd34cbfbc5717f681b81d932845e24a9",
        "cf17f011c09004fdf98fa3a10b4177c2d495456c",
        "5cdf7746aa4e7e826f5987c4c62fdb3e28b109c7fbf11e0b56999ac40c527002",
    ),
}
_PRIOR_ENCODERS = {
    ("small", "0194ad766d2ff796cbe4d9ce6cbb15fe5b28a90d"): (
        "32a1f9a2efaa8f680aadb83ff0bf0ea9ebd9411e7c7010c7b1580f7864c188f0",
        _MASK_TOKENIZER,
    ),
    ("small", "17bb1b283f7d96abe9a0a1518a5a144222f17bee"): (
        "bae5d31d082ef5722e5dbe3035c3c410dfc14610a7b1b294cbdb39ae2aa67bc4",
        _SCORE_TOKENIZER,
    ),
    ("base", "cf17f011c09004fdf98fa3a10b4177c2d495456c"): (
        "5cdf7746aa4e7e826f5987c4c62fdb3e28b109c7fbf11e0b56999ac40c527002",
        _MASK_TOKENIZER,
    ),
    ("base", "66b3b2af743c1a792fc1991328b712ba2b80750c"): (
        "b844b45645970d1fd00aee4c58f8ea5673e8da58b1cebdf6fbe6de7b4fcd3388",
        _SCORE_TOKENIZER,
    ),
}


def _encoder_spec(config, spec):
    if config["revision"] == spec["revision"]:
        return spec
    size = spec["size"]
    current, source, _, _ = _SEPARATE[size]
    file = f"onnx/notsosafety-text-{size}.int8.onnx"
    prior = _PRIOR_ENCODERS.get((size, config["revision"]))
    if (
        spec["revision"] != current
        or spec["files"][file]["sha256"] != source
        or spec["files"]["onnx/tokenizer.json"]["sha256"] not in (_MASK_TOKENIZER, _SCORE_TOKENIZER)
        or prior is None
    ):
        raise ValueError("Incompatible encoder revision")
    encoder, tok_sha = prior
    return {
        **spec,
        "revision": config["revision"],
        "files": {
            file: {"sha256": encoder},
            "onnx/tokenizer.json": {"sha256": tok_sha},
        },
    }


def _check_config(config, spec):
    size = spec["size"]
    if spec["precision"] != "int8":
        raise ValueError("Local censoring requires Text on CPU")
    source = spec["files"][f"onnx/notsosafety-text-{size}.int8.onnx"]["sha256"]
    width, encoder = _TAPS[source]
    kinds = config["kinds"]
    if config["format"] == "notsosafety-text-censor/2":
        # Both heads consume exactly the same token vectors. Validate the
        # original verifier metadata as well as its binding to this pair.
        verifier = config["verifier"]
        secondary = verifier["config"]
        if (
            set(verifier) != {"kind", "match", "config"}
            or verifier["kind"] != "insult"
            or verifier["match"] != "start"
            or "insult" not in kinds
            or secondary["format"] != "notsosafety-text-censor/1"
            or secondary["kinds"] != kinds
            or secondary["files"]["encoder.onnx"] != config["files"]["encoder.onnx"]
            or secondary["files"]["classifier.onnx"] != config["files"]["verifier.onnx"]
        ):
            raise ValueError("Incompatible insult verifier")
        _check_config(secondary, spec)
    elif config["format"] != "notsosafety-text-censor/1" or "verifier" in config:
        raise ValueError("Invalid token classifier version")
    if (
        config["size"] != size
        or config["revision"] != spec["revision"]
        or config["source_sha256"] != source
        or config["tokenizer_sha256"] != spec["files"]["onnx/tokenizer.json"]["sha256"]
        or config["hidden_size"] != width
        or config["layer"] != 11
        or config["window"] != 256
        or config["overlap"] != 64
        or config["tags"] != ["O", "B", "I"]
        or config["overlap_policy"] != "slur_over_insult"
        or config["decoder"] != "constrained_bio"
        or tuple(kinds) not in (NEURAL_KINDS, NEURAL_KINDS[:6])
        or set(config["thresholds"]) != set(kinds)
        or any(type(v) not in (float, int) or not 0 <= v <= 1 for v in config["thresholds"].values())
        or config["files"]["encoder.onnx"]["sha256"] != encoder
        or config["validation"]["score_max_abs"] != 0
        or not 0 <= config["validation"]["span_max_abs"] <= 1e-4
        or config["validation"]["messages"] < 16
        or config["diagnostic_rows"] < 1
        or any(not 0 < config["evaluation"][k] <= 1 for k in (*kinds, "all", "censor_true"))
    ):
        raise ValueError("Incompatible token classifier or unverified parity")
    for name in ("encoder.onnx", "classifier.onnx"):
        file = config["files"][name]
        if (
            type(file["size"]) is not int
            or not 0 < file["size"] <= 1024**3
            or not re.fullmatch("[a-f0-9]{64}", file["sha256"])
        ):
            raise ValueError("Invalid token classifier file")


class CensorPack:
    """A local classifier and encoder, with no downloads or implicit device changes."""

    def __init__(self, directory, spec):
        if spec["precision"] != "int8":
            raise ValueError("Local censoring requires Text on CPU")
        self.root = Path(directory).expanduser() / spec["size"]
        try:
            wrapper = json.loads((self.root / "censor.json").read_text(encoding="utf-8"))
            self._format = wrapper["format"]
            self._exclusions = None
            if self._format == "notsosafety-text-censor/3":
                self._exclusions = _exclusions(self.root, wrapper)
                self._exclusions_digest = wrapper["insult_exclusions"]["sha256"]
                config = wrapper["classifier"]
            else:
                config = wrapper
            encoder_spec = _encoder_spec(config, spec)
            _check_config(config, encoder_spec)
        except (OSError, TypeError, KeyError, ValueError) as exc:
            raise ValueError("Missing or incompatible local token classifier") from exc
        self._config = config
        self.separate_encoder = encoder_spec is not spec
        self._encoder_session = None
        self.kinds = frozenset(config["kinds"])
        self._session = None
        self._verifier = None
        self._lock = Lock()
        self._checked = set()

    def describe(self):
        return {
            "format": self._format,
            **({"insult_exclusions_sha256": self._exclusions_digest} if self._exclusions else {}),
            "size": self._config["size"],
            "revision": self._config["revision"],
            "device": "cpu",
            "separate_encoder": self.separate_encoder,
            "kinds": list(self._config["kinds"]),
            "diagnostic_rows": self._config["diagnostic_rows"],
            "diagnostic_f1": self._config["evaluation"]["all"],
            "default_f1": self._config["evaluation"]["censor_true"],
            "classifier_sha256": self._config["files"]["classifier.onnx"]["sha256"],
        }

    def _file(self, name):
        path = self.root / name
        if name not in self._checked:
            spec = self._config["files"][name]
            with path.open("rb") as stream:
                if not _copy_verified(stream, spec):
                    raise ValueError("Missing or corrupt local token classifier")
            self._checked.add(name)
        return path

    def verify(self):
        with self._lock:
            self._file("encoder.onnx")
            self._file("classifier.onnx")
            if "verifier" in self._config:
                self._file("verifier.onnx")

    def encoder(self, spec):
        _check_config(self._config, spec)
        with self._lock:
            return self._file("encoder.onnx")

    def _mask_encoder(self, threads):
        with self._lock:
            if self._encoder_session is None:
                import onnxruntime as ort

                options = ort.SessionOptions()
                options.intra_op_num_threads = threads
                options.inter_op_num_threads = 1
                self._encoder_session = ort.InferenceSession(
                    str(self._file("encoder.onnx")),
                    options,
                    providers=["CPUExecutionProvider"],
                )
            return self._encoder_session

    def _classifier(self, threads, *, verify=False):
        with self._lock:
            session = self._verifier if verify else self._session
            if session is None:
                import onnxruntime as ort

                config = self._config["verifier"]["config"] if verify else self._config
                filename = "verifier.onnx" if verify else "classifier.onnx"
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = threads
                opts.inter_op_num_threads = 1
                session = ort.InferenceSession(
                    str(self._file(filename)), opts, providers=["CPUExecutionProvider"]
                )
                meta = session.get_modelmeta().custom_metadata_map
                expected = {k: v for k, v in config.items() if k not in ("files", "validation")}
                if json.loads(meta["censor"]) != expected:
                    raise ValueError("The classifier and its metadata do not match")
                if verify:
                    self._verifier = session
                else:
                    self._session = session
            return session

    def _spans(self, text, offsets, vectors, threads):
        from ..text_censor import decode_neural

        def predict(config, *, verify=False):
            session = self._classifier(threads, verify=verify)
            (logits,) = session.run(["span_logits"], {"hidden": vectors})
            return decode_neural(text, offsets, logits, config["kinds"], config["thresholds"])

        spans = predict(self._config)
        if self._exclusions:
            return [
                s
                for s in spans
                if s["kind"] != "insult" or not _excluded(text, s["start"], s["end"], self._exclusions)
            ]
        if "verifier" not in self._config or not any(s["kind"] == "insult" for s in spans):
            return spans
        # Verify decoded character starts, including any spans reported as
        # bypassed. Never introduce a new span or change another label.
        secondary = predict(self._config["verifier"]["config"], verify=True)
        accepted = {s["start"] for s in secondary if s["kind"] == "insult"}
        return [s for s in spans if s["kind"] != "insult" or s["start"] in accepted]

    def close(self):
        with self._lock:
            self._encoder_session = None
            self._session = None
            self._verifier = None
            self._checked.clear()

    def score(self, model, text, *, limit, threads):
        import numpy as np

        from ..text_censor import windows

        tokens = model.tokenizer.encode(text)
        if len(tokens) > limit:
            raise ValueError(f"Text exceeds the limit of {limit} tokens")
        ids = tokens.ids
        n = len(ids) - 2

        def feed(sequence):
            batch = np.asarray([sequence], dtype=np.int64)
            return {"input_ids": batch, "attention_mask": np.ones_like(batch)}

        width = self._config["window"] - 2
        if n <= width and not self.separate_encoder:
            scores, hidden = model.session.run(["probs", _OUTPUT], feed(ids))
            scores = model.checked(scores, 1)
        else:
            # Always score the complete input with the active moderation model.
            scores = model.predict(**feed(ids))
        named = model.named(scores[0])
        try:
            if n < 1 or tokens.special_tokens_mask != [1] + [0] * n + [1]:
                raise ValueError("Unexpected token boundaries")
            vectors = np.empty((n, self._config["hidden_size"]), dtype=np.float32)
            if self.separate_encoder:
                import onnxruntime as ort

                encoder = self._mask_encoder(threads)
                # The final moderation layers of the mask encoder are not needed.
                run_options = ort.RunOptions()
                run_options.only_execute_path_to_fetches = True
            for a, b, lo, hi in windows(n, width, self._config["overlap"]):
                if self.separate_encoder or n > width:
                    chunk = [ids[0], *ids[1 + a : 1 + b], ids[-1]]
                    if self.separate_encoder:
                        (hidden,) = encoder.run([_OUTPUT], feed(chunk), run_options)
                    else:
                        (hidden,) = model.session.run([_OUTPUT], feed(chunk))
                if hidden.shape != (1, b - a + 2, vectors.shape[1]):
                    raise ValueError("Invalid token features")
                vectors[lo:hi] = hidden[0, 1 + lo - a : 1 + hi - a]
            spans = self._spans(text, tokens.offsets[1:-1], vectors, threads)
        except Exception:  # noqa: BLE001 - preserve valid original moderation on a token-only failure
            return named, None
        return named, spans
