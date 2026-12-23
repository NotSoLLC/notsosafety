"""ONNX Runtime text moderation and Unicode token span decoding."""

from __future__ import annotations

import json
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np

from .censor_rules import (
    ALL_BUILTIN_KINDS,
    DEFAULT_TRUE_PRESET,
    LANGUAGE_PRESET,
    NEURAL_KINDS,
    PRIVACY_PRESET,
    REPLACEMENT_STYLES,
    RULE_ONLY_KINDS,
    _sequence,
    apply_replacements,
    compile_custom,
    exclude_plates,
    find_structured_rule_spans,
    match_custom,
    resolve_censor_selection,
)
from .contact_rules import apply_contact_rules

__all__ = [
    "ALL_BUILTIN_KINDS",
    "DEFAULT_TRUE_PRESET",
    "LANGUAGE_PRESET",
    "NEURAL_KINDS",
    "PRIVACY_PRESET",
    "REPLACEMENT_STYLES",
    "RULE_ONLY_KINDS",
    "OnnxTextCensor",
    "apply_contact_rules",
    "apply_replacements",
    "decode_bio_spans",
    "decode_neural",
    "find_custom_spans",
    "find_structured_rule_spans",
    "resolve_censor_selection",
    "resolve_overlaps_slur_over_insult",
    "viterbi_bio_np",
    "windows",
]


def find_custom_spans(
    text: str,
    censor_words: Sequence[str] = (),
    censor_patterns: Sequence[str] = (),
) -> list[dict]:
    if not censor_words and not censor_patterns:
        return []
    compiled = compile_custom(_sequence(censor_words, 128), _sequence(censor_patterns, 16))
    return match_custom(text, compiled)


def resolve_overlaps_slur_over_insult(spans: list[dict]) -> list[dict]:
    slurs = [s for s in spans if s["kind"] == "slur"]
    if not slurs:
        return list(spans)
    out = []
    for s in spans:
        if s["kind"] == "insult" and any(
            max(s["start"], sl["start"]) < min(s["end"], sl["end"]) for sl in slurs
        ):
            continue
        out.append(s)
    return out


def windows(length: int, width: int, overlap: int):
    if length < 1 or not (0 <= overlap < width):
        raise ValueError("Invalid sequence length or window overlap")
    a = lo = 0
    while True:
        b = min(a + width, length)
        hi = b if b == length else b - overlap // 2
        yield a, b, lo, hi
        if b == length:
            return
        a, lo = b - overlap, hi


def viterbi_bio_np(token_logits_3k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode the most likely sequence of valid beginning, inside and outside tags."""
    n = token_logits_3k.shape[0]
    kinds = token_logits_3k.shape[1] // 3
    logits = token_logits_3k.reshape(n, kinds, 3).astype(np.float32)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=-1, keepdims=True)

    best = logits[0].copy()
    best[:, 2] = -np.inf
    previous = np.empty((n, kinds, 3), dtype=np.int8)
    col = np.arange(kinds)
    for i in range(1, n):
        previous[i, :, :2] = best.argmax(axis=1)[:, None]
        previous[i, :, 2] = best[:, 1:].argmax(axis=1) + 1
        best = logits[i] + best[col[:, None], previous[i]]
    tags = np.empty((n, kinds), dtype=np.int8)
    tags[-1] = best.argmax(axis=1)
    for i in range(n - 1, 0, -1):
        tags[i - 1] = previous[i, col, tags[i]]
    return tags, probs[np.arange(n)[:, None], col, tags]


def decode_bio_spans(
    text: str,
    offsets: list[tuple[int, int]],
    tags: np.ndarray,
    scores: np.ndarray,
    schema: Sequence[str],
) -> list[dict]:
    spans: list[dict] = []
    for k, kind in enumerate(schema):
        i = 0
        while i < len(offsets):
            if tags[i, k] == 0:
                i += 1
                continue
            j = i + 1
            while j < len(offsets) and tags[j, k] == 2:
                j += 1
            a, b = offsets[i][0], offsets[j - 1][1]
            while a < b and text[a].isspace():
                a += 1
            while b > a and text[b - 1].isspace():
                b -= 1
            if b > a:
                spans.append({"kind": kind, "start": a, "end": b, "score": float(scores[i:j, k].mean())})
            i = j
    return spans


def decode_neural(text, offsets, logits, kinds, thresholds):
    """Decode and threshold full-precision predictions before resolving overlaps."""
    if (
        not offsets
        or logits.shape != (len(offsets), len(kinds) * 3)
        or not np.isfinite(logits).all()
        or any(not 0 <= a <= b <= len(text) for a, b in offsets)
    ):
        raise ValueError("Invalid token classification result")
    tags, scores = viterbi_bio_np(logits)
    raw = decode_bio_spans(text, offsets, tags, scores, kinds)
    return resolve_overlaps_slur_over_insult([s for s in raw if s["score"] >= thresholds[s["kind"]]])


class OnnxTextCensor:
    """Run a local Text ONNX export with optional combined token output."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        name: str | None = None,
        variant: str = "int8",
        threads: int = 2,
        max_length: int = 2048,
    ) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = Path(model_dir)
        if name is None:
            metas = sorted(p for p in folder.glob("notsosafety-text-*.json"))
            if len(metas) != 1:
                raise ValueError(f"Pass explicit name= in {folder}")
            meta_path = metas[0]
        else:
            meta_path = folder / f"{name}.json"

        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.labels: tuple[str, ...] = tuple(self.meta["labels"])
        self.max_length = min(int(self.meta.get("max_position_embeddings", 8192)), int(max_length))
        self.censor_meta: dict | None = self.meta.get("censor")

        if self.censor_meta is not None:
            onnx_rel = self.censor_meta["files"].get(variant) or self.censor_meta["files"]["fp32"]
            self.neural_kinds: tuple[str, ...] = tuple(self.censor_meta["kinds"])
            self.span_thresholds: dict[str, float] = {
                k: float(v) for k, v in self.censor_meta["thresholds"].items()
            }
            win = self.censor_meta.get("windowing") or {"window": 256, "overlap": 64}
            self.window_width = int(win["window"])
            self.window_overlap = int(win["overlap"])
        else:
            onnx_rel = self.meta["files"].get(variant) or self.meta["files"]["fp32"]
            self.neural_kinds = ()
            self.span_thresholds = {}
            self.window_width = 256
            self.window_overlap = 64

        self.onnx_path = str(folder / onnx_rel)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()

        cfg_tok_path = folder / "tokenizer_config.json"
        pad_id = 0
        if cfg_tok_path.is_file():
            tcfg = json.loads(cfg_tok_path.read_text(encoding="utf-8"))
            pad_tok = tcfg.get("pad_token")
            if isinstance(pad_tok, str):
                tid = self.tokenizer.token_to_id(pad_tok)
                if tid is not None:
                    pad_id = int(tid)
        self.pad_id = pad_id

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(threads))
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(self.onnx_path, opts, providers=["CPUExecutionProvider"])
        self.run_options = ort.RunOptions()
        self.run_options.only_execute_path_to_fetches = True
        self.output_names = {o.name for o in self.session.get_outputs()}
        self.has_span_output = "span_logits" in self.output_names

    def scan(
        self,
        text: str,
        *,
        censor=False,
        contact_rules: Collection[str] = (),
        censor_words: Sequence[str] = (),
        censor_patterns: Sequence[str] = (),
        censor_style: str = "mask",
        censor_character: str = "*",
    ) -> dict:
        if not isinstance(text, str):
            raise TypeError("Expected text to be a str")
        enabled, selected_kinds, use_custom = resolve_censor_selection(
            censor,
            available_neural_kinds=frozenset(self.neural_kinds),
            censor_words=censor_words,
            censor_patterns=censor_patterns,
        )
        if not text.strip():
            empty_scores = {lbl: 0.0 for lbl in self.labels}
            return {
                "scores": empty_scores,
                "censored_text": text if enabled else None,
                "spans": [],
                "censorship": (
                    {
                        "selected": sorted(selected_kinds | ({"custom"} if use_custom else set())),
                        "censored": [],
                        "bypassed": [],
                        "spans": [],
                    }
                    if enabled
                    else None
                ),
            }

        enc = self.tokenizer.encode(text)
        full_ids = enc.ids
        offsets = enc.offsets[1:-1]
        content_len = max(0, len(full_ids) - 2)
        need_neural_spans = enabled and bool(selected_kinds - frozenset(RULE_ONLY_KINDS))
        if need_neural_spans and not self.has_span_output:
            raise ValueError("Loaded ONNX model has no span_logits output")

        if len(full_ids) > self.max_length:
            raise ValueError("Text exceeds the model limit")

        # A short message needs a single encoder pass.
        if not need_neural_spans or content_len <= self.window_width - 2:
            ids_np = np.asarray([full_ids], dtype=np.int64)
            mask_np = np.ones_like(ids_np, dtype=np.int64)
            if need_neural_spans and content_len > 0:
                probs_out, span_out = self.session.run(
                    ["probs", "span_logits"],
                    {"input_ids": ids_np, "attention_mask": mask_np},
                    self.run_options,
                )
                owned_logits = span_out[0, 1 : 1 + content_len, :]
            else:
                (probs_out,) = self.session.run(
                    ["probs"],
                    {"input_ids": ids_np, "attention_mask": mask_np},
                    self.run_options,
                )
                owned_logits = None
        else:
            # Score a long message once for whole-message moderation
            # and batch 256-token / 64-overlap windows for untruncated span coverage.
            ids_np = np.asarray([full_ids], dtype=np.int64)
            (probs_out,) = self.session.run(
                ["probs"],
                {"input_ids": ids_np, "attention_mask": np.ones_like(ids_np, dtype=np.int64)},
                self.run_options,
            )
            win_chunks = []
            for a, b, lo, hi in windows(content_len, self.window_width - 2, self.window_overlap):
                wtoks = [full_ids[0], *full_ids[1 + a : 1 + b], full_ids[-1]]
                win_chunks.append((wtoks, 1 + lo - a, lo, hi - lo))
            max_w = max(len(x[0]) for x in win_chunks)
            b_ids = np.full((len(win_chunks), max_w), self.pad_id, dtype=np.int64)
            b_mask = np.zeros((len(win_chunks), max_w), dtype=np.int64)
            for idx, (wtoks, *_) in enumerate(win_chunks):
                b_ids[idx, : len(wtoks)] = wtoks
                b_mask[idx, : len(wtoks)] = 1
            (span_batch,) = self.session.run(
                ["span_logits"],
                {"input_ids": b_ids, "attention_mask": b_mask},
                self.run_options,
            )
            owned_logits = np.empty((content_len, 3 * len(self.neural_kinds)), dtype=np.float32)
            for idx, (_, off, dst, num) in enumerate(win_chunks):
                owned_logits[dst : dst + num] = span_batch[idx, off : off + num]

        scores = {lbl: round(float(v), 6) for lbl, v in zip(self.labels, probs_out[0])}
        if not enabled:
            return {"scores": scores, "censored_text": None, "spans": [], "censorship": None}

        above_threshold_neural: list[dict] = []
        if owned_logits is not None and content_len > 0:
            above_threshold_neural = decode_neural(
                text, offsets, owned_logits, self.neural_kinds, self.span_thresholds
            )

        above_threshold_neural = exclude_plates(text, above_threshold_neural)
        selected_neural_and_contact = apply_contact_rules(
            text,
            above_threshold_neural,
            kinds=selected_kinds & frozenset(self.neural_kinds),
            rules=contact_rules,
        )
        rule_hits = find_structured_rule_spans(text, selected_kinds)
        custom_hits = find_custom_spans(text, censor_words, censor_patterns) if use_custom else []

        active_spans = sorted(
            [*selected_neural_and_contact, *rule_hits, *custom_hits],
            key=lambda s: (s["start"], s["end"], s["kind"]),
        )
        censored_copy = apply_replacements(
            text,
            active_spans,
            style=censor_style,
            censor_character=censor_character,
        )

        # Record both selected and bypassed spans (`selected`, `censored`, `bypassed`, `spans`)
        audit_spans = []
        censored_kinds_set: set[str] = set()
        bypassed_kinds_set: set[str] = set()
        for sp in active_spans:
            censored_kinds_set.add(sp["kind"])
            entry = {k: v for k, v in sp.items() if k != "evidence"}
            entry["censored"] = True
            audit_spans.append(entry)
        for sp in above_threshold_neural:
            if sp["kind"] not in selected_kinds:
                bypassed_kinds_set.add(sp["kind"])
                audit_spans.append({**sp, "censored": False, "reason": "not_selected"})
        audit_spans.sort(key=lambda s: (s["start"], s["end"], s["kind"]))

        eff_selected = sorted(selected_kinds | ({"custom"} if use_custom else set()))
        return {
            "scores": scores,
            "censored_text": censored_copy,
            "spans": [{k: v for k, v in sp.items() if k != "evidence"} for sp in active_spans],
            "censorship": {
                "selected": eff_selected,
                "censored": sorted(censored_kinds_set),
                "bypassed": sorted(bypassed_kinds_set),
                "spans": audit_spans,
            },
        }
