"""Coverage and reference decisions for the inference accuracy observer."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from accuracy_chat import chat_vocabulary
from accuracy_metrics import validate_history, validate_step
from accuracy_suite import (
    DEFAULT_DECODE_TOKENS,
    DEFAULT_PREFILL_SCORE_TOKENS,
    DEFAULT_TOP_K,
    StepDist,
    build_long_context_specs,
    build_prefix_pair_specs,
    build_prompt_specs,
    compare_sequences,
    decode_completion_cutoff,
    first_divergence_index,
    token_ids_sha256,
)

if TYPE_CHECKING:
    from accuracy_chat import ChatVocabulary
    from accuracy_suite import (
        EngineAdapter,
        SequenceComparison,
        SequenceRun,
        ThresholdProfile,
        Thresholds,
    )

LONG_65K_CORE_MIN = 8


def _tokens(raw: object, size: int) -> list[int]:
    if (
        not isinstance(raw, list)
        or not raw
        or any(type(i) is not int or not 0 <= i < size for i in raw)
    ):
        raise ValueError("Expected nonempty token IDs in the pinned vocabulary")
    return raw


def _check_text(ids: list[int], pieces: list[bytes], text: str, bos: int | None) -> None:
    if bos is not None and (type(bos) is not int or ids[0] != bos):
        raise ValueError("Missing reference BOS token")
    if b"".join(pieces[ids[i]] for i in range(int(bos is not None), len(ids))) != text.encode():
        raise ValueError("Reference prompt does not match the prescribed text")


def _validate_prefix(
    case: dict[str, Any], ref: dict[str, Any], pieces: list[bytes], spec: tuple[str, str, str]
) -> None:
    shared, primer, recall = spec
    size, n = len(pieces), case.get("shared_len")
    a, b = (_tokens(case.get(field), size) for field in ("primer_ids", "recall_ids"))
    if type(n) is not int or not 0 < n < min(len(a), len(b)) or a[:n] != b[:n]:
        raise ValueError("Invalid prefix sharing")
    _check_text(a[:n], pieces, shared, ref.get("bos_token_id"))
    _check_text(a[n:], pieces, primer, None)
    _check_text(b[n:], pieces, recall, None)
    if len(_tokens(case.get("recall_continuation_ids"), size)) != ref["prefill_score_tokens"]:
        raise ValueError("Incomplete prefix continuation")


def _validate_case(
    case: dict[str, Any], ref: dict[str, Any], pieces: list[bytes], text: str
) -> None:
    size = len(pieces)
    ids = _tokens(case.get("prompt_ids"), size)
    if case.get("prompt_tokens") != len(ids) or case.get("prompt_sha256") != token_ids_sha256(ids):
        raise ValueError("Reference prompt length or SHA-256 mismatch")
    _check_text(ids, pieces, text, ref.get("bos_token_id"))
    cont = _tokens(case.get("continuation_ids"), size)
    decoded = _tokens(case.get("decode_output_ids"), size)
    if (
        len(decoded) != ref["decode_tokens"]
        or len(cont) != ref["prefill_score_tokens"]
        or cont != decoded[: len(cont)]
    ):
        raise ValueError("Incomplete or shifted teacher-forced continuation")
    for field, history in (("prefill_steps", cont), ("decode_steps", decoded)):
        rows = case.get(field)
        if not isinstance(rows, list) or len(rows) != len(history):
            raise ValueError(f"Missing or truncated {field}")
        for expected, row in zip(history, rows, strict=True):
            step = StepDist.from_dict(row)
            if step.token_id != expected or len(step.top) != ref["top_k"]:
                raise ValueError(f"Wrong {field} token or width")
            validate_step(step, size, greedy=field == "decode_steps")


def validate_full_reference(
    ref: dict[str, Any] | None, model: str, served: str, vocabulary: ChatVocabulary | None = None
) -> None:
    if (
        not ref
        or ref.get("engine") != "vllm"
        or ref.get("model") != model
        or not model
        or served != model
    ):
        raise ValueError("Full accuracy requires a matching vLLM reference and served model")
    if (
        ref.get("top_k") != DEFAULT_TOP_K
        or ref.get("decode_tokens", 0) < DEFAULT_DECODE_TOKENS
        or ref.get("prefill_score_tokens", 0) < DEFAULT_PREFILL_SCORE_TOKENS
    ):
        raise ValueError("Insufficient reference coverage")
    prompts = {"cases": build_prompt_specs(), "long_context_cases": build_long_context_specs()}
    prefixes = build_prefix_pair_specs()
    for field, expected in (*prompts.items(), ("prefix_pairs", prefixes)):
        cases = ref.get(field)
        if not isinstance(cases, dict) or expected.keys() != cases.keys():
            raise ValueError(f"Incomplete reference {field} or unknown prompt")
    if vocabulary is None:
        raise ValueError("Full coverage requires a pinned tokenizer")
    pieces = [b""] * len(vocabulary.ids)
    for piece, tid in vocabulary.ids.items():
        pieces[tid] = piece
    for field, texts in prompts.items():
        for name, text in texts.items():
            _validate_case(ref[field][name], ref, pieces, text)
    for name, spec in prefixes.items():
        _validate_prefix(ref["prefix_pairs"][name], ref, pieces, spec)


def load_reference(
    path: str, adapter: EngineAdapter, *, require_full: bool
) -> tuple[dict[str, Any] | None, str | None, ChatVocabulary | None]:
    pin = os.environ.get("SGLANG_ACCURACY_REF_SHA256", "").strip()
    if not path:
        if require_full or pin:
            raise ValueError("Missing SGLANG_ACCURACY_REF")
        return None, None, None
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if (require_full or pin) and digest != pin:
        raise ValueError("Missing or mismatched SGLANG_ACCURACY_REF_SHA256")
    ref = json.loads(data)
    if not isinstance(ref, dict):
        raise TypeError("Expected a reference object")
    if not require_full:
        return ref, digest, None
    info = adapter.info
    vocabulary = chat_vocabulary(info, adapter.model)
    if vocabulary is None or info.get("model_path") != str(vocabulary.path.parent):
        raise ValueError("Full coverage requires a pinned tokenizer matching the model directory")
    validate_full_reference(ref, adapter.model, info.get("served_model_name", ""), vocabulary)
    adapter.vocab_size = len(vocabulary.ids)
    return ref, digest, vocabulary


def validate_peer(primary: EngineAdapter, peer: EngineAdapter, label: str) -> None:
    peer_graph = label.lower() == "graph"
    primary_graph = not peer_graph
    if (
        peer.info.get("batch_cuda_graphs") is not peer_graph
        or primary.info.get("batch_cuda_graphs") is not primary_graph
    ):
        raise ValueError("Peer graph modes do not match their labels")
    for field in ("model_path", "tokenizer_path", "served_model_name", "dp_size"):
        if not primary.info.get(field) or primary.info[field] != peer.info.get(field):
            raise ValueError(f"Peer identity mismatch for {field}")


@dataclass(frozen=True)
class AccuracyEnv:
    adapter: EngineAdapter
    server_info: dict[str, Any]
    reference: dict[str, Any] | None
    profile: ThresholdProfile
    report: dict[str, Any]
    require_full: bool = False
    vocabulary: ChatVocabulary | None = None

    def check_reference(
        self, comp: SequenceComparison, thresholds: Thresholds, label: str
    ) -> list[str]:
        ref = self.reference or {}
        model = self.report["model"]
        verified = (
            self.require_full
            and self.vocabulary is not None
            and self.profile.name == "deepseek"
            and model.lower().startswith("deepseek-")
            and ref.get("engine") == "vllm"
            and ref.get("model") == self.server_info.get("served_model_name") == model
            and ref.get("top_k") == DEFAULT_TOP_K
        )
        return comp.check(thresholds, label, concentrated_support=verified)

    def long_thresholds(self) -> Thresholds:
        th = self.profile.cross_engine
        if self.profile.name == "deepseek":
            return replace(th, head_max_abs_diff=6.0, mean_abs_diff=1.20)
        return th

    def compare_decode(
        self, ref: tuple[StepDist, ...], run: SequenceRun, label: str, *, long_context: bool = False
    ) -> tuple[dict[str, Any], list[str]]:
        ids = tuple(step.token_id for step in ref)
        if not ids or len(ids) != len(run.output_ids) or len(run.decode_steps) != len(ids):
            raise ValueError(f"{label}: missing or unequal decode observations")
        width = (self.reference or {}).get("top_k")
        validate_history(ref, ids, self.adapter.vocab_size, width)
        validate_history(run.decode_steps, run.output_ids, self.adapter.vocab_size, width)
        cutoff = decode_completion_cutoff(ids, self.reference, self.server_info)
        split = first_divergence_index(ids, run.output_ids)
        div = split if split is not None and split < cutoff else None
        matched = len(ids) if split is None else split + 1
        length = min(matched, cutoff)
        th = self.profile.cross_engine
        comp = compare_sequences(
            ref[:length], run.decode_steps[:length], tie_margin=th.tie_margin, decode=True
        )
        raw = comp.check(self.long_thresholds() if long_context else th, label)
        standard = comp.check(th, label) if long_context else self.check_reference(comp, th, label)
        eligible = (
            long_context
            and self.profile.name == "deepseek"
            and div == 0
            and _contains_core(ids[6 : cutoff - 1], run.output_ids)
        )
        historical = [] if eligible else raw
        result = {
            **asdict(comp),
            "first_ref_divergence": div,
            "raw_failures": raw,
            "standard_failures": standard,
            "historical_failures": historical,
            "decode_core_exception_eligible": eligible,
            "decode_core_exception": eligible and not self.require_full,
        }
        if not self.require_full:
            return result, historical if long_context else standard
        full = comp
        if matched != length:
            full = compare_sequences(
                ref[:matched], run.decode_steps[:matched], tie_margin=th.tie_margin, decode=True
            )
        observed = full.check(th, label) if long_context else self.check_reference(full, th, label)
        result["full_history"] = {
            **asdict(full),
            "first_ref_divergence": split,
            "failures": observed,
        }
        return result, list(dict.fromkeys(standard + observed))


def _contains_core(core: tuple[int, ...], output: tuple[int, ...]) -> bool:
    size = len(core)
    return size >= LONG_65K_CORE_MIN and any(
        output[i : i + size] == core for i in range(len(output) - size + 1)
    )
