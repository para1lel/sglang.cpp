"""First-principles accuracy harness for sglang.cpp and pinned vLLM servers."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from accuracy_metrics import checked_scores, distribution_evidence, head_gap, validate_step
from live_http import ApiClient

if TYPE_CHECKING:
    from accuracy_metrics import DistributionEvidence, HeadGap

DEFAULT_TOP_K = 20
DEFAULT_DECODE_TOKENS = 24
DEFAULT_PREFILL_SCORE_TOKENS = 16
DEFAULT_TIMEOUT = 300.0
TOKEN_ID_RE = re.compile(r"^token_id:(\d+)$")
HEAD_LOGPROB_FLOOR = -5.0
LONG_2K_RECORDS = 84
LONG_4K_RECORDS = 172
LONG_65K_RECORDS = 2400
LONG_65K_MIN_TOKENS = 65536
PREFIX_SHORT_RECORDS = 38
PREFIX_LONG_RECORDS = 68
PREFIX_4K_RECORDS = 132


@dataclass(frozen=True)
class StepDist:
    token_id: int
    logprob: float
    top: tuple[tuple[int, float], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_id": self.token_id,
            "logprob": self.logprob,
            "top": [[tid, lp] for tid, lp in self.top],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> StepDist:
        pairs = tuple((tid, lp) for tid, lp in raw["top"])
        return cls(token_id=raw["token_id"], logprob=raw["logprob"], top=pairs)


@dataclass(frozen=True)
class RequestOptions:
    with_logprobs: bool = True
    top_k: int = DEFAULT_TOP_K
    cache_salt: str = ""


@dataclass(frozen=True)
class SequenceRun:
    prompt_tokens: int
    cached_tokens: int
    output_ids: tuple[int, ...]
    prefill_steps: tuple[StepDist, ...]
    decode_steps: tuple[StepDist, ...]
    mtp_drafted_tokens: int
    mtp_accepted_tokens: int
    mtp_rounds: int


@dataclass(frozen=True)
class Thresholds:
    min_shared_tokens: int
    head_max_abs_diff: float
    head_mean_abs_diff: float
    mean_abs_diff: float
    max_js: float
    mean_js: float
    tie_margin: float
    max_hard_top1_mismatches: int


@dataclass(frozen=True)
class ThresholdProfile:
    name: str
    cross_engine: Thresholds
    prefix_cache: Thresholds
    concurrent: Thresholds
    peer_mode: Thresholds
    strict_peer: Thresholds


STRICT_SELF_THRESHOLDS = Thresholds(
    min_shared_tokens=18,
    head_max_abs_diff=0.15,
    head_mean_abs_diff=0.05,
    mean_abs_diff=0.20,
    max_js=0.01,
    mean_js=0.002,
    tie_margin=0.10,
    max_hard_top1_mismatches=0,
)

CROSS_ENGINE_THRESHOLDS = Thresholds(
    min_shared_tokens=12,
    head_max_abs_diff=1.50,
    head_mean_abs_diff=0.20,
    mean_abs_diff=0.50,
    max_js=0.05,
    mean_js=0.01,
    tie_margin=0.40,
    max_hard_top1_mismatches=0,
)

SELF_CONSISTENCY_THRESHOLDS = Thresholds(
    min_shared_tokens=13,
    head_max_abs_diff=0.80,
    head_mean_abs_diff=0.15,
    mean_abs_diff=0.35,
    max_js=0.04,
    mean_js=0.008,
    tie_margin=0.30,
    max_hard_top1_mismatches=0,
)

DEEPSEEK_CROSS_THRESHOLDS = Thresholds(
    min_shared_tokens=6,
    head_max_abs_diff=4.00,
    head_mean_abs_diff=0.75,
    mean_abs_diff=0.90,
    max_js=0.40,
    mean_js=0.05,
    tie_margin=0.40,
    max_hard_top1_mismatches=3,
)

DEEPSEEK_BATCH_THRESHOLDS = Thresholds(
    min_shared_tokens=8,
    head_max_abs_diff=5.50,
    head_mean_abs_diff=1.15,
    mean_abs_diff=1.25,
    max_js=0.25,
    mean_js=0.08,
    tie_margin=1.05,
    max_hard_top1_mismatches=1,
)

THRESHOLD_PROFILES: dict[str, ThresholdProfile] = {
    "qwen": ThresholdProfile(
        name="qwen",
        cross_engine=CROSS_ENGINE_THRESHOLDS,
        prefix_cache=SELF_CONSISTENCY_THRESHOLDS,
        concurrent=STRICT_SELF_THRESHOLDS,
        peer_mode=SELF_CONSISTENCY_THRESHOLDS,
        strict_peer=STRICT_SELF_THRESHOLDS,
    ),
    "deepseek": ThresholdProfile(
        name="deepseek",
        cross_engine=DEEPSEEK_CROSS_THRESHOLDS,
        prefix_cache=DEEPSEEK_BATCH_THRESHOLDS,
        concurrent=DEEPSEEK_BATCH_THRESHOLDS,
        peer_mode=DEEPSEEK_BATCH_THRESHOLDS,
        strict_peer=STRICT_SELF_THRESHOLDS,
    ),
    "baseline": ThresholdProfile(
        name="baseline",
        cross_engine=STRICT_SELF_THRESHOLDS,
        prefix_cache=SELF_CONSISTENCY_THRESHOLDS,
        concurrent=STRICT_SELF_THRESHOLDS,
        peer_mode=STRICT_SELF_THRESHOLDS,
        strict_peer=STRICT_SELF_THRESHOLDS,
    ),
}


def resolve_threshold_profile(
    model: str,
    server_info: dict[str, Any],
    override: str = "",
) -> ThresholdProfile:
    key = override.strip().lower()
    if key:
        if key not in THRESHOLD_PROFILES:
            allowed = ", ".join(sorted(THRESHOLD_PROFILES))
            raise ValueError(f"Unknown accuracy profile {key!r}; expected one of: {allowed}")
        return THRESHOLD_PROFILES[key]
    hint = f"{model} {server_info.get('model_path', '')} {server_info.get('model', '')}".lower()
    if "deepseek" in hint or int(server_info.get("ep_size", 1)) > 1:
        return THRESHOLD_PROFILES["deepseek"]
    return THRESHOLD_PROFILES["qwen"]


@dataclass(frozen=True)
class StepComparison:
    position: int
    shared_tokens: int
    head_shared_tokens: int
    head_max_abs_diff: float
    head_mean_abs_diff: float
    max_abs_diff: float
    mean_abs_diff: float
    kl_ref_cand: float | None
    js_divergence: float
    evidence: DistributionEvidence
    head_gap: HeadGap
    concentrated: bool
    ref_top1: int
    cand_top1: int
    ref_top1_lp: float
    ref_cand_top1_lp: float | None
    top1_match: bool
    hard_top1_mismatch: bool


@dataclass(frozen=True)
class SequenceComparison:
    steps_compared: int
    min_shared_tokens: int
    head_max_abs_diff: float
    head_mean_abs_diff: float
    max_abs_diff: float
    mean_abs_diff: float
    max_kl: float | None
    mean_kl: float | None
    max_js: float
    mean_js: float
    top1_matches: int
    near_tie_flips: int
    hard_top1_mismatches: int
    worst_step: dict[str, Any] | None
    min_unconcentrated_shared: int | None = None
    concentrated_positions: list[int] = field(default_factory=list)
    mean_shared_js: float = 0.0
    mean_upper_js: float = 0.0
    min_shared_step: dict[str, Any] | None = None
    first_step: StepComparison | None = None
    top1_flips: list[StepComparison] = field(default_factory=list)
    worst_head_gap: HeadGap | None = None

    def check(
        self, thresholds: Thresholds, label: str, *, concentrated_support: bool = False
    ) -> list[str]:
        failures: list[str] = []
        if self.steps_compared == 0:
            return [f"{label}: zero steps compared"]
        overlap = self.min_shared_tokens
        if concentrated_support and thresholds == DEEPSEEK_CROSS_THRESHOLDS:
            overlap = self.min_unconcentrated_shared
        if overlap is not None and overlap < thresholds.min_shared_tokens:
            failures.append(
                f"{label}: min_shared_tokens={overlap} < {thresholds.min_shared_tokens}"
            )
        gates = ("head_max_abs_diff", "head_mean_abs_diff", "mean_abs_diff", "max_js", "mean_js")
        for name in gates:
            value, cap = getattr(self, name), getattr(thresholds, name)
            if value > cap:
                decimals = 5 if name.endswith("js") else 4
                failures.append(f"{label}: {name}={value:.{decimals}f} > {cap:.{decimals}f}")
        gap = self.worst_head_gap
        if gap and gap.abs_diff_lower > thresholds.head_max_abs_diff >= self.head_max_abs_diff:
            failures.append(
                f"{label}: token {gap.token_id} at step {gap.position} has a logprob gap "
                f">= {gap.abs_diff_lower:.4f} > {thresholds.head_max_abs_diff:.4f}"
            )
        if self.hard_top1_mismatches > thresholds.max_hard_top1_mismatches:
            failures.append(
                f"{label}: hard_top1_mismatches={self.hard_top1_mismatches} "
                f"> {thresholds.max_hard_top1_mismatches}"
            )
        return failures


def _parse_vllm_token_id(label: str) -> int:
    match = TOKEN_ID_RE.fullmatch(label)
    if match is None:
        raise ValueError(f"Expected token_id:<int> from vLLM, got {label!r}")
    return int(match.group(1))


def _sort_top(pairs: list[tuple[int, float]], width: int) -> tuple[tuple[int, float], ...]:
    ordered = sorted(pairs, key=lambda item: (-item[1], item[0]))
    return tuple(ordered[:width])


def _sglang_step(
    selected_row: list[Any],
    top_rows: list[list[Any]],
    width: int,
) -> StepDist:
    if len(top_rows) != width:
        raise ValueError(f"Expected {width} distinct native top logprobs")
    pairs = [(item[1], item[0]) for item in top_rows]
    return StepDist(selected_row[1], selected_row[0], _sort_top(pairs, width))


def _vllm_step(
    token_label: str,
    selected_lp: float,
    top_map: dict[str, float],
    width: int,
) -> StepDist:
    tid = _parse_vllm_token_id(token_label)
    pairs = [(_parse_vllm_token_id(key), float(val)) for key, val in top_map.items()]
    return StepDist(token_id=tid, logprob=float(selected_lp), top=_sort_top(pairs, width))


class EngineAdapter:
    def __init__(
        self,
        client: ApiClient,
        *,
        engine: str = "sglang",
        model: str = "",
        tokenizer_url: str = "",
        dp_rank: int | None = None,
    ) -> None:
        if engine not in {"sglang", "vllm"}:
            raise ValueError(f"Unsupported engine kind: {engine!r}")
        self.client = client
        self.tok_client = ApiClient(tokenizer_url, client.timeout) if tokenizer_url else None
        self.engine = engine
        self.model = model or self._discover_model()
        self.info = client.native_info() if engine == "sglang" else {}
        self.generate_client = client
        self.dp_rank = dp_rank
        self.observations: list[dict[str, Any]] | None = None
        self.vocab_size: int | None = None
        self._vllm_headers = None
        if dp_rank is not None:
            if type(dp_rank) is not int or dp_rank < 0:
                raise ValueError(f"Invalid DP rank {dp_rank!r}")
            if engine == "sglang":
                self.generate_client = client.backend(dp_rank, self.info["dp_size"])
            else:
                self._vllm_headers = {"X-data-parallel-rank": str(dp_rank)}

    def paired(self, case_index: int) -> EngineAdapter:
        """Bind all native legs of a comparison without moving other gateway requests."""
        if self.dp_rank is not None:
            return self
        size = self.info["dp_size"]
        rank = case_index % size
        paired = copy.copy(self)
        paired.dp_rank = rank
        paired.generate_client = self.client.backend(rank, size)
        return paired

    def _discover_model(self) -> str:
        models = self.client.ok_json("GET", "/v1/models")["data"]
        if not models:
            raise RuntimeError(f"No models reported by {self.client.base_url}")
        return str(models[0]["id"])

    def observe(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        native = path in {"/generate", "/v1/score"}
        client = self.generate_client if native else self.client
        rank = self.dp_rank if native else None
        if rank is not None:
            payload["data_parallel_rank"] = rank
        salt = payload.get("cache_salt")
        headers = {"X-Correlation-ID": salt} if salt else None
        if self.observations is None:
            return client.ok_json("POST", path, payload, headers=headers)
        record = {"endpoint": client.base_url + path, "rank": rank, "request": payload}
        self.observations.append(record)
        body = client.ok_json("POST", path, payload, headers=headers)
        record["response"] = body
        return body

    def _generate(self, payload: dict[str, Any], cfg: RequestOptions) -> dict[str, Any]:
        if cfg.cache_salt:
            payload["cache_salt"] = cfg.cache_salt
        return self.observe("/generate", payload)

    def tokenize(self, text: str, *, prepend_bos: int | None = None) -> list[int]:
        target = self.tok_client or self.client
        resp = target.ok_json(
            "POST",
            "/tokenize",
            payload={"model": self.model, "prompt": text},
        )
        ids = [int(tok) for tok in resp["tokens"]]
        if prepend_bos is not None and (not ids or ids[0] != prepend_bos):
            ids.insert(0, prepend_bos)
        return ids

    def score_prefill(
        self,
        full_ids: list[int],
        start_pos: int,
        opts: RequestOptions | None = None,
    ) -> SequenceRun:
        cfg = opts or RequestOptions()
        if start_pos < 1 or start_pos >= len(full_ids):
            raise ValueError(f"Invalid start_pos={start_pos} for length {len(full_ids)}")
        if self.engine == "sglang":
            return self._sglang_score_prefill(full_ids, start_pos, cfg)
        return self._vllm_score_prefill(full_ids, start_pos, cfg)

    def decode_greedy(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        opts: RequestOptions | None = None,
    ) -> SequenceRun:
        cfg = opts or RequestOptions()
        if self.engine == "sglang":
            return self._sglang_decode(prompt_ids, max_new_tokens, cfg)
        return self._vllm_decode(prompt_ids, max_new_tokens, cfg)

    def _sglang_score_prefill(
        self,
        full_ids: list[int],
        start_pos: int,
        cfg: RequestOptions,
    ) -> SequenceRun:
        payload: dict[str, Any] = {
            "input_ids": full_ids,
            "return_logprob": True,
            "top_logprobs_num": cfg.top_k,
            "logprob_start_len": start_pos - 1,
            "sampling_params": {"temperature": 0.0, "ignore_eos": True, "max_new_tokens": 1},
        }
        return self.parse_native(payload, self._generate(payload, cfg), vocab_size=self.vocab_size)

    @staticmethod
    def _prompt_steps(payload: dict[str, Any], meta: dict[str, Any]) -> tuple[StepDist, ...]:
        full_ids = payload["input_ids"]
        start_pos = payload["logprob_start_len"] + 1
        width = payload["top_logprobs_num"]
        in_sel = meta["input_token_logprobs"]
        in_top = meta["input_top_logprobs"]
        expected = len(full_ids) - start_pos + 1
        if len(in_sel) != expected or len(in_top) != expected:
            raise RuntimeError(
                f"Expected {expected} prompt logprob rows, got {len(in_sel)}/{len(in_top)}"
            )
        if not 0 < start_pos < len(full_ids) or type(in_sel[0][1]) is not int:
            raise ValueError("Invalid prompt logprob offset or ID")
        if in_sel[0][:2] != [None, full_ids[start_pos - 1]] or in_top[0] is not None:
            raise ValueError("Invalid prompt logprob sentinel")
        steps = tuple(
            _sglang_step(in_sel[idx], in_top[idx], width) for idx in range(1, len(in_sel))
        )
        if [step.token_id for step in steps] != full_ids[start_pos:]:
            raise ValueError("Prompt logprob IDs differ from the forced continuation")
        return steps

    def _sglang_decode(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        cfg: RequestOptions,
    ) -> SequenceRun:
        payload: dict[str, Any] = {
            "input_ids": prompt_ids,
            "sampling_params": {
                "temperature": 0.0,
                "ignore_eos": True,
                "max_new_tokens": max_new_tokens,
            },
        }
        if cfg.with_logprobs:
            payload["return_logprob"] = True
            payload["top_logprobs_num"] = cfg.top_k
        return self.parse_native(payload, self._generate(payload, cfg), vocab_size=self.vocab_size)

    @staticmethod
    def parse_native(
        payload: dict[str, Any], body: dict[str, Any], *, vocab_size: int | None = None
    ) -> SequenceRun:
        meta = body["meta_info"]
        ids = tuple(body["output_ids"])
        prompt = len(payload["input_ids"])
        count = payload["sampling_params"]["max_new_tokens"]
        cached = meta["cached_tokens"]
        counts = meta["prompt_tokens"], meta["completion_tokens"], len(ids)
        if any(type(v) is not int for v in counts) or counts != (prompt, count, count):
            raise ValueError(f"Native counts disagree with prompt={prompt} completion={count}")
        if type(cached) is not int or not 0 <= cached <= prompt:
            raise ValueError(f"Invalid cached_tokens={cached!r}")
        for tokens in (payload["input_ids"], ids):
            if any(type(i) is not int or i < 0 or (vocab_size and i >= vocab_size) for i in tokens):
                raise ValueError("Invalid native token ID")
        prefill = ()
        if "logprob_start_len" in payload:
            prefill = EngineAdapter._prompt_steps(payload, meta)
        decode_steps: tuple[StepDist, ...] = ()
        if payload.get("return_logprob"):
            decode_steps = tuple(
                _sglang_step(sel, top, payload["top_logprobs_num"])
                for sel, top in zip(
                    meta["output_token_logprobs"], meta["output_top_logprobs"], strict=True
                )
            )
            if tuple(step.token_id for step in decode_steps) != ids:
                raise ValueError("Native output logprob IDs differ from emitted IDs")
        for step in prefill:
            validate_step(step, vocab_size, greedy=False)
        greedy = payload["sampling_params"].get("temperature") == 0
        for step in decode_steps:
            validate_step(step, vocab_size, greedy=greedy)
        return SequenceRun(
            prompt_tokens=prompt,
            cached_tokens=cached,
            output_ids=ids,
            prefill_steps=prefill,
            decode_steps=decode_steps,
            mtp_drafted_tokens=int(meta.get("mtp_drafted_tokens", 0)),
            mtp_accepted_tokens=int(meta.get("mtp_accepted_tokens", 0)),
            mtp_rounds=int(meta.get("mtp_rounds", 0)),
        )

    def _vllm_score_prefill(
        self,
        full_ids: list[int],
        start_pos: int,
        cfg: RequestOptions,
    ) -> SequenceRun:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": full_ids,
            "temperature": 0.0,
            "max_tokens": 1,
            "ignore_eos": True,
            "logprobs": cfg.top_k,
            "echo": True,
            "return_token_ids": True,
            "return_tokens_as_token_ids": True,
        }
        if cfg.cache_salt:
            payload["cache_salt"] = cfg.cache_salt
        body = self.client.ok_json("POST", "/v1/completions", payload, headers=self._vllm_headers)
        choice = body["choices"][0]
        lp = choice["logprobs"]
        tokens = lp["tokens"]
        tok_lps = lp["token_logprobs"]
        top_lps = lp["top_logprobs"]
        n_prompt = len(full_ids)
        steps = tuple(
            _vllm_step(tokens[idx], tok_lps[idx], top_lps[idx], cfg.top_k)
            for idx in range(start_pos, n_prompt)
        )
        out_step = _vllm_step(tokens[n_prompt], tok_lps[n_prompt], top_lps[n_prompt], cfg.top_k)
        usage = body["usage"]
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        return SequenceRun(
            prompt_tokens=int(usage["prompt_tokens"]),
            cached_tokens=cached,
            output_ids=(out_step.token_id,),
            prefill_steps=steps,
            decode_steps=(out_step,),
            mtp_drafted_tokens=0,
            mtp_accepted_tokens=0,
            mtp_rounds=0,
        )

    def _vllm_decode(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        cfg: RequestOptions,
    ) -> SequenceRun:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt_ids,
            "temperature": 0.0,
            "max_tokens": max_new_tokens,
            "ignore_eos": True,
            "return_token_ids": True,
            "return_tokens_as_token_ids": True,
        }
        if cfg.with_logprobs:
            payload["logprobs"] = cfg.top_k
        if cfg.cache_salt:
            payload["cache_salt"] = cfg.cache_salt
        body = self.client.ok_json("POST", "/v1/completions", payload, headers=self._vllm_headers)
        choice = body["choices"][0]
        output_ids = tuple(int(tid) for tid in choice["token_ids"])
        decode_steps: tuple[StepDist, ...] = ()
        if cfg.with_logprobs:
            lp = choice["logprobs"]
            decode_steps = tuple(
                _vllm_step(lbl, slp, tmap, cfg.top_k)
                for lbl, slp, tmap in zip(
                    lp["tokens"], lp["token_logprobs"], lp["top_logprobs"], strict=True
                )
            )
        usage = body["usage"]
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        return SequenceRun(
            prompt_tokens=int(usage["prompt_tokens"]),
            cached_tokens=cached,
            output_ids=output_ids,
            prefill_steps=(),
            decode_steps=decode_steps,
            mtp_drafted_tokens=0,
            mtp_accepted_tokens=0,
            mtp_rounds=0,
        )


def compare_step(
    ref: StepDist,
    cand: StepDist,
    *,
    position: int,
    tie_margin: float,
) -> StepComparison:
    ref_map = checked_scores(ref.top, ref.token_id, ref.logprob)
    cand_map = checked_scores(cand.top, cand.token_id, cand.logprob)
    shared = sorted(ref_map.keys() & cand_map.keys())
    diffs = [abs(ref_map[tid] - cand_map[tid]) for tid in shared]
    max_diff = max(diffs) if diffs else float("inf")
    mean_diff = sum(diffs) / len(diffs) if diffs else float("inf")
    ref_top1, ref_top1_lp = ref.top[0]
    head_ids = [tid for tid in shared if tid == ref_top1 or ref_map[tid] >= HEAD_LOGPROB_FLOOR]
    head_diffs = [abs(ref_map[tid] - cand_map[tid]) for tid in head_ids]
    head_max = max(head_diffs) if head_diffs else float("inf")
    head_mean = sum(head_diffs) / len(head_diffs) if head_diffs else float("inf")
    evidence = distribution_evidence(ref_map, cand_map, shared)
    cand_top1 = cand.top[0][0]
    ref_cand_lp = ref_map.get(cand_top1)
    top1_match = cand_top1 == ref_top1
    hard_mismatch = not top1_match and (
        ref_cand_lp is None or (ref_top1_lp - ref_cand_lp) > tie_margin
    )
    return StepComparison(
        position=position,
        shared_tokens=len(shared),
        head_shared_tokens=len(head_ids),
        head_max_abs_diff=head_max,
        head_mean_abs_diff=head_mean,
        max_abs_diff=max_diff,
        mean_abs_diff=mean_diff,
        kl_ref_cand=evidence.shared_kl,
        js_divergence=evidence.lower_js,
        evidence=evidence,
        head_gap=head_gap(ref, cand, (ref_map, cand_map), HEAD_LOGPROB_FLOOR, position),
        concentrated=(
            top1_match
            and ref.token_id == cand.token_id
            and len(ref.top) == len(cand.top) == DEFAULT_TOP_K
            and max(evidence.reference_remainder, evidence.candidate_remainder)
            < math.exp(HEAD_LOGPROB_FLOOR)
            and {i for i, lp in ref.top if lp >= HEAD_LOGPROB_FLOOR}
            == {i for i, lp in cand.top if lp >= HEAD_LOGPROB_FLOOR}
        ),
        ref_top1=ref_top1,
        cand_top1=cand_top1,
        ref_top1_lp=ref_top1_lp,
        ref_cand_top1_lp=ref_cand_lp,
        top1_match=top1_match,
        hard_top1_mismatch=hard_mismatch,
    )


def compare_sequences(
    ref_steps: tuple[StepDist, ...],
    cand_steps: tuple[StepDist, ...],
    *,
    tie_margin: float,
    decode: bool = False,
) -> SequenceComparison:
    count = len(ref_steps)
    if count != len(cand_steps):
        raise ValueError("Cannot compare unequal score histories")
    if any(ref_steps[i].token_id != cand_steps[i].token_id for i in range(count - int(decode))):
        raise ValueError("Different forced IDs or history beyond the first decode split")
    if count == 0:
        inf = math.inf
        return SequenceComparison(0, 0, inf, inf, inf, inf, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, None)
    results = [
        compare_step(ref_steps[i], cand_steps[i], position=i, tie_margin=tie_margin)
        for i in range(count)
    ]
    worst = max(
        results,
        key=lambda item: (item.hard_top1_mismatch, item.js_divergence, item.head_max_abs_diff),
    )
    kl = [r.kl_ref_cand for r in results if r.kl_ref_cand is not None]
    return SequenceComparison(
        steps_compared=count,
        min_unconcentrated_shared=min(
            (r.shared_tokens for r in results if not r.concentrated), default=None
        ),
        concentrated_positions=[r.position for r in results if r.concentrated],
        mean_shared_js=math.fsum(r.evidence.shared_js for r in results) / count,
        mean_upper_js=math.fsum(r.evidence.upper_js for r in results) / count,
        min_shared_tokens=min(item.shared_tokens for item in results),
        min_shared_step=asdict(min(results, key=lambda item: item.shared_tokens)),
        first_step=results[0],
        top1_flips=[r for r in results if not r.top1_match],
        worst_head_gap=max((r.head_gap for r in results), key=lambda g: g.abs_diff_lower),
        head_max_abs_diff=max(item.head_max_abs_diff for item in results),
        head_mean_abs_diff=sum(item.head_mean_abs_diff for item in results) / count,
        max_abs_diff=max(item.max_abs_diff for item in results),
        mean_abs_diff=sum(item.mean_abs_diff for item in results) / count,
        max_kl=max(kl) if len(kl) == count else None,
        mean_kl=math.fsum(kl) / count if len(kl) == count else None,
        max_js=max(item.js_divergence for item in results),
        mean_js=sum(item.js_divergence for item in results) / count,
        top1_matches=sum(int(item.top1_match) for item in results),
        near_tie_flips=sum(not r.top1_match and not r.hard_top1_mismatch for r in results),
        hard_top1_mismatches=sum(int(item.hard_top1_mismatch) for item in results),
        worst_step=asdict(worst),
    )


def first_divergence_index(seq_a: tuple[int, ...], seq_b: tuple[int, ...]) -> int | None:
    limit = min(len(seq_a), len(seq_b))
    for idx in range(limit):
        if seq_a[idx] != seq_b[idx]:
            return idx
    return None


def decode_completion_cutoff(
    ref_ids: tuple[int, ...],
    reference: dict[str, Any] | None = None,
    server_info: dict[str, Any] | None = None,
) -> int:
    bos_id = reference.get("bos_token_id") if isinstance(reference, dict) else None
    raw_eos = reference.get("eos_token_id") if isinstance(reference, dict) else None
    if raw_eos is None and isinstance(server_info, dict) and server_info.get("model_path"):
        cfg_path = Path(str(server_info["model_path"])) / "config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            raw_eos = cfg.get("eos_token_id")
            bos_id = cfg.get("bos_token_id") if bos_id is None else bos_id
    if isinstance(raw_eos, int):
        eos_ids = {raw_eos}
    elif isinstance(raw_eos, list):
        eos_ids = {int(x) for x in raw_eos if isinstance(x, int)}
    else:
        eos_ids = set()
    special = eos_ids | ({int(bos_id)} if isinstance(bos_id, int) else set())
    seen_content = False
    for idx, tid in enumerate(ref_ids):
        if tid in eos_ids and seen_content:
            return idx + 1
        if isinstance(bos_id, int) and tid == bos_id and seen_content:
            return idx
        seen_content = seen_content or tid not in special
    return len(ref_ids)


def check_fastpath_tokens(
    ref_steps: tuple[StepDist, ...],
    ref_ids: tuple[int, ...],
    fast_ids: tuple[int, ...],
    *,
    tie_margin: float,
    label: str,
) -> tuple[int | None, str | None]:
    div = first_divergence_index(ref_ids, fast_ids)
    if len(ref_steps) != len(ref_ids) or len(ref_ids) != len(fast_ids) or not ref_ids:
        return div, f"{label}: unscorable fastpath, missing or unequal token rows"
    if div is None:
        return None, None
    for i in range(div):
        if ref_steps[i].token_id != ref_ids[i]:
            return div, f"{label}: unscorable at step {div}, LP history diverged at step {i}"
    step = ref_steps[div]
    top = dict(step.top)
    if not top or len(top) != len(step.top):
        return div, f"{label}: unscorable at step {div}, missing or duplicate top IDs"
    best, lp = step.top[0]
    left, right = ref_ids[div], fast_ids[div]
    if all(tid in top and lp - top[tid] <= tie_margin for tid in (left, right)):
        return div, None
    return div, (
        f"{label}: fastpath diverged at step {div} (top1={best} lp={lp:.4f}, "
        f"ref={left} ref_lp={top.get(left)}, fast={right} fast_lp={top.get(right)})"
    )


def _long_records(count: int, needle_a: str, needle_b: str, tag: str) -> str:
    mid = count // 2
    rows: list[str] = []
    for idx in range(count):
        if idx == 1:
            rows.append(f"[{tag}-{idx:04d}] PRIMARY_KEY={needle_a} status=verified.")
        elif idx == mid:
            rows.append(f"[{tag}-{idx:04d}] SECONDARY_KEY={needle_b} status=verified.")
        else:
            rows.append(
                f"[{tag}-{idx:04d}] host=node-{(idx * 7) % 97:02d} "
                f"shard={(idx * 13) % 64:02d} latency_us={120 + (idx * 19) % 400} "
                f"checksum={((idx + 17) * 2654435761) & 0xFFFF:04x}."
            )
    return "\n".join(rows)


def build_prompt_specs() -> dict[str, str]:
    long_2k = (
        "Telemetry archive:\n"
        + _long_records(LONG_2K_RECORDS, "ALPHA-7391", "BETA-4820", "REC2K")
        + "\nQuestion: State the exact PRIMARY_KEY and SECONDARY_KEY separated by a comma.\nAnswer:"
    )
    long_4k = (
        "Cluster audit log:\n"
        + _long_records(LONG_4K_RECORDS, "GAMMA-9154", "DELTA-2607", "REC4K")
        + "\nQuestion: Repeat PRIMARY_KEY then SECONDARY_KEY verbatim.\nAnswer:"
    )
    return {
        "short_factual": (
            "Complete the concise factual statement.\n"
            "Question: What is the chemical symbol for tungsten and its atomic number?\n"
            "Answer: The chemical symbol for tungsten is"
        ),
        "short_code": (
            "Write a clean Python function implementing binary search on a sorted list:\n"
            "def binary_search(items: list[int], target: int) -> int:\n"
        ),
        "short_math": (
            "Compute step by step without skipping arithmetic:\n"
            "Let f(x) = 3x^2 - 4x + 7. What is f(5) - f(2)?\n"
            "Solution:\n"
        ),
        "multiturn_chat": (
            "User: Remember that vault code is KESTREL-409 and backup city is Zurich.\n"
            "Assistant: Noted. Vault code KESTREL-409, backup city Zurich.\n"
            "User: Compute 17 * 23 and then restate both the vault code and backup city.\n"
            "Assistant: 17 * 23 ="
        ),
        "long_2k": long_2k,
        "long_4k": long_4k,
    }


def build_long_context_specs() -> dict[str, str]:
    long_65k = (
        "Long-context sparse audit log:\n"
        + _long_records(LONG_65K_RECORDS, "OMEGA-65536", "SIGMA-41029", "REC65K")
        + "\nQuestion: State the exact PRIMARY_KEY and SECONDARY_KEY separated by a comma.\n"
        "Answer:"
    )
    return {"long_65k": long_65k}


def build_prefix_pair_specs() -> dict[str, tuple[str, str, str]]:
    specs: dict[str, tuple[str, str, str]] = {}
    for name, count, needle in (
        ("prefix_short", PREFIX_SHORT_RECORDS, "ORION-1182"),
        ("prefix_long", PREFIX_LONG_RECORDS, "VEGA-6543"),
        ("prefix_4k", PREFIX_4K_RECORDS, "SIRIUS-8821"),
    ):
        shared = (
            f"Shared diagnostic context ({name}):\n"
            + _long_records(count, needle, f"{needle}-ALT", name.upper())
            + "\nEnd of shared block.\n"
        )
        primer_suffix = "Task A: Summarize the host count in one short sentence.\nAnswer:"
        recall_suffix = "Task B: Output the exact PRIMARY_KEY and SECONDARY_KEY.\nAnswer:"
        specs[name] = (shared, primer_suffix, recall_suffix)
    return specs


def token_ids_sha256(ids: list[int]) -> str:
    raw = json.dumps(ids, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class CaptureOptions:
    decode_tokens: int = DEFAULT_DECODE_TOKENS
    prefill_score_tokens: int = DEFAULT_PREFILL_SCORE_TOKENS
    top_k: int = DEFAULT_TOP_K
    bos_token_id: int | None = None
    include_long_65k: bool = False


def _capture_case(
    adapter: EngineAdapter,
    name: str,
    text: str,
    cfg: CaptureOptions,
    salt_base: str,
) -> dict[str, Any]:
    prompt_ids = adapter.tokenize(text, prepend_bos=cfg.bos_token_id)
    dec = adapter.decode_greedy(
        prompt_ids,
        cfg.decode_tokens,
        RequestOptions(
            with_logprobs=True,
            top_k=cfg.top_k,
            cache_salt=f"{salt_base}-dec-{name}",
        ),
    )
    continuation = list(dec.output_ids[: cfg.prefill_score_tokens])
    pre = adapter.score_prefill(
        prompt_ids + continuation,
        len(prompt_ids),
        RequestOptions(
            top_k=cfg.top_k,
            cache_salt=f"{salt_base}-pre-{name}",
        ),
    )
    return {
        "prompt_tokens": len(prompt_ids),
        "prompt_sha256": token_ids_sha256(prompt_ids),
        "prompt_ids": prompt_ids,
        "continuation_ids": continuation,
        "decode_output_ids": list(dec.output_ids),
        "prefill_steps": [step.to_dict() for step in pre.prefill_steps],
        "decode_steps": [step.to_dict() for step in dec.decode_steps],
    }


def capture_reference(
    adapter: EngineAdapter,
    opts: CaptureOptions | None = None,
) -> dict[str, Any]:
    cfg = opts or CaptureOptions()
    salt_base = f"ref-{time.time_ns()}"
    cases = {
        name: _capture_case(adapter, name, text, cfg, salt_base)
        for name, text in build_prompt_specs().items()
    }
    long_context_cases: dict[str, Any] = {}
    if cfg.include_long_65k:
        long_context_cases = {
            name: _capture_case(adapter, name, text, cfg, salt_base)
            for name, text in build_long_context_specs().items()
        }
    prefix_pairs: dict[str, Any] = {}
    for name, (shared, primer_sfx, recall_sfx) in build_prefix_pair_specs().items():
        shared_ids = adapter.tokenize(shared, prepend_bos=cfg.bos_token_id)
        primer_ids = shared_ids + adapter.tokenize(primer_sfx)
        recall_ids = shared_ids + adapter.tokenize(recall_sfx)
        dec = adapter.decode_greedy(
            recall_ids,
            cfg.prefill_score_tokens,
            RequestOptions(
                with_logprobs=True,
                top_k=cfg.top_k,
                cache_salt=f"{salt_base}-pfx-{name}",
            ),
        )
        prefix_pairs[name] = {
            "shared_len": len(shared_ids),
            "primer_ids": primer_ids,
            "recall_ids": recall_ids,
            "recall_continuation_ids": list(dec.output_ids),
        }
    payload: dict[str, Any] = {
        "schema": 1,
        "engine": adapter.engine,
        "model": adapter.model,
        "bos_token_id": cfg.bos_token_id,
        "top_k": cfg.top_k,
        "decode_tokens": cfg.decode_tokens,
        "prefill_score_tokens": cfg.prefill_score_tokens,
        "cases": cases,
        "prefix_pairs": prefix_pairs,
    }
    if long_context_cases:
        payload["long_context_cases"] = long_context_cases
    return payload


def _main() -> None:
    parser = argparse.ArgumentParser(description="Capture frozen vLLM accuracy reference JSON.")
    parser.add_argument("--url", required=True)
    parser.add_argument("--engine", choices=("vllm", "sglang"), default="vllm")
    parser.add_argument("--model", default="")
    parser.add_argument("--tokenizer-url", default="")
    parser.add_argument("--dp-rank", type=int, default=None)
    parser.add_argument("--bos-token-id", type=int, default=None)
    parser.add_argument("--include-long-65k", action="store_true")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    adapter = EngineAdapter(
        ApiClient(args.url, args.timeout),
        engine=args.engine,
        model=args.model,
        tokenizer_url=args.tokenizer_url,
        dp_rank=args.dp_rank,
    )
    opts = CaptureOptions(bos_token_id=args.bos_token_id, include_long_65k=args.include_long_65k)
    payload = capture_reference(adapter, opts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary = {name: case["prompt_tokens"] for name, case in payload["cases"].items()}
    for name, case in payload.get("long_context_cases", {}).items():
        summary[name] = case["prompt_tokens"]
    print(f"Captured reference to {args.out}: {summary}")


if __name__ == "__main__":
    _main()
