"""Opt-in first-principles accuracy regression suite for a live sglang.cpp server."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from accuracy_suite import (
    DEFAULT_DECODE_TOKENS,
    DEFAULT_PREFILL_SCORE_TOKENS,
    DEFAULT_TIMEOUT,
    DEFAULT_TOP_K,
    LONG_65K_MIN_TOKENS,
    EngineAdapter,
    RequestOptions,
    StepDist,
    build_long_context_specs,
    build_prefix_pair_specs,
    build_prompt_specs,
    check_fastpath_tokens,
    compare_sequences,
    decode_completion_cutoff,
    first_divergence_index,
    resolve_threshold_profile,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from accuracy_suite import SequenceRun, ThresholdProfile, Thresholds

ENV_BASE_URL = "SGLANG_TEST_BASE_URL"
ENV_MODEL = "SGLANG_TEST_MODEL"
ENV_TIMEOUT = "SGLANG_TEST_TIMEOUT"
ENV_REF = "SGLANG_ACCURACY_REF"
ENV_PEER_URL = "SGLANG_ACCURACY_PEER_URL"
ENV_PEER_LABEL = "SGLANG_ACCURACY_PEER_LABEL"
ENV_REPORT = "SGLANG_ACCURACY_REPORT"
ENV_DP_RANK = "SGLANG_ACCURACY_DP_RANK"
ENV_PROFILE = "SGLANG_ACCURACY_PROFILE"
ENV_LONG_CONTEXT = "SGLANG_ACCURACY_LONG_CONTEXT"
ENV_CONCURRENT_64 = "SGLANG_ACCURACY_CONCURRENT_64"
ENV_SATURATION_CONCURRENCY = "SGLANG_ACCURACY_SATURATION_CONCURRENCY"
STRICT_PEER_LABELS = frozenset({"eager", "graph"})

CONCURRENT_CASES = ("short_factual", "short_code", "multiturn_chat", "long_2k")
CONCURRENT_DECODE_TOKENS = 12
SATURATION_CONCURRENCY = 64
SATURATION_DECODE_TOKENS = 12
SATURATION_BARRIER_TIMEOUT = 60.0
MIN_TOP_CANDIDATES = 2
SCORE_LABEL_COUNT = 4
LONG_65K_CORE_MIN = 8
SCORE_LOGPROB_TOL = 0.03
SCORE_PROB_TOL = 2e-3
SATURATION_CHAT_PROMPTS: tuple[tuple[str, str], ...] = (
    ("chem", "State the chemical symbol and atomic number for tungsten concisely."),
    ("arith", "Compute 37 * 43 and show only the final integer."),
    ("code", "Write a one-line Python lambda that reverses a string."),
    ("recall", "Vault code is FALCON-812 and city is Bern. Repeat both verbatim."),
    ("logic", "If A implies B and B implies C, what does A imply? Answer briefly."),
    ("units", "How many bytes are in 4 KiB? State the exact integer."),
    ("sort", "Sort the numbers 19, 3, 42, 7 in ascending order."),
    ("proto", "What HTTP status code means OK? State only the number."),
)


def _env_dp_rank(info: dict[str, Any]) -> int | None:
    raw = os.environ.get(ENV_DP_RANK, "").strip()
    if raw:
        return int(raw)
    if int(info.get("dp_size", 1)) > 1:
        return 0
    return None


@dataclass(frozen=True)
class AccuracyEnv:
    adapter: EngineAdapter
    server_info: dict[str, Any]
    dp_rank: int | None
    reference: dict[str, Any] | None
    profile: ThresholdProfile
    report: dict[str, Any]


@pytest.fixture(scope="session")
def accuracy_env() -> Iterator[AccuracyEnv]:
    url = os.environ.get(ENV_BASE_URL, "").strip().rstrip("/")
    if not url:
        pytest.skip(f"{ENV_BASE_URL} is not set")
    timeout_raw = os.environ.get(ENV_TIMEOUT, "").strip()
    timeout = float(timeout_raw) if timeout_raw else DEFAULT_TIMEOUT
    model = os.environ.get(ENV_MODEL, "").strip()
    adapter = EngineAdapter(url, engine="sglang", model=model, timeout=timeout)
    info = adapter.server_info()
    rank = _env_dp_rank(info)
    ref_raw = os.environ.get(ENV_REF, "").strip()
    ref_data: dict[str, Any] | None = None
    if ref_raw:
        ref_path = Path(ref_raw)
        if not ref_path.is_file():
            raise FileNotFoundError(f"{ENV_REF} does not exist: {ref_path}")
        parsed = json.loads(ref_path.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict)
        ref_data = parsed
    profile = resolve_threshold_profile(adapter.model, info, os.environ.get(ENV_PROFILE, ""))
    report: dict[str, Any] = {
        "base_url": adapter.client.base_url,
        "model": adapter.model,
        "profile": profile.name,
        "server_info": info,
        "reference_file": ref_raw or None,
        "peer_url": os.environ.get(ENV_PEER_URL, "").strip() or None,
        "peer_label": os.environ.get(ENV_PEER_LABEL, "").strip() or None,
        "results": {},
    }
    yield AccuracyEnv(
        adapter=adapter,
        server_info=info,
        dp_rank=rank,
        reference=ref_data,
        profile=profile,
        report=report,
    )
    out = os.environ.get(ENV_REPORT, "").strip()
    if out:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _prompt_tokens_map(
    adapter: EngineAdapter,
    reference: dict[str, Any] | None,
) -> dict[str, tuple[list[int], list[int]]]:
    if reference is not None:
        return {
            name: (list(case["prompt_ids"]), list(case["continuation_ids"]))
            for name, case in reference["cases"].items()
        }
    out: dict[str, tuple[list[int], list[int]]] = {}
    for name, text in build_prompt_specs().items():
        ids = adapter.tokenize(text)
        out[name] = (ids, [])
    return out


def _prefix_pairs_map(
    adapter: EngineAdapter,
    reference: dict[str, Any] | None,
    dp_rank: int | None,
) -> dict[str, dict[str, Any]]:
    if reference is not None and "prefix_pairs" in reference:
        return dict(reference["prefix_pairs"])
    pairs: dict[str, dict[str, Any]] = {}
    salt = f"pfx-init-{time.time_ns()}"
    for name, (shared, primer_sfx, recall_sfx) in build_prefix_pair_specs().items():
        shared_ids = adapter.tokenize(shared)
        primer_ids = shared_ids + adapter.tokenize(primer_sfx)
        recall_ids = shared_ids + adapter.tokenize(recall_sfx)
        dec = adapter.decode_greedy(
            recall_ids,
            DEFAULT_PREFILL_SCORE_TOKENS,
            RequestOptions(with_logprobs=True, cache_salt=f"{salt}-{name}", dp_rank=dp_rank),
        )
        pairs[name] = {
            "shared_len": len(shared_ids),
            "primer_ids": primer_ids,
            "recall_ids": recall_ids,
            "recall_continuation_ids": list(dec.output_ids),
        }
    return pairs


def _steps_from_ref(raw_steps: list[dict[str, Any]]) -> tuple[StepDist, ...]:
    return tuple(StepDist.from_dict(item) for item in raw_steps)


def test_teacher_forced_prefill_parity_vs_reference(accuracy_env: AccuracyEnv) -> None:
    if accuracy_env.reference is None:
        pytest.skip(f"{ENV_REF} is not set")
    salt = f"tf-prefill-{time.time_ns()}"
    top_k = int(accuracy_env.reference.get("top_k", DEFAULT_TOP_K))
    thresholds = accuracy_env.profile.cross_engine
    summary: dict[str, Any] = {}
    failures: list[str] = []
    for name, case in accuracy_env.reference["cases"].items():
        prompt_ids = [int(tid) for tid in case["prompt_ids"]]
        cont_ids = [int(tid) for tid in case["continuation_ids"]]
        ref_steps = _steps_from_ref(case["prefill_steps"])
        run = accuracy_env.adapter.score_prefill(
            prompt_ids + cont_ids,
            len(prompt_ids),
            RequestOptions(top_k=top_k, cache_salt=f"{salt}-{name}", dp_rank=accuracy_env.dp_rank),
        )
        comp = compare_sequences(
            ref_steps,
            run.prefill_steps,
            tie_margin=thresholds.tie_margin,
        )
        summary[name] = {
            "prompt_tokens": len(prompt_ids),
            "cached_tokens": run.cached_tokens,
            **asdict(comp),
        }
        failures.extend(comp.check(thresholds, f"prefill[{name}]"))
    accuracy_env.report["results"]["teacher_forced_prefill_vs_ref"] = summary
    assert not failures, "\n".join(failures)


def test_decode_distribution_and_fastpath_parity_vs_reference(accuracy_env: AccuracyEnv) -> None:
    if accuracy_env.reference is None:
        pytest.skip(f"{ENV_REF} is not set")
    salt = f"tf-decode-{time.time_ns()}"
    top_k = int(accuracy_env.reference.get("top_k", DEFAULT_TOP_K))
    decode_tokens = int(accuracy_env.reference.get("decode_tokens", DEFAULT_DECODE_TOKENS))
    cross_th = accuracy_env.profile.cross_engine
    fast_th = accuracy_env.profile.prefix_cache
    summary: dict[str, Any] = {}
    failures: list[str] = []
    total_drafted = 0
    for name, case in accuracy_env.reference["cases"].items():
        prompt_ids = [int(tid) for tid in case["prompt_ids"]]
        ref_ids = tuple(int(tid) for tid in case["decode_output_ids"])
        ref_steps = _steps_from_ref(case["decode_steps"])
        lp_run = accuracy_env.adapter.decode_greedy(
            prompt_ids,
            decode_tokens,
            RequestOptions(
                with_logprobs=True,
                top_k=top_k,
                cache_salt=f"{salt}-lp-{name}",
                dp_rank=accuracy_env.dp_rank,
            ),
        )
        fast_run = accuracy_env.adapter.decode_greedy(
            prompt_ids,
            decode_tokens,
            RequestOptions(
                with_logprobs=False,
                cache_salt=f"{salt}-fast-{name}",
                dp_rank=accuracy_env.dp_rank,
            ),
        )
        total_drafted += fast_run.mtp_drafted_tokens
        cutoff = decode_completion_cutoff(ref_ids, accuracy_env.reference, accuracy_env.server_info)
        div = first_divergence_index(ref_ids[:cutoff], lp_run.output_ids[:cutoff])
        prefix_len = min(len(ref_steps), cutoff if div is None else div + 1)
        comp = compare_sequences(
            ref_steps[:prefix_len],
            lp_run.decode_steps[:prefix_len],
            tie_margin=cross_th.tie_margin,
        )
        fast_div, fast_err = check_fastpath_tokens(
            lp_run.decode_steps,
            lp_run.output_ids,
            fast_run.output_ids,
            tie_margin=fast_th.tie_margin,
            label=f"decode_fastpath[{name}]",
        )
        summary[name] = {
            "prompt_tokens": len(prompt_ids),
            "first_ref_divergence": div,
            "first_fastpath_divergence": fast_div,
            "mtp_drafted_tokens": fast_run.mtp_drafted_tokens,
            "mtp_accepted_tokens": fast_run.mtp_accepted_tokens,
            "mtp_rounds": fast_run.mtp_rounds,
            **asdict(comp),
        }
        failures.extend(comp.check(cross_th, f"decode[{name}]"))
        if fast_err:
            failures.append(fast_err)
    accuracy_env.report["results"]["decode_and_fastpath_vs_ref"] = summary
    if int(accuracy_env.server_info.get("mtp_steps", 0)) > 0:
        assert total_drafted > 0, "Expected speculative drafting on fast-path decode"
    assert not failures, "\n".join(failures)


def test_prefix_cache_cold_vs_warm_consistency(accuracy_env: AccuracyEnv) -> None:
    if not accuracy_env.server_info.get("resident_prefix_cache"):
        pytest.skip("resident_prefix_cache is disabled on this server")
    pairs = _prefix_pairs_map(accuracy_env.adapter, accuracy_env.reference, accuracy_env.dp_rank)
    nonce = time.time_ns()
    thresholds = accuracy_env.profile.prefix_cache
    summary: dict[str, Any] = {}
    failures: list[str] = []
    for name, pair in pairs.items():
        primer_ids = [int(tid) for tid in pair["primer_ids"]]
        recall_ids = [int(tid) for tid in pair["recall_ids"]]
        cont_ids = [int(tid) for tid in pair["recall_continuation_ids"]]
        full_recall = recall_ids + cont_ids
        cold_salt = f"pfx-cold-{nonce}-{name}"
        warm_salt = f"pfx-warm-{nonce}-{name}"
        cold_pre = accuracy_env.adapter.score_prefill(
            full_recall,
            len(recall_ids),
            RequestOptions(cache_salt=cold_salt, dp_rank=accuracy_env.dp_rank),
        )
        cold_fast = accuracy_env.adapter.decode_greedy(
            recall_ids,
            len(cont_ids),
            RequestOptions(
                with_logprobs=False, cache_salt=f"{cold_salt}-fast", dp_rank=accuracy_env.dp_rank
            ),
        )
        accuracy_env.adapter.decode_greedy(
            primer_ids,
            1,
            RequestOptions(with_logprobs=False, cache_salt=warm_salt, dp_rank=accuracy_env.dp_rank),
        )
        warm_pre = accuracy_env.adapter.score_prefill(
            full_recall,
            len(recall_ids),
            RequestOptions(cache_salt=warm_salt, dp_rank=accuracy_env.dp_rank),
        )
        accuracy_env.adapter.decode_greedy(
            primer_ids,
            1,
            RequestOptions(
                with_logprobs=False, cache_salt=f"{warm_salt}-fast", dp_rank=accuracy_env.dp_rank
            ),
        )
        warm_fast = accuracy_env.adapter.decode_greedy(
            recall_ids,
            len(cont_ids),
            RequestOptions(
                with_logprobs=False, cache_salt=f"{warm_salt}-fast", dp_rank=accuracy_env.dp_rank
            ),
        )
        comp = compare_sequences(
            cold_pre.prefill_steps,
            warm_pre.prefill_steps,
            tie_margin=thresholds.tie_margin,
        )
        cold_dec = accuracy_env.adapter.decode_greedy(
            recall_ids,
            len(cont_ids),
            RequestOptions(
                with_logprobs=True, cache_salt=f"{cold_salt}-dec", dp_rank=accuracy_env.dp_rank
            ),
        )
        fast_div, fast_err = check_fastpath_tokens(
            cold_dec.decode_steps,
            cold_fast.output_ids,
            warm_fast.output_ids,
            tie_margin=thresholds.tie_margin,
            label=f"prefix_fastpath[{name}]",
        )
        summary[name] = {
            "shared_len": int(pair["shared_len"]),
            "cold_cached_tokens": cold_pre.cached_tokens,
            "warm_pre_cached_tokens": warm_pre.cached_tokens,
            "warm_fast_cached_tokens": warm_fast.cached_tokens,
            "fastpath_divergence": fast_div,
            **asdict(comp),
        }
        if cold_pre.cached_tokens != 0:
            failures.append(f"prefix[{name}]: expected cold cached_tokens=0")
        if warm_pre.cached_tokens <= 0 or warm_fast.cached_tokens <= 0:
            failures.append(
                f"prefix[{name}]: expected warm cached_tokens > 0, got "
                f"pre={warm_pre.cached_tokens}, fast={warm_fast.cached_tokens}"
            )
        failures.extend(comp.check(thresholds, f"prefix[{name}]"))
        if fast_err:
            failures.append(fast_err)
    accuracy_env.report["results"]["prefix_cache_cold_vs_warm"] = summary
    assert not failures, "\n".join(failures)


def test_concurrent_batch_isolation(accuracy_env: AccuracyEnv) -> None:
    prompts = _prompt_tokens_map(accuracy_env.adapter, accuracy_env.reference)
    selected = [name for name in CONCURRENT_CASES if name in prompts]
    nonce = time.time_ns()
    thresholds = accuracy_env.profile.concurrent
    solo: dict[str, tuple[SequenceRun, SequenceRun]] = {}
    for name in selected:
        ids = prompts[name][0]
        lp_run = accuracy_env.adapter.decode_greedy(
            ids,
            CONCURRENT_DECODE_TOKENS,
            RequestOptions(
                with_logprobs=True,
                cache_salt=f"solo-lp-{nonce}-{name}",
                dp_rank=accuracy_env.dp_rank,
            ),
        )
        fast_run = accuracy_env.adapter.decode_greedy(
            ids,
            CONCURRENT_DECODE_TOKENS,
            RequestOptions(
                with_logprobs=False,
                cache_salt=f"solo-fast-{nonce}-{name}",
                dp_rank=accuracy_env.dp_rank,
            ),
        )
        solo[name] = (lp_run, fast_run)

    def _run_batch(name: str) -> tuple[str, SequenceRun, SequenceRun]:
        ids = prompts[name][0]
        lp_run = accuracy_env.adapter.decode_greedy(
            ids,
            CONCURRENT_DECODE_TOKENS,
            RequestOptions(
                with_logprobs=True,
                cache_salt=f"conc-lp-{nonce}-{name}",
                dp_rank=accuracy_env.dp_rank,
            ),
        )
        fast_run = accuracy_env.adapter.decode_greedy(
            ids,
            CONCURRENT_DECODE_TOKENS,
            RequestOptions(
                with_logprobs=False,
                cache_salt=f"conc-fast-{nonce}-{name}",
                dp_rank=accuracy_env.dp_rank,
            ),
        )
        return name, lp_run, fast_run

    with ThreadPoolExecutor(max_workers=len(selected)) as pool:
        batch_runs = list(pool.map(_run_batch, selected))
    summary: dict[str, Any] = {}
    failures: list[str] = []
    for name, conc_lp, conc_fast in batch_runs:
        solo_lp, solo_fast = solo[name]
        div = first_divergence_index(solo_lp.output_ids, conc_lp.output_ids)
        prefix_len = len(solo_lp.decode_steps) if div is None else div + 1
        comp = compare_sequences(
            solo_lp.decode_steps[:prefix_len],
            conc_lp.decode_steps[:prefix_len],
            tie_margin=thresholds.tie_margin,
        )
        fast_div, fast_err = check_fastpath_tokens(
            solo_lp.decode_steps,
            solo_fast.output_ids,
            conc_fast.output_ids,
            tie_margin=thresholds.tie_margin,
            label=f"concurrent_fastpath[{name}]",
        )
        summary[name] = {
            "first_lp_divergence": div,
            "first_fastpath_divergence": fast_div,
            **asdict(comp),
        }
        failures.extend(comp.check(thresholds, f"concurrent[{name}]"))
        if fast_err:
            failures.append(fast_err)
    accuracy_env.report["results"]["concurrent_batch_isolation"] = summary
    assert not failures, "\n".join(failures)


def test_score_endpoint_numerical_parity(accuracy_env: AccuracyEnv) -> None:
    prompt_text = build_prompt_specs()["short_factual"]
    prompt_ids = accuracy_env.adapter.tokenize(prompt_text)
    gen = accuracy_env.adapter.decode_greedy(
        prompt_ids,
        1,
        RequestOptions(
            with_logprobs=True,
            cache_salt=f"score-gen-{time.time_ns()}",
            dp_rank=accuracy_env.dp_rank,
        ),
    )
    top_pairs = gen.decode_steps[0].top[:SCORE_LABEL_COUNT]
    label_ids = [tid for tid, _ in top_pairs]
    expected_lps = [lp for _, lp in top_pairs]
    raw_resp = accuracy_env.adapter.client.request_json(
        "POST",
        "/v1/score",
        payload={
            "model": accuracy_env.adapter.model,
            "query": prompt_text,
            "items": [""],
            "label_token_ids": label_ids,
            "apply_softmax": False,
            "return_token_logprobs": True,
        },
    )
    sm_resp = accuracy_env.adapter.client.request_json(
        "POST",
        "/v1/score",
        payload={
            "model": accuracy_env.adapter.model,
            "query": prompt_text,
            "items": [""],
            "label_token_ids": label_ids,
            "apply_softmax": True,
            "return_token_logprobs": True,
        },
    )
    got_lps = [float(val) for val in raw_resp["token_logprobs"][0]]
    got_probs = [float(val) for val in sm_resp["scores"][0]]
    max_lp = max(expected_lps)
    exps = [math.exp(val - max_lp) for val in expected_lps]
    denom = sum(exps)
    expected_probs = [val / denom for val in exps]
    max_lp_diff = max(abs(a - b) for a, b in zip(expected_lps, got_lps, strict=True))
    max_prob_diff = max(abs(a - b) for a, b in zip(expected_probs, got_probs, strict=True))
    accuracy_env.report["results"]["score_endpoint_parity"] = {
        "label_token_ids": label_ids,
        "expected_logprobs": expected_lps,
        "got_logprobs": got_lps,
        "max_logprob_diff": max_lp_diff,
        "max_prob_diff": max_prob_diff,
    }
    assert max_lp_diff <= SCORE_LOGPROB_TOL, f"/v1/score logprob diff {max_lp_diff:.5f}"
    assert max_prob_diff <= SCORE_PROB_TOL, f"/v1/score softmax diff {max_prob_diff:.5f}"


@dataclass(frozen=True)
class PeerCompareContext:
    primary: EngineAdapter
    peer: EngineAdapter
    salt: str
    dp_rank: int | None
    thresholds: Thresholds
    label: str


def _compare_pair_on_case(
    ctx: PeerCompareContext,
    prompt_ids: list[int],
    cont_ids: list[int],
) -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    decode_n = len(cont_ids) if cont_ids else DEFAULT_PREFILL_SCORE_TOKENS
    a_lp = ctx.primary.decode_greedy(
        prompt_ids,
        decode_n,
        RequestOptions(with_logprobs=True, cache_salt=f"{ctx.salt}-a-lp", dp_rank=ctx.dp_rank),
    )
    b_lp = ctx.peer.decode_greedy(
        prompt_ids,
        decode_n,
        RequestOptions(with_logprobs=True, cache_salt=f"{ctx.salt}-b-lp", dp_rank=ctx.dp_rank),
    )
    a_fast = ctx.primary.decode_greedy(
        prompt_ids,
        decode_n,
        RequestOptions(with_logprobs=False, cache_salt=f"{ctx.salt}-a-f", dp_rank=ctx.dp_rank),
    )
    b_fast = ctx.peer.decode_greedy(
        prompt_ids,
        decode_n,
        RequestOptions(with_logprobs=False, cache_salt=f"{ctx.salt}-b-f", dp_rank=ctx.dp_rank),
    )
    div = first_divergence_index(a_lp.output_ids, b_lp.output_ids)
    prefix_len = len(a_lp.decode_steps) if div is None else div + 1
    dec_comp = compare_sequences(
        a_lp.decode_steps[:prefix_len],
        b_lp.decode_steps[:prefix_len],
        tie_margin=ctx.thresholds.tie_margin,
    )
    failures.extend(dec_comp.check(ctx.thresholds, f"{ctx.label}.decode"))
    fast_div, fast_err = check_fastpath_tokens(
        a_lp.decode_steps,
        a_fast.output_ids,
        b_fast.output_ids,
        tie_margin=ctx.thresholds.tie_margin,
        label=f"{ctx.label}.fastpath",
    )
    if fast_err:
        failures.append(fast_err)
    cont = cont_ids or list(a_lp.output_ids[:DEFAULT_PREFILL_SCORE_TOKENS])
    a_pre = ctx.primary.score_prefill(
        prompt_ids + cont,
        len(prompt_ids),
        RequestOptions(cache_salt=f"{ctx.salt}-a-pre", dp_rank=ctx.dp_rank),
    )
    b_pre = ctx.peer.score_prefill(
        prompt_ids + cont,
        len(prompt_ids),
        RequestOptions(cache_salt=f"{ctx.salt}-b-pre", dp_rank=ctx.dp_rank),
    )
    pre_comp = compare_sequences(
        a_pre.prefill_steps, b_pre.prefill_steps, tie_margin=ctx.thresholds.tie_margin
    )
    failures.extend(pre_comp.check(ctx.thresholds, f"{ctx.label}.prefill"))
    return (
        {
            "prompt_tokens": len(prompt_ids),
            "decode_divergence": div,
            "fastpath_divergence": fast_div,
            "primary_mtp_drafted": a_fast.mtp_drafted_tokens,
            "peer_mtp_drafted": b_fast.mtp_drafted_tokens,
            "prefill": asdict(pre_comp),
            "decode": asdict(dec_comp),
        },
        failures,
    )


def test_peer_mode_parity(accuracy_env: AccuracyEnv) -> None:
    peer_url = os.environ.get(ENV_PEER_URL, "").strip().rstrip("/")
    if not peer_url:
        pytest.skip(f"{ENV_PEER_URL} is not set")
    label = os.environ.get(ENV_PEER_LABEL, "peer").strip() or "peer"
    timeout_raw = os.environ.get(ENV_TIMEOUT, "").strip()
    timeout = float(timeout_raw) if timeout_raw else DEFAULT_TIMEOUT
    peer = EngineAdapter(peer_url, engine="sglang", timeout=timeout)
    thresholds = (
        accuracy_env.profile.strict_peer
        if label.lower() in STRICT_PEER_LABELS
        else accuracy_env.profile.peer_mode
    )
    prompts = _prompt_tokens_map(accuracy_env.adapter, accuracy_env.reference)
    nonce = time.time_ns()
    summary: dict[str, Any] = {}
    failures: list[str] = []
    for name, (prompt_ids, cont_ids) in prompts.items():
        ctx = PeerCompareContext(
            primary=accuracy_env.adapter,
            peer=peer,
            salt=f"peer-{label}-{nonce}-{name}",
            dp_rank=accuracy_env.dp_rank,
            thresholds=thresholds,
            label=f"peer({label})[{name}]",
        )
        case_metrics, case_failures = _compare_pair_on_case(ctx, prompt_ids, cont_ids)
        summary[name] = case_metrics
        failures.extend(case_failures)
    accuracy_env.report["results"][f"peer_parity_{label}"] = summary
    assert not failures, "\n".join(failures)


def _flag_enabled(env_name: str, *, default: bool) -> bool:
    raw = os.environ.get(env_name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean flag {env_name}={raw!r}")


def _server_context_limit(info: dict[str, Any]) -> int | None:
    vals = [info.get(k) for k in ("max_model_len", "context_limit", "context_length")]
    return next((v for v in vals if isinstance(v, int) and v > 0), None)


def _resolve_long_context_cases(reference: dict[str, Any]) -> dict[str, Any]:
    if isinstance(long_cases := reference.get("long_context_cases"), dict) and long_cases:
        return dict(long_cases)
    if isinstance(base := reference.get("cases"), dict) and "long_65k" in base:
        return {"long_65k": base["long_65k"]}
    return {}


def _compare_long_65k_case(
    accuracy_env: AccuracyEnv,
    name: str,
    prompt_ids: list[int],
    case: dict[str, Any] | None,
    salt: str,
) -> tuple[dict[str, Any], list[str]]:
    ref = accuracy_env.reference or {}
    top_k = int(ref.get("top_k", DEFAULT_TOP_K))
    ref_ids = tuple(int(tid) for tid in case["decode_output_ids"]) if case else ()
    decode_tokens = len(ref_ids) or int(ref.get("decode_tokens", DEFAULT_DECODE_TOKENS))
    cross_th, fast_th = accuracy_env.profile.cross_engine, accuracy_env.profile.prefix_cache
    failures: list[str] = []
    if len(prompt_ids) < LONG_65K_MIN_TOKENS:
        failures.append(f"long[{name}]: prompt_tokens={len(prompt_ids)} < {LONG_65K_MIN_TOKENS}")
    pre_summary: dict[str, Any] | None = None
    dp = accuracy_env.dp_rank
    if case and case.get("prefill_steps") and case.get("continuation_ids"):
        cont_ids = [int(tid) for tid in case["continuation_ids"]]
        pre_opts = RequestOptions(top_k=top_k, cache_salt=f"{salt}-pre-{name}", dp_rank=dp)
        pre_run = accuracy_env.adapter.score_prefill(
            prompt_ids + cont_ids, len(prompt_ids), pre_opts
        )
        pre_comp = compare_sequences(
            _steps_from_ref(case["prefill_steps"]),
            pre_run.prefill_steps,
            tie_margin=cross_th.tie_margin,
        )
        pre_summary = {"cached_tokens": pre_run.cached_tokens, **asdict(pre_comp)}
        long_th = (
            replace(cross_th, head_max_abs_diff=6.0, mean_abs_diff=1.20)
            if accuracy_env.profile.name == "deepseek"
            else cross_th
        )
        failures.extend(pre_comp.check(long_th, f"long_prefill[{name}]"))
    lp_opts = RequestOptions(top_k=top_k, cache_salt=f"{salt}-lp-{name}", dp_rank=dp)
    fast_opts = RequestOptions(with_logprobs=False, cache_salt=f"{salt}-fast-{name}", dp_rank=dp)
    lp_run = accuracy_env.adapter.decode_greedy(prompt_ids, decode_tokens, lp_opts)
    fast_run = accuracy_env.adapter.decode_greedy(prompt_ids, decode_tokens, fast_opts)
    div: int | None = None
    dec_summary: dict[str, Any] | None = None
    if case:
        ref_dec = _steps_from_ref(case["decode_steps"])
        cutoff = decode_completion_cutoff(ref_ids, ref, accuracy_env.server_info)
        div = first_divergence_index(ref_ids[:cutoff], lp_run.output_ids[:cutoff])
        plen = min(len(ref_dec), cutoff if div is None else div + 1)
        dec_comp = compare_sequences(
            ref_dec[:plen], lp_run.decode_steps[:plen], tie_margin=cross_th.tie_margin
        )
        dec_summary = asdict(dec_comp)
        core = ref_ids[6 : cutoff - 1]
        c_len = len(core)
        out = lp_run.output_ids
        has_core = c_len >= LONG_65K_CORE_MIN and any(
            out[i : i + c_len] == core for i in range(len(out) - c_len + 1)
        )
        if accuracy_env.profile.name == "deepseek":
            if not (div == 0 and has_core):
                dec_th = replace(cross_th, head_max_abs_diff=6.0, mean_abs_diff=1.20)
                failures.extend(dec_comp.check(dec_th, f"long_decode[{name}]"))
        else:
            failures.extend(dec_comp.check(cross_th, f"long_decode[{name}]"))
    fast_div, fast_err = check_fastpath_tokens(
        lp_run.decode_steps,
        lp_run.output_ids,
        fast_run.output_ids,
        tie_margin=fast_th.tie_margin,
        label=f"long_fastpath[{name}]",
    )
    if fast_err:
        failures.append(fast_err)
    return (
        {
            "prompt_tokens": len(prompt_ids),
            "first_ref_divergence": div,
            "first_fastpath_divergence": fast_div,
            "mtp_drafted_tokens": fast_run.mtp_drafted_tokens,
            "mtp_accepted_tokens": fast_run.mtp_accepted_tokens,
            "prefill": pre_summary,
            "decode": dec_summary,
        },
        failures,
    )


def test_long_context_65k_sparse_parity(accuracy_env: AccuracyEnv) -> None:
    if not _flag_enabled(ENV_LONG_CONTEXT, default=accuracy_env.profile.name == "deepseek"):
        pytest.skip(f"65K long-context check disabled for profile {accuracy_env.profile.name!r}")
    ctx_limit = _server_context_limit(accuracy_env.server_info)
    if ctx_limit is not None and ctx_limit < LONG_65K_MIN_TOKENS:
        pytest.skip(f"Server context limit {ctx_limit} < {LONG_65K_MIN_TOKENS}")
    salt = f"long65k-{time.time_ns()}"
    summary: dict[str, Any] = {}
    failures: list[str] = []
    if accuracy_env.reference is not None:
        long_cases = _resolve_long_context_cases(accuracy_env.reference)
        if not long_cases:
            pytest.skip("Reference JSON does not include long_context_cases")
        targets = [
            (name, [int(tid) for tid in case["prompt_ids"]], case)
            for name, case in long_cases.items()
        ]
    else:
        targets = [
            (name, accuracy_env.adapter.tokenize(text), None)
            for name, text in build_long_context_specs().items()
        ]
    for name, prompt_ids, case in targets:
        metrics, case_failures = _compare_long_65k_case(accuracy_env, name, prompt_ids, case, salt)
        summary[name] = metrics
        failures.extend(case_failures)
    accuracy_env.report["results"]["long_context_65k_sparse_parity"] = summary
    assert not failures, "\n".join(failures)


@dataclass(frozen=True)
class ChatStepRaw:
    token_key: tuple[bytes, str]
    logprob: float
    top: tuple[tuple[tuple[bytes, str], float], ...]


@dataclass(frozen=True)
class ChatRun:
    prompt_tokens: int
    output_ids: tuple[int, ...]
    steps: tuple[ChatStepRaw, ...]


def _chat_token_key(entry: dict[str, Any]) -> tuple[bytes, str]:
    tok = str(entry.get("token", ""))
    raw = entry.get("bytes")
    return (bytes(int(v) for v in raw) if isinstance(raw, list) else tok.encode("utf-8")), tok


def _parse_chat_steps(raw_content: list[dict[str, Any]], width: int) -> tuple[ChatStepRaw, ...]:
    out: list[ChatStepRaw] = []
    for row in raw_content:
        items = [(_chat_token_key(item), float(item["logprob"])) for item in row["top_logprobs"]]
        ordered = sorted(items, key=lambda item: (-item[1], item[0]))[:width]
        out.append(ChatStepRaw(_chat_token_key(row), float(row["logprob"]), tuple(ordered)))
    return tuple(out)


def _chat_steps_to_dists(
    steps: tuple[ChatStepRaw, ...], key_ids: dict[tuple[bytes, str], int]
) -> tuple[StepDist, ...]:
    return tuple(
        StepDist(
            token_id=key_ids.setdefault(s.token_key, len(key_ids)),
            logprob=s.logprob,
            top=tuple((key_ids.setdefault(k, len(key_ids)), lp) for k, lp in s.top),
        )
        for s in steps
    )


def _check_chat_fastpath(
    solo_steps: tuple[ChatStepRaw, ...],
    solo_ids: tuple[int, ...],
    conc_ids: tuple[int, ...],
    *,
    tie_margin: float,
    label: str,
) -> str | None:
    div = first_divergence_index(solo_ids, conc_ids)
    if div is None:
        return None
    top = solo_steps[div].top
    if len(top) >= MIN_TOP_CANDIDATES and (top[0][1] - top[1][1]) <= tie_margin:
        return None
    gap = f"{top[0][1] - top[1][1]:.4f}" if len(top) >= MIN_TOP_CANDIDATES else "n/a"
    return (
        f"{label}: fastpath diverged at step {div} "
        f"(solo={solo_ids[div]}, conc={conc_ids[div]}, top1_gap={gap})"
    )


def _run_chat_completion(
    adapter: EngineAdapter,
    prompt_text: str,
    *,
    max_tokens: int,
    top_k: int,
    cache_salt: str,
) -> ChatRun:
    payload: dict[str, Any] = {
        "model": adapter.model,
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "return_token_ids": True,
        "cache_salt": cache_salt,
    }
    if top_k > 0:
        payload["logprobs"] = True
        payload["top_logprobs"] = top_k
    body = adapter.client.request_json("POST", "/v1/chat/completions", payload=payload)
    choices = body.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeError(f"Expected 1 chat choice, got {choices!r}")
    choice, usage = choices[0], body["usage"]
    pt, ct = int(usage["prompt_tokens"]), int(usage["completion_tokens"])
    if pt <= 0 or ct != max_tokens:
        raise RuntimeError(f"Unexpected usage prompt={pt} completion={ct}")
    output_ids = tuple(int(tid) for tid in choice["token_ids"])
    if len(output_ids) != max_tokens:
        raise RuntimeError(f"Expected {max_tokens} token_ids, got {len(output_ids)}")
    steps: tuple[ChatStepRaw, ...] = ()
    if top_k > 0:
        raw_lp = (choice.get("logprobs") or {}).get("content")
        if not isinstance(raw_lp, list) or len(raw_lp) != max_tokens:
            raise RuntimeError(f"Expected {max_tokens} chat logprob steps, got {raw_lp!r}")
        steps = _parse_chat_steps(raw_lp, top_k)
    return ChatRun(prompt_tokens=pt, output_ids=output_ids, steps=steps)


def _run_saturation_wave(
    adapter: EngineAdapter, *, concurrency: int, nonce: int, top_k: int
) -> tuple[list[tuple[int, str, ChatRun | None, str | None]], float]:
    barrier = threading.Barrier(concurrency, timeout=SATURATION_BARRIER_TIMEOUT)
    tag = "lp" if top_k > 0 else "fast"
    errors = (OSError, RuntimeError, ValueError, KeyError, TypeError, threading.BrokenBarrierError)

    def _lane(idx: int) -> tuple[int, str, ChatRun | None, str | None]:
        name, text = SATURATION_CHAT_PROMPTS[idx % len(SATURATION_CHAT_PROMPTS)]
        try:
            barrier.wait()
            run = _run_chat_completion(
                adapter,
                text,
                max_tokens=SATURATION_DECODE_TOKENS,
                top_k=top_k,
                cache_salt=f"sat64-{tag}-{nonce}-{idx:03d}",
            )
        except errors as exc:
            return idx, name, None, f"{type(exc).__name__}: {exc}"
        return idx, name, run, None

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(_lane, range(concurrency))), time.monotonic() - started


def _evaluate_saturation_waves(
    solo: dict[str, tuple[ChatRun, ChatRun]],
    lp_wave: list[tuple[int, str, ChatRun | None, str | None]],
    fast_wave: list[tuple[int, str, ChatRun | None, str | None]],
    thresholds: Thresholds,
) -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    stats = {
        "lp_errors": 0,
        "fast_errors": 0,
        "lp_exact_output_matches": 0,
        "fast_exact_output_matches": 0,
        "max_js": 0.0,
        "head_max_abs_diff": 0.0,
        "hard_top1_mismatches": 0,
    }
    for idx, name, conc_lp, err in lp_wave:
        if err is not None or conc_lp is None:
            stats["lp_errors"] += 1
            failures.append(f"sat64_lp[lane={idx}:{name}]: {err}")
            continue
        solo_lp = solo[name][0]
        stats["lp_exact_output_matches"] += int(conc_lp.output_ids == solo_lp.output_ids)
        key_ids: dict[tuple[bytes, str], int] = {}
        solo_d = _chat_steps_to_dists(solo_lp.steps, key_ids)
        conc_d = _chat_steps_to_dists(conc_lp.steps, key_ids)
        div = first_divergence_index(solo_lp.output_ids, conc_lp.output_ids)
        plen = len(solo_d) if div is None else div + 1
        comp = compare_sequences(solo_d[:plen], conc_d[:plen], tie_margin=thresholds.tie_margin)
        stats["max_js"] = max(stats["max_js"], comp.max_js)
        stats["head_max_abs_diff"] = max(stats["head_max_abs_diff"], comp.head_max_abs_diff)
        stats["hard_top1_mismatches"] += comp.hard_top1_mismatches
        failures.extend(comp.check(thresholds, f"sat64_lp[lane={idx}:{name}]"))
    for idx, name, conc_fast, err in fast_wave:
        if err is not None or conc_fast is None:
            stats["fast_errors"] += 1
            failures.append(f"sat64_fast[lane={idx}:{name}]: {err}")
            continue
        solo_lp, solo_fast = solo[name]
        stats["fast_exact_output_matches"] += int(conc_fast.output_ids == solo_fast.output_ids)
        fast_err = _check_chat_fastpath(
            solo_lp.steps,
            solo_fast.output_ids,
            conc_fast.output_ids,
            tie_margin=thresholds.tie_margin,
            label=f"sat64_fast[lane={idx}:{name}]",
        )
        if fast_err:
            failures.append(fast_err)
    return stats, failures


def test_concurrent_64way_chat_saturation(accuracy_env: AccuracyEnv) -> None:
    if not _flag_enabled(ENV_CONCURRENT_64, default=accuracy_env.profile.name == "deepseek"):
        pytest.skip(f"64-way saturation check disabled for profile {accuracy_env.profile.name!r}")
    conc_raw = os.environ.get(ENV_SATURATION_CONCURRENCY, "").strip()
    concurrency = int(conc_raw) if conc_raw else SATURATION_CONCURRENCY
    if concurrency < 1:
        raise ValueError(f"{ENV_SATURATION_CONCURRENCY} must be >= 1, got {concurrency}")
    nonce = time.time_ns()
    solo = {
        name: (
            _run_chat_completion(
                accuracy_env.adapter,
                text,
                max_tokens=SATURATION_DECODE_TOKENS,
                top_k=DEFAULT_TOP_K,
                cache_salt=f"sat64-solo-lp-{nonce}-{name}",
            ),
            _run_chat_completion(
                accuracy_env.adapter,
                text,
                max_tokens=SATURATION_DECODE_TOKENS,
                top_k=0,
                cache_salt=f"sat64-solo-fast-{nonce}-{name}",
            ),
        )
        for name, text in SATURATION_CHAT_PROMPTS
    }
    lp_wave, wall_lp = _run_saturation_wave(
        accuracy_env.adapter, concurrency=concurrency, nonce=nonce, top_k=DEFAULT_TOP_K
    )
    fast_wave, wall_fast = _run_saturation_wave(
        accuracy_env.adapter, concurrency=concurrency, nonce=nonce, top_k=0
    )
    metrics, failures = _evaluate_saturation_waves(
        solo, lp_wave, fast_wave, accuracy_env.profile.concurrent
    )
    accuracy_env.report["results"]["concurrent_64way_chat_saturation"] = {
        "concurrency": concurrency,
        "wall_seconds_lp": round(wall_lp, 3),
        "wall_seconds_fast": round(wall_fast, 3),
        **metrics,
    }
    assert not failures, "\n".join(failures)
