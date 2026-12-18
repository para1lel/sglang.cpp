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
from accuracy_chat import ChatRun, ChatVocabulary, chat_vocabulary, parse_chat_steps
from accuracy_metrics import validate_history, validate_step
from accuracy_policy import AccuracyEnv, load_reference, validate_peer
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
    first_divergence_index,
    resolve_threshold_profile,
)
from live_http import ApiClient

if TYPE_CHECKING:
    from collections.abc import Iterator

    from accuracy_chat import ChatStepRaw, ChatWave
    from accuracy_suite import SequenceComparison, SequenceRun, Thresholds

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
SCORE_LABEL_COUNT = 4
ENV_REQUIRE_FULL = "SGLANG_ACCURACY_REQUIRE_FULL"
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


def _native_adapter(url: str, model: str = "") -> EngineAdapter:
    timeout_raw = os.environ.get(ENV_TIMEOUT, "").strip()
    timeout = float(timeout_raw) if timeout_raw else DEFAULT_TIMEOUT
    rank = os.environ.get(ENV_DP_RANK, "").strip()
    return EngineAdapter(ApiClient(url, timeout), model=model, dp_rank=int(rank) if rank else None)


@pytest.fixture(scope="session")
def accuracy_env() -> Iterator[AccuracyEnv]:
    url = os.environ.get(ENV_BASE_URL, "").strip().rstrip("/")
    require_full = _flag_enabled(ENV_REQUIRE_FULL, default=False)
    if not url:
        if require_full:
            pytest.fail(f"Missing {ENV_BASE_URL}")
        pytest.skip(f"{ENV_BASE_URL} is not set")
    adapter = _native_adapter(url, os.environ.get(ENV_MODEL, "").strip())
    info = adapter.info
    ref_raw = os.environ.get(ENV_REF, "").strip()
    ref_data, digest, vocabulary = load_reference(ref_raw, adapter, require_full=require_full)
    profile = resolve_threshold_profile(adapter.model, info, os.environ.get(ENV_PROFILE, ""))
    if require_full:
        assert os.environ.get(ENV_REPORT, "").strip(), f"Missing {ENV_REPORT}"
        assert info.get("resident_prefix_cache"), "Full coverage requires resident prefix cache"
    report: dict[str, Any] = {
        "require_full": require_full,
        "base_url": adapter.client.base_url,
        "generate_url": adapter.generate_client.base_url,
        "routing": {
            "paired_rank": adapter.dp_rank if adapter.dp_rank is not None else "case_index_mod_dp",
            "chat_saturation": "gateway_unpinned",
        },
        "model": adapter.model,
        "profile": profile.name,
        "server_info": info,
        "reference_file": ref_raw or None,
        "reference_sha256": digest,
        "peer_url": os.environ.get(ENV_PEER_URL, "").strip() or None,
        "peer_label": os.environ.get(ENV_PEER_LABEL, "").strip() or None,
        "results": {},
    }
    if os.environ.get(ENV_REPORT, "").strip():
        adapter.observations = []
        report["observations"] = adapter.observations
    yield AccuracyEnv(
        adapter=adapter,
        server_info=info,
        reference=ref_data,
        profile=profile,
        report=report,
        require_full=require_full,
        vocabulary=vocabulary,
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
            RequestOptions(with_logprobs=True, cache_salt=f"{salt}-{name}"),
        )
        pairs[name] = {
            "shared_len": len(shared_ids),
            "primer_ids": primer_ids,
            "recall_ids": recall_ids,
            "recall_continuation_ids": list(dec.output_ids),
        }
    return pairs


def _steps_from_ref(
    raw_steps: list[dict[str, Any]], ids: list[int] | tuple[int, ...]
) -> tuple[StepDist, ...]:
    steps = tuple(StepDist.from_dict(item) for item in raw_steps)
    if not ids or tuple(step.token_id for step in steps) != tuple(ids):
        raise ValueError("Reference score rows differ from the recorded token history")
    return steps


def _cold_pair(
    adapter: EngineAdapter,
    ids: list[int],
    count: int,
    lp_options: RequestOptions,
    fast_salt: str,
) -> tuple[SequenceRun, SequenceRun]:
    lp = adapter.decode_greedy(ids, count, lp_options)
    fast = adapter.decode_greedy(
        ids, count, RequestOptions(with_logprobs=False, cache_salt=fast_salt)
    )
    assert lp.cached_tokens == fast.cached_tokens == 0, f"{fast_salt}: not cold"
    return lp, fast


def _compare_decode_pairs(
    primary: tuple[SequenceRun, SequenceRun],
    other: tuple[SequenceRun, SequenceRun],
    thresholds: Thresholds,
    label: str,
) -> tuple[int | None, SequenceComparison, int | None, list[str]]:
    a_lp, a_fast = primary
    b_lp, b_fast = other
    validate_history(a_lp.decode_steps, a_lp.output_ids)
    validate_history(b_lp.decode_steps, b_lp.output_ids)
    div = first_divergence_index(a_lp.output_ids, b_lp.output_ids)
    end = len(a_lp.decode_steps) if div is None else div + 1
    comp = compare_sequences(
        a_lp.decode_steps[:end],
        b_lp.decode_steps[:end],
        tie_margin=thresholds.tie_margin,
        decode=True,
    )
    errors = comp.check(thresholds, label)
    for leg, (lp, fast) in (("primary", primary), ("other", other)):
        if lp.cached_tokens != fast.cached_tokens:
            errors.append(f"{label}.{leg}: unscorable, LP and fast cache lengths differ")
            continue
        _, err = check_fastpath_tokens(
            lp.decode_steps,
            lp.output_ids,
            fast.output_ids,
            tie_margin=thresholds.tie_margin,
            label=f"{label}.{leg}",
        )
        if err:
            errors.append(err)
    if a_lp.cached_tokens != a_fast.cached_tokens:
        return div, comp, first_divergence_index(a_fast.output_ids, b_fast.output_ids), errors
    fast_div, err = check_fastpath_tokens(
        a_lp.decode_steps,
        a_fast.output_ids,
        b_fast.output_ids,
        tie_margin=thresholds.tie_margin,
        label=f"{label}.fastpath",
    )
    if err:
        errors.append(err)
    return div, comp, fast_div, errors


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
        ref_steps = _steps_from_ref(case["prefill_steps"], cont_ids)
        run = accuracy_env.adapter.score_prefill(
            prompt_ids + cont_ids,
            len(prompt_ids),
            RequestOptions(top_k=top_k, cache_salt=f"{salt}-{name}"),
        )
        assert run.cached_tokens == 0, f"prefill[{name}]: not cold"
        comp = compare_sequences(
            ref_steps,
            run.prefill_steps,
            tie_margin=thresholds.tie_margin,
        )
        label = f"prefill[{name}]"
        errors = accuracy_env.check_reference(comp, thresholds, label)
        summary[name] = {
            "prompt_tokens": len(prompt_ids),
            "cached_tokens": run.cached_tokens,
            "raw_failures": comp.check(thresholds, label),
            "standard_failures": errors,
            **asdict(comp),
        }
        failures.extend(errors)
    accuracy_env.report["results"]["teacher_forced_prefill_vs_ref"] = summary
    assert not failures, "\n".join(failures)


def test_decode_distribution_and_fastpath_parity_vs_reference(accuracy_env: AccuracyEnv) -> None:
    if accuracy_env.reference is None:
        pytest.skip(f"{ENV_REF} is not set")
    salt = f"tf-decode-{time.time_ns()}"
    top_k = int(accuracy_env.reference.get("top_k", DEFAULT_TOP_K))
    decode_tokens = int(accuracy_env.reference.get("decode_tokens", DEFAULT_DECODE_TOKENS))
    fast_th = accuracy_env.profile.prefix_cache
    summary: dict[str, Any] = {}
    failures: list[str] = []
    total_drafted = 0
    for index, (name, case) in enumerate(accuracy_env.reference["cases"].items()):
        adapter = accuracy_env.adapter.paired(index)
        prompt_ids = [int(tid) for tid in case["prompt_ids"]]
        ref_ids = tuple(int(tid) for tid in case["decode_output_ids"])
        assert len(ref_ids) == decode_tokens, f"decode[{name}]: incomplete reference"
        ref_steps = _steps_from_ref(case["decode_steps"], ref_ids)
        lp_opts = RequestOptions(top_k=top_k, cache_salt=f"{salt}-lp-{name}")
        lp_run, fast_run = _cold_pair(
            adapter, prompt_ids, decode_tokens, lp_opts, f"{salt}-fast-{name}"
        )
        total_drafted += fast_run.mtp_drafted_tokens
        metrics, errors = accuracy_env.compare_decode(ref_steps, lp_run, f"decode[{name}]")
        fast_div, fast_err = check_fastpath_tokens(
            lp_run.decode_steps,
            lp_run.output_ids,
            fast_run.output_ids,
            tie_margin=fast_th.tie_margin,
            label=f"decode_fastpath[{name}]",
        )
        summary[name] = {
            "prompt_tokens": len(prompt_ids),
            "first_fastpath_divergence": fast_div,
            "mtp_drafted_tokens": fast_run.mtp_drafted_tokens,
            "mtp_accepted_tokens": fast_run.mtp_accepted_tokens,
            "rank": adapter.dp_rank,
            "mtp_rounds": fast_run.mtp_rounds,
            **metrics,
        }
        failures.extend(errors)
        if fast_err:
            failures.append(fast_err)
    accuracy_env.report["results"]["decode_and_fastpath_vs_ref"] = summary
    if int(accuracy_env.server_info.get("mtp_steps", 0)) > 0:
        assert total_drafted > 0, "Expected speculative drafting on fast-path decode"
    assert not failures, "\n".join(failures)


def _prefix_runs(
    adapter: EngineAdapter,
    recall: list[int],
    continuation: list[int],
    salt: str,
    primer: list[int] | None = None,
) -> tuple[SequenceRun, SequenceRun, SequenceRun]:
    def options(suffix: str, *, logprobs: bool = True) -> RequestOptions:
        leg = salt + suffix
        if primer is not None:
            seed = adapter.decode_greedy(
                primer, 1, RequestOptions(with_logprobs=False, cache_salt=leg)
            )
            assert seed.cached_tokens == 0, f"{leg}: primer was not cold"
        return RequestOptions(with_logprobs=logprobs, cache_salt=leg)

    pre = adapter.score_prefill(recall + continuation, len(recall), options(""))
    fast = adapter.decode_greedy(recall, len(continuation), options("-fast", logprobs=False))
    lp = adapter.decode_greedy(recall, len(continuation), options("-dec"))
    return pre, lp, fast


def test_prefix_cache_cold_vs_warm_consistency(accuracy_env: AccuracyEnv) -> None:
    if not accuracy_env.server_info.get("resident_prefix_cache"):
        pytest.skip("resident_prefix_cache is disabled on this server")
    pairs = _prefix_pairs_map(accuracy_env.adapter, accuracy_env.reference)
    nonce = time.time_ns()
    thresholds = accuracy_env.profile.prefix_cache
    summary: dict[str, Any] = {}
    failures: list[str] = []
    for index, (name, pair) in enumerate(pairs.items()):
        adapter = accuracy_env.adapter.paired(index)
        primer_ids = [int(tid) for tid in pair["primer_ids"]]
        recall_ids = [int(tid) for tid in pair["recall_ids"]]
        cont_ids = [int(tid) for tid in pair["recall_continuation_ids"]]
        shared = int(pair["shared_len"])
        limit = min(len(primer_ids), len(recall_ids))
        split = next((i for i in range(limit) if primer_ids[i] != recall_ids[i]), limit)
        assert 0 < shared <= split, f"prefix[{name}]: wrong shared IDs"
        cold = _prefix_runs(adapter, recall_ids, cont_ids, f"pfx-cold-{nonce}-{name}")
        warm = _prefix_runs(adapter, recall_ids, cont_ids, f"pfx-warm-{nonce}-{name}", primer_ids)
        cold_pre, cold_lp, cold_fast = cold
        warm_pre, warm_lp, warm_fast = warm
        assert all(run.cached_tokens == 0 for run in cold), f"prefix[{name}]: not cold"
        hits = [run.cached_tokens for run in warm]
        assert all(0 < hit <= split for hit in hits), f"prefix[{name}]: invalid warm hits {hits}"
        comp = compare_sequences(
            cold_pre.prefill_steps, warm_pre.prefill_steps, tie_margin=thresholds.tie_margin
        )
        div, dec, fast_div, errors = _compare_decode_pairs(
            (cold_lp, cold_fast), (warm_lp, warm_fast), thresholds, f"prefix_decode[{name}]"
        )
        summary[name] = {
            "rank": adapter.dp_rank,
            "shared_len": shared,
            "common_prefix_tokens": split,
            "cold_cached_tokens": cold_pre.cached_tokens,
            "warm_pre_cached_tokens": warm_pre.cached_tokens,
            "warm_fast_cached_tokens": warm_fast.cached_tokens,
            "warm_decode_cached_tokens": warm_lp.cached_tokens,
            "first_lp_divergence": div,
            "decode": asdict(dec),
            "fastpath_divergence": fast_div,
            **asdict(comp),
        }
        failures.extend(comp.check(thresholds, f"prefix[{name}]"))
        failures.extend(errors)
    accuracy_env.report["results"]["prefix_cache_cold_vs_warm"] = summary
    assert not failures, "\n".join(failures)


def test_concurrent_batch_isolation(accuracy_env: AccuracyEnv) -> None:
    prompts = _prompt_tokens_map(accuracy_env.adapter, accuracy_env.reference)
    selected = [name for name in CONCURRENT_CASES if name in prompts]
    nonce = time.time_ns()
    thresholds = accuracy_env.profile.concurrent
    adapters = {name: accuracy_env.adapter.paired(i) for i, name in enumerate(selected)}

    def run(name: str, tag: str) -> tuple[SequenceRun, SequenceRun]:
        return _cold_pair(
            adapters[name],
            prompts[name][0],
            CONCURRENT_DECODE_TOKENS,
            RequestOptions(cache_salt=f"{tag}-lp-{nonce}-{name}"),
            f"{tag}-fast-{nonce}-{name}",
        )

    solo = {name: run(name, "solo") for name in selected}
    with ThreadPoolExecutor(max_workers=len(selected)) as pool:
        batch = list(pool.map(lambda name: run(name, "conc"), selected))
    summary: dict[str, Any] = {}
    failures: list[str] = []
    for name, pair in zip(selected, batch, strict=True):
        div, comp, fast_div, errors = _compare_decode_pairs(
            solo[name], pair, thresholds, f"concurrent[{name}]"
        )
        summary[name] = {
            "rank": adapters[name].dp_rank,
            "first_lp_divergence": div,
            "first_fastpath_divergence": fast_div,
            **asdict(comp),
        }
        failures.extend(errors)
    accuracy_env.report["results"]["concurrent_batch_isolation"] = summary
    assert not failures, "\n".join(failures)


def _score_rows(body: dict[str, Any], prompt_tokens: int) -> tuple[list[float], list[float]]:
    usage = body["usage"]
    if body["object"] != "scoring" or (usage["prompt_tokens"], usage["completion_tokens"]) != (
        prompt_tokens,
        0,
    ):
        raise ValueError("Invalid score response or prompt token count")
    (logprobs,) = body["token_logprobs"]
    (scores,) = body["scores"]
    for row in (logprobs, scores):
        if len(row) != SCORE_LABEL_COUNT or not all(math.isfinite(v) for v in row):
            raise ValueError("Missing or non-finite score values")
    return logprobs, scores


def test_score_endpoint_numerical_parity(accuracy_env: AccuracyEnv) -> None:
    adapter = accuracy_env.adapter.paired(0)
    prompt_text = build_prompt_specs()["short_factual"]
    prompt_ids = adapter.tokenize(prompt_text)
    gen = adapter.decode_greedy(
        prompt_ids, 1, RequestOptions(cache_salt=f"score-gen-{time.time_ns()}")
    )
    assert gen.cached_tokens == 0, "Score generation was not cold"
    top_pairs = gen.decode_steps[0].top[:SCORE_LABEL_COUNT]
    label_ids = [tid for tid, _ in top_pairs]
    expected_lps = [lp for _, lp in top_pairs]
    payload = {
        "model": adapter.model,
        "query": prompt_text,
        "items": [""],
        "label_token_ids": label_ids,
        "return_token_logprobs": True,
    }
    raw = adapter.observe("/v1/score", {**payload, "apply_softmax": False})
    sm = adapter.observe("/v1/score", {**payload, "apply_softmax": True})
    got_lps, _ = _score_rows(raw, len(prompt_ids))
    _, got_probs = _score_rows(sm, len(prompt_ids))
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
class PeerRuns:
    prompt_ids: tuple[int, ...]
    rank: int
    lp: SequenceRun
    fast: SequenceRun
    prefill: SequenceRun

    def continuation(self) -> list[int]:
        return [s.token_id for s in self.prefill.prefill_steps]


def _collect_peer_case(
    adapter: EngineAdapter, prompt_ids: list[int], cont_ids: list[int], salt: str
) -> PeerRuns:
    if adapter.dp_rank is None:
        raise ValueError("Peer collection requires a pinned rank")
    count = len(cont_ids) or DEFAULT_PREFILL_SCORE_TOKENS
    lp, fast = _cold_pair(
        adapter, prompt_ids, count, RequestOptions(cache_salt=f"{salt}-lp"), f"{salt}-f"
    )
    prefill = adapter.score_prefill(
        prompt_ids + (cont_ids or list(lp.output_ids)),
        len(prompt_ids),
        RequestOptions(cache_salt=f"{salt}-pre"),
    )
    return PeerRuns(tuple(prompt_ids), adapter.dp_rank, lp, fast, prefill)


def _compare_peer_runs(
    primary: PeerRuns, peer: PeerRuns, thresholds: Thresholds, label: str
) -> tuple[dict[str, Any], list[str]]:
    if primary.rank != peer.rank or primary.prompt_ids != peer.prompt_ids:
        raise ValueError(f"{label}: different peer prompt or rank")
    cont = primary.continuation()
    if not cont or cont != peer.continuation():
        raise ValueError(f"{label}: missing or different peer continuation")
    for side in (primary, peer):
        if any(r.cached_tokens for r in (side.lp, side.fast, side.prefill)):
            raise ValueError(f"{label}: peer request was not cold")
        size = len(side.prompt_ids)
        if type(side.rank) is not int or side.rank < 0 or not size:
            raise ValueError(f"{label}: invalid peer rank or prompt")
        for run in (side.lp, side.fast):
            if run.prompt_tokens != size or len(run.output_ids) != len(cont):
                raise ValueError(f"{label}: inconsistent peer decode counts")
        if side.prefill.prompt_tokens != size + len(cont):
            raise ValueError(f"{label}: inconsistent peer prefill count")
    div, dec_comp, fast_div, failures = _compare_decode_pairs(
        (primary.lp, primary.fast), (peer.lp, peer.fast), thresholds, f"{label}.decode"
    )
    pre_comp = compare_sequences(
        primary.prefill.prefill_steps, peer.prefill.prefill_steps, tie_margin=thresholds.tie_margin
    )
    failures.extend(pre_comp.check(thresholds, f"{label}.prefill"))
    return (
        {
            "prompt_tokens": len(primary.prompt_ids),
            "rank": primary.rank,
            "decode_divergence": div,
            "fastpath_divergence": fast_div,
            "primary_mtp_drafted": primary.fast.mtp_drafted_tokens,
            "peer_mtp_drafted": peer.fast.mtp_drafted_tokens,
            "prefill": asdict(pre_comp),
            "decode": asdict(dec_comp),
        },
        failures,
    )


def test_peer_mode_parity(accuracy_env: AccuracyEnv) -> None:
    peer_url = os.environ.get(ENV_PEER_URL, "").strip().rstrip("/")
    if not peer_url:
        if accuracy_env.require_full:
            pytest.fail(f"Missing {ENV_PEER_URL}")
        pytest.skip(f"{ENV_PEER_URL} is not set")
    label = os.environ.get(ENV_PEER_LABEL, "peer").strip() or "peer"
    peer = _native_adapter(peer_url)
    if accuracy_env.require_full:
        assert label.lower() in STRICT_PEER_LABELS, "Full coverage requires a strict peer"
        assert peer_url != accuracy_env.adapter.client.base_url, "Peer is the primary server"
        assert peer.model == accuracy_env.adapter.model, "Peer model mismatch"
        validate_peer(accuracy_env.adapter, peer, label)
        peer.vocab_size = accuracy_env.adapter.vocab_size
        accuracy_env.report["peer_server_info"] = peer.info
    peer.observations = accuracy_env.adapter.observations
    thresholds = (
        accuracy_env.profile.strict_peer
        if label.lower() in STRICT_PEER_LABELS
        else accuracy_env.profile.peer_mode
    )
    prompts = _prompt_tokens_map(accuracy_env.adapter, accuracy_env.reference)
    nonce = time.time_ns()
    summary: dict[str, Any] = {}
    failures: list[str] = []
    size = min(peer.info["dp_size"], accuracy_env.server_info["dp_size"])
    for index, (name, (prompt_ids, cont_ids)) in enumerate(prompts.items()):
        salt = f"peer-{label}-{nonce}-{name}"
        adapter = accuracy_env.adapter.paired(index % size)
        a = _collect_peer_case(adapter, prompt_ids, cont_ids, f"{salt}-a")
        b = _collect_peer_case(peer.paired(index % size), prompt_ids, a.continuation(), f"{salt}-b")
        case_metrics, case_failures = _compare_peer_runs(a, b, thresholds, f"peer({label})[{name}]")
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
    long_th = accuracy_env.long_thresholds()
    failures: list[str] = []
    if len(prompt_ids) < LONG_65K_MIN_TOKENS:
        failures.append(f"long[{name}]: prompt_tokens={len(prompt_ids)} < {LONG_65K_MIN_TOKENS}")
    pre_summary: dict[str, Any] | None = None
    if case and case.get("prefill_steps") and case.get("continuation_ids"):
        cont_ids = [int(tid) for tid in case["continuation_ids"]]
        pre_opts = RequestOptions(top_k=top_k, cache_salt=f"{salt}-pre-{name}")
        pre_run = accuracy_env.adapter.score_prefill(
            prompt_ids + cont_ids, len(prompt_ids), pre_opts
        )
        assert pre_run.cached_tokens == 0, f"long_prefill[{name}]: not cold"
        pre_comp = compare_sequences(
            _steps_from_ref(case["prefill_steps"], cont_ids),
            pre_run.prefill_steps,
            tie_margin=cross_th.tie_margin,
        )
        pre_summary = {"cached_tokens": pre_run.cached_tokens, **asdict(pre_comp)}
        label = f"long_prefill[{name}]"
        pre_summary["standard_failures"] = pre_comp.check(cross_th, label)
        pre_summary["raw_failures"] = pre_comp.check(long_th, label)
        active = "standard_failures" if accuracy_env.require_full else "raw_failures"
        failures.extend(pre_summary[active])
    lp_opts = RequestOptions(top_k=top_k, cache_salt=f"{salt}-lp-{name}")
    lp_run, fast_run = _cold_pair(
        accuracy_env.adapter, prompt_ids, decode_tokens, lp_opts, f"{salt}-fast-{name}"
    )
    dec_summary: dict[str, Any] = {}
    if case:
        ref_dec = _steps_from_ref(case["decode_steps"], ref_ids)
        dec_summary, errors = accuracy_env.compare_decode(
            ref_dec, lp_run, f"long_decode[{name}]", long_context=True
        )
        failures.extend(errors)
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
            "first_ref_divergence": dec_summary.get("first_ref_divergence"),
            "first_fastpath_divergence": fast_div,
            "mtp_drafted_tokens": fast_run.mtp_drafted_tokens,
            "mtp_accepted_tokens": fast_run.mtp_accepted_tokens,
            "prefill": pre_summary,
            "decode": dec_summary or None,
            "decode_core_exception": dec_summary.get("decode_core_exception", False),
            "decode_core_exception_eligible": dec_summary.get(
                "decode_core_exception_eligible", False
            ),
        },
        failures,
    )


def test_long_context_65k_sparse_parity(accuracy_env: AccuracyEnv) -> None:
    if not _flag_enabled(ENV_LONG_CONTEXT, default=accuracy_env.profile.name == "deepseek"):
        if accuracy_env.require_full:
            pytest.fail("Full coverage requires the 65K check")
        pytest.skip(f"65K long-context check disabled for profile {accuracy_env.profile.name!r}")
    ctx_limit = _server_context_limit(accuracy_env.server_info)
    if ctx_limit is not None and ctx_limit < LONG_65K_MIN_TOKENS:
        if accuracy_env.require_full:
            pytest.fail("Server context limit does not cover 65K")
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
    for index, (name, prompt_ids, case) in enumerate(targets):
        paired = replace(accuracy_env, adapter=accuracy_env.adapter.paired(index))
        metrics, case_failures = _compare_long_65k_case(paired, name, prompt_ids, case, salt)
        metrics["rank"] = paired.adapter.dp_rank
        summary[name] = metrics
        failures.extend(case_failures)
    accuracy_env.report["results"]["long_context_65k_sparse_parity"] = summary
    assert not failures, "\n".join(failures)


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
    solo: tuple[ChatRun, ChatRun],
    conc_fast: ChatRun,
    evidence: list[ChatRun] | ChatVocabulary,
    *,
    tie_margin: float,
    label: str,
) -> str | None:
    solo_lp, solo_fast = solo
    if not solo_lp.prompt_ids == solo_fast.prompt_ids == conc_fast.prompt_ids:
        raise ValueError(f"{label}: unscorable, different chat prompt IDs")
    div = first_divergence_index(solo_fast.output_ids, conc_fast.output_ids)
    if div is None:
        return None
    history = solo_fast.output_ids[:div]
    if solo_lp.output_ids[:div] != history:
        return f"{label}: unscorable at step {div}, solo LP history diverged earlier"
    top = solo_lp.steps[div].top
    if isinstance(evidence, ChatVocabulary):
        keys = {evidence.ids[key[0]]: key for key, _ in top}
    else:
        selected = {
            (run.output_ids[div], run.steps[div].token_key)
            for run in (solo_lp, *evidence)
            if run.prompt_ids == solo_lp.prompt_ids and run.output_ids[:div] == history
        }
        keys = dict(selected)
        if len(keys) != len(selected) or len(set(keys.values())) != len(keys):
            return f"{label}: unscorable at step {div}, ambiguous chat token mapping"
    values = dict(top)
    for tid in (solo_fast.output_ids[div], conc_fast.output_ids[div]):
        if tid not in keys or keys[tid] not in values:
            return f"{label}: unscorable at step {div}, no aligned top score for ID {tid}"
        gap = top[0][1] - values[keys[tid]]
        if gap > tie_margin:
            return f"{label}: fastpath diverged at step {div} (ID={tid}, gap={gap:.4f})"
    return None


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
    body = adapter.observe("/v1/chat/completions", payload)
    return _parse_chat_completion(body, max_tokens, top_k, vocab_size=adapter.vocab_size)


def _parse_chat_completion(
    body: dict[str, Any], max_tokens: int, top_k: int, *, vocab_size: int | None = None
) -> ChatRun:
    choices = body.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeError(f"Expected 1 chat choice, got {choices!r}")
    choice, usage = choices[0], body["usage"]
    pt, ct = int(usage["prompt_tokens"]), int(usage["completion_tokens"])
    if pt <= 0 or ct != max_tokens:
        raise RuntimeError(f"Unexpected usage prompt={pt} completion={ct}")
    prompt_ids = tuple(choice["prompt_token_ids"])
    output_ids = tuple(choice["token_ids"])
    if len(prompt_ids) != pt or usage["prompt_tokens_details"]["cached_tokens"] != 0:
        raise ValueError("Chat prompt evidence is inconsistent or cached")
    if any(type(tid) is not int or tid < 0 for tid in (*prompt_ids, *output_ids)):
        raise ValueError("Invalid chat token ID")
    if len(output_ids) != max_tokens:
        raise RuntimeError(f"Expected {max_tokens} token_ids, got {len(output_ids)}")
    steps: tuple[ChatStepRaw, ...] = ()
    if top_k > 0:
        raw_lp = (choice.get("logprobs") or {}).get("content")
        if not isinstance(raw_lp, list) or len(raw_lp) != max_tokens:
            raise RuntimeError(f"Expected {max_tokens} chat logprob steps, got {raw_lp!r}")
        steps = parse_chat_steps(raw_lp, top_k)
        for step in _chat_steps_to_dists(steps, {}):
            validate_step(step, vocab_size, greedy=True)
    return ChatRun(prompt_ids=prompt_ids, output_ids=output_ids, steps=steps)


def _run_saturation_wave(
    adapter: EngineAdapter, *, concurrency: int, nonce: int, top_k: int
) -> tuple[ChatWave, float]:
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
    lp_wave: ChatWave,
    fast_wave: ChatWave,
    thresholds: Thresholds,
    vocabulary: ChatVocabulary | None = None,
) -> tuple[dict[str, Any], list[str]]:
    if vocabulary is not None:
        for lp, fast in solo.values():
            vocabulary.verify(lp)
            vocabulary.verify(fast)
        vocabulary.verify_wave(lp_wave)
        vocabulary.verify_wave(fast_wave)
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
    witnesses: dict[str, list[ChatRun]] = {name: [] for name in solo}
    for idx, name, conc_lp, err in lp_wave:
        if err is not None or conc_lp is None:
            stats["lp_errors"] += 1
            failures.append(f"sat64_lp[lane={idx}:{name}]: {err}")
            continue
        solo_lp = solo[name][0]
        if conc_lp.prompt_ids != solo_lp.prompt_ids:
            failures.append(f"sat64_lp[lane={idx}:{name}]: different chat prompt IDs")
            continue
        if vocabulary is None:
            witnesses[name].append(conc_lp)
        stats["lp_exact_output_matches"] += int(conc_lp.output_ids == solo_lp.output_ids)
        key_ids: dict[tuple[bytes, str], int] = {}
        solo_d = _chat_steps_to_dists(solo_lp.steps, key_ids)
        conc_d = _chat_steps_to_dists(conc_lp.steps, key_ids)
        div = first_divergence_index(solo_lp.output_ids, conc_lp.output_ids)
        plen = len(solo_d) if div is None else div + 1
        comp = compare_sequences(
            solo_d[:plen], conc_d[:plen], tie_margin=thresholds.tie_margin, decode=True
        )
        stats["max_js"] = max(stats["max_js"], comp.max_js)
        stats["head_max_abs_diff"] = max(stats["head_max_abs_diff"], comp.head_max_abs_diff)
        stats["hard_top1_mismatches"] += comp.hard_top1_mismatches
        failures.extend(comp.check(thresholds, f"sat64_lp[lane={idx}:{name}]"))
    for idx, name, conc_fast, err in fast_wave:
        if err is not None or conc_fast is None:
            stats["fast_errors"] += 1
            failures.append(f"sat64_fast[lane={idx}:{name}]: {err}")
            continue
        stats["fast_exact_output_matches"] += int(conc_fast.output_ids == solo[name][1].output_ids)
        fast_err = _check_chat_fastpath(
            solo[name],
            conc_fast,
            vocabulary or witnesses[name],
            tie_margin=thresholds.tie_margin,
            label=f"sat64_fast[lane={idx}:{name}]",
        )
        if fast_err:
            failures.append(fast_err)
    return stats, failures


def test_concurrent_64way_chat_saturation(accuracy_env: AccuracyEnv) -> None:
    if not _flag_enabled(ENV_CONCURRENT_64, default=accuracy_env.profile.name == "deepseek"):
        if accuracy_env.require_full:
            pytest.fail("Full coverage requires the saturation check")
        pytest.skip(f"64-way saturation check disabled for profile {accuracy_env.profile.name!r}")
    conc_raw = os.environ.get(ENV_SATURATION_CONCURRENCY, "").strip()
    concurrency = int(conc_raw) if conc_raw else SATURATION_CONCURRENCY
    if concurrency < 1:
        raise ValueError(f"{ENV_SATURATION_CONCURRENCY} must be >= 1, got {concurrency}")
    vocabulary = accuracy_env.vocabulary or chat_vocabulary(
        accuracy_env.server_info, accuracy_env.adapter.model
    )
    if accuracy_env.require_full:
        assert concurrency == SATURATION_CONCURRENCY, "Full coverage requires 64-way saturation"
        assert vocabulary is not None, "Full coverage requires a pinned chat tokenizer"
    if vocabulary is not None:
        accuracy_env.report["chat_tokenizer"] = {
            "path": str(vocabulary.path),
            "sha256": vocabulary.sha256,
            "unique_bytes": len(vocabulary.ids),
        }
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
        solo, lp_wave, fast_wave, accuracy_env.profile.concurrent, vocabulary
    )
    accuracy_env.report["results"]["concurrent_64way_chat_saturation"] = {
        "concurrency": concurrency,
        "wall_seconds_lp": round(wall_lp, 3),
        "wall_seconds_fast": round(wall_fast, 3),
        **metrics,
    }
    assert not failures, "\n".join(failures)
