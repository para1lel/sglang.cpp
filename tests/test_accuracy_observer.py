"""Offline regressions for fast-path evidence in the inference accuracy suite."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from accuracy_chat import ChatRun, ChatStepRaw, ChatVocabulary, chat_vocabulary, parse_chat_steps
from accuracy_metrics import validate_step
from accuracy_policy import (
    AccuracyEnv,
    _validate_case,
    load_reference,
    validate_full_reference,
    validate_peer,
)
from accuracy_suite import (
    CROSS_ENGINE_THRESHOLDS,
    DEEPSEEK_BATCH_THRESHOLDS,
    DEEPSEEK_CROSS_THRESHOLDS,
    STRICT_SELF_THRESHOLDS,
    THRESHOLD_PROFILES,
    EngineAdapter,
    SequenceRun,
    StepDist,
    check_fastpath_tokens,
    compare_sequences,
    compare_step,
    token_ids_sha256,
)
from live_http import ApiClient
from test_inference_accuracy import (
    PeerRuns,
    _check_chat_fastpath,
    _compare_decode_pairs,
    _compare_peer_runs,
    _score_rows,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_fastpath_rejects_a_score_from_another_history() -> None:
    divergent = StepDist(3621, -0.5, ((3621, -0.5), (944, -1.0)))
    wrong_row = StepDist(270, -0.25958088, ((270, -0.25958088), (566, -2.1345809)))
    observed = (944, 6310)
    candidate = (944, 270)
    div, error = check_fastpath_tokens(
        (divergent, wrong_row),
        observed,
        candidate,
        tie_margin=DEEPSEEK_BATCH_THRESHOLDS.tie_margin,
        label="prose",
    )
    assert div == 1
    assert error
    assert "LP history diverged at step 0" in error
    matched = StepDist(944, -0.5, ((944, -0.5), (3621, -1.0)))
    near = StepDist(6310, -1.6257129, ((6310, -1.6257129), (270, -1.8757129)))
    assert check_fastpath_tokens(
        (matched, near),
        observed,
        candidate,
        tie_margin=DEEPSEEK_BATCH_THRESHOLDS.tie_margin,
        label="prose",
    ) == (1, None)


@pytest.mark.parametrize(
    ("left", "right"), [((65796,), (327,)), ((327,), (65796,)), ((327,), ()), ((1,), (327,))]
)
def test_fastpath_checks_both_emitted_ids_and_rejects_truncation(
    left: tuple[int, ...], right: tuple[int, ...]
) -> None:
    lp = StepDist(327, -0.3783484, ((327, -0.3783484), (65796, -2.2533484)))
    _, error = check_fastpath_tokens(
        (lp,), left, right, tie_margin=DEEPSEEK_BATCH_THRESHOLDS.tie_margin, label="prefix"
    )
    assert error, (left, right)


def test_unequal_cache_hits_leave_lp_distribution_checks_intact() -> None:
    step = StepDist(1, -0.5, ((1, -0.5), (2, -1.0)))
    lp = SequenceRun(3893, 0, (1,), (), (step,), 0, 0, 0)
    fast = replace(lp, decode_steps=())
    warm = replace(lp, cached_tokens=3840), replace(fast, cached_tokens=3584)
    _, _, _, errors = _compare_decode_pairs((lp, fast), warm, DEEPSEEK_BATCH_THRESHOLDS, "prefix")
    assert any("unscorable" in error for error in errors)
    assert any("min_shared_tokens" in error for error in errors)


@pytest.mark.parametrize("field", ["scores", "token_logprobs"])
def test_score_rejects_nan_and_extra_items(field: str) -> None:
    body = {
        "object": "scoring",
        "usage": {"prompt_tokens": 28, "completion_tokens": 0},
        "scores": [[0.96, 0.02, 0.01, 0.01]],
        "token_logprobs": [[-0.04, -3.91, -4.61, -4.61]],
    }
    assert _score_rows(body, 28) == (body["token_logprobs"][0], body["scores"][0])
    with pytest.raises(ValueError, match="prompt token count"):
        _score_rows(body, 29)
    with pytest.raises(ValueError, match="non-finite"):
        _score_rows({**body, field: [[0.0, float("nan"), 0.0, 0.0]]}, 28)
    with pytest.raises(ValueError, match="too many values"):
        _score_rows({**body, field: body[field] * 2}, 28)


def test_chat_alternative_requires_matching_selected_id_and_history() -> None:
    a, b, c = (b"A", "A"), (b"B", "B"), (b"C", "C")
    step = ChatStepRaw(a, -0.8, ((a, -0.8), (b, -0.9), (c, -3.0)))
    solo_lp = ChatRun((0, 2), (7, 7), (step, step))
    solo_fast = replace(solo_lp, steps=())
    candidate = replace(solo_fast, output_ids=(7, 8))
    selected = ChatStepRaw(b, -0.8, ((b, -0.8), (a, -0.9), (c, -3.0)))
    witness = replace(candidate, steps=(step, selected))

    def check(*runs: ChatRun) -> str | None:
        return _check_chat_fastpath(
            (solo_lp, solo_fast),
            candidate,
            list(runs),
            tie_margin=DEEPSEEK_BATCH_THRESHOLDS.tie_margin,
            label="chat",
        )

    assert check(witness) is None
    assert check()
    assert check(replace(witness, prompt_ids=(0, 3)))
    assert check(replace(witness, output_ids=(8, 8)))
    assert check(witness, replace(witness, output_ids=(7, 9)))
    far = ChatStepRaw(c, -0.8, ((c, -0.8), (a, -0.9), (b, -3.0)))
    error = check(replace(witness, steps=(step, far)))
    assert error
    assert "gap=2.2000" in error


def test_pinned_chat_alternative_uses_bytes_and_matching_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "tokenizer.json"
    info = {"tokenizer_path": str(tmp_path), "served_model_name": "model"}
    cfg = {
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": {"A": 1, "¡": 2, "¢": 3, "ĠA": 4}},
        "added_tokens": [{"id": 0, "content": "<bos>"}],
    }
    raw = json.dumps(cfg).encode()
    path.write_bytes(raw)
    monkeypatch.setenv("SGLANG_ACCURACY_TOKENIZER_JSON", str(path))
    monkeypatch.setenv("SGLANG_ACCURACY_TOKENIZER_SHA256", hashlib.sha256(raw).hexdigest())
    vocab = chat_vocabulary(info, "model")
    assert vocab is not None
    assert vocab.ids == {b"<bos>": 0, b"A": 1, b"\xa1": 2, b"\xa2": 3, b" A": 4}
    a, b, c = (b"A", "A"), (b"\xa1", "\ufffd"), (b"\xa2", "\ufffd")
    step = ChatStepRaw(a, -0.8, ((a, -0.8), (b, -0.9), (c, -3.0)))
    lp = ChatRun((0, 4), (1, 1), (step, step))
    vocab.verify(lp)
    fast = replace(lp, steps=())

    def check(candidate: int, first: int = 1) -> str | None:
        return _check_chat_fastpath(
            (lp, replace(fast, output_ids=(first, 1))),
            replace(fast, output_ids=(first, candidate)),
            vocab,
            tie_margin=DEEPSEEK_BATCH_THRESHOLDS.tie_margin,
            label="chat",
        )

    assert check(2) is None
    assert "gap=2.2000" in str(check(3))
    assert "unscorable" in str(check(2, first=4))
    assert "unscorable" in str(check(4))
    with pytest.raises(ValueError, match="Unknown chat token ID"):
        vocab.verify(replace(fast, output_ids=(1, 5)))
    with pytest.raises(ValueError, match="Unknown top token bytes"):
        vocab.verify(replace(lp, steps=(step, replace(step, top=(((b"C", "C"), -0.8),)))))
    with pytest.raises(ValueError, match="Selected token ID"):
        vocab.verify(replace(lp, output_ids=(1, 3)))
    with pytest.raises(ValueError, match="served identity"):
        chat_vocabulary(info, "other")
    with pytest.raises(ValueError, match="served identity"):
        chat_vocabulary({**info, "tokenizer_path": str(tmp_path / "other")}, "model")
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        chat_vocabulary(info, "model")
    cfg["added_tokens"] = [{"id": 0, "content": " A"}]
    bad = json.dumps(cfg).encode()
    path.write_bytes(bad)
    monkeypatch.setenv("SGLANG_ACCURACY_TOKENIZER_SHA256", hashlib.sha256(bad).hexdigest())
    with pytest.raises(ValueError, match="ambiguous"):
        chat_vocabulary(info, "model")


def test_chat_rejects_altered_bytes_and_missing_top_alternatives() -> None:
    entry = {"bytes": [65], "token": "A", "logprob": -0.8}
    row = {**entry, "top_logprobs": [entry]}
    with pytest.raises(ValueError, match="raw bytes"):
        parse_chat_steps([{**row, "bytes": [66]}], 1)
    with pytest.raises(ValueError, match="missing"):
        parse_chat_steps([row], 2)
    with pytest.raises(ValueError, match="Ambiguous"):
        parse_chat_steps([{**row, "top_logprobs": [entry, entry]}], 2)


def _distribution(*entries: tuple[int, float]) -> StepDist:
    top = tuple((tid, math.log(probability)) for tid, probability in entries)
    return StepDist(*top[0], top)


def _dominant(token_id: int, first: int, probability: float = 0.999) -> StepDist:
    tail = (1.0 - probability) / 100
    return _distribution((token_id, probability), *((i, tail) for i in range(first, first + 19)))


def test_equal_cutoff_swaps_do_not_spend_the_unseen_tail() -> None:
    ref = _distribution((1, 0.3), (2, 0.001))
    cand = _distribution((1, 0.3), (3, 0.001))
    comp = compare_step(ref, cand, position=0, tie_margin=0.1)
    assert comp.js_divergence == 0
    assert comp.evidence.shared_js == 0
    assert comp.evidence.reference_remainder == pytest.approx(0.7)
    assert comp.evidence.upper_js == pytest.approx(0.7 * math.log(2))
    assert comp.kl_ref_cand == 0


def test_residual_js_uses_normalized_head_and_unseen_mass() -> None:
    ref = _distribution((1, 0.75))
    cand = _distribution((1, 0.25))
    step = compare_step(ref, cand, position=0, tie_margin=0.1)
    expected = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)
    assert step.js_divergence == pytest.approx(expected)
    assert step.kl_ref_cand == pytest.approx(0.5 * math.log(3))
    assert step.head_max_abs_diff == pytest.approx(math.log(3))


def test_missing_high_probability_ids_have_a_nonzero_cost() -> None:
    ref = _distribution((1, 0.65), (4, 0.2), (2, 0.001))
    cand = _distribution((3, 0.65), (4, 0.2), (2, 0.001))
    for left, right in ((ref, cand), (cand, ref)):
        step = compare_step(left, right, position=0, tie_margin=0.4)
        assert step.evidence.shared_js == 0
        assert step.js_divergence > DEEPSEEK_CROSS_THRESHOLDS.max_js
        assert step.hard_top1_mismatch
        assert step.evidence.reference_winner.logprob_gap is None
        assert step.evidence.reference_winner.mass_regret_lower == pytest.approx(0.649)
    a, b = _distribution((1, 1.0)), _distribution((2, 1.0))
    disjoint = compare_step(a, b, position=0, tie_margin=0.4)
    assert disjoint.js_divergence == pytest.approx(math.log(2))


def test_concentrated_support_preserves_other_checks_and_profiles() -> None:
    a, b = _dominant(1, 2), _dominant(1, 21)
    comp = compare_sequences((a,), (b,), tie_margin=0.4)
    assert comp.min_shared_tokens == 1
    assert comp.check(DEEPSEEK_CROSS_THRESHOLDS, "cross")
    assert not comp.check(DEEPSEEK_CROSS_THRESHOLDS, "cross", concentrated_support=True)
    for th in (CROSS_ENGINE_THRESHOLDS, DEEPSEEK_BATCH_THRESHOLDS, STRICT_SELF_THRESHOLDS):
        assert comp.check(th, "other", concentrated_support=True)
    flat_a, flat_b = _dominant(1, 2, 0.98), _dominant(1, 21, 0.98)
    for x, y in ((flat_a, flat_b), (a, replace(b, top=b.top[:-1])), (a, _dominant(2, 21))):
        mixed = compare_sequences((a, x), (b, y), tie_margin=0.4, decode=True)
        failures = mixed.check(DEEPSEEK_CROSS_THRESHOLDS, "cross", concentrated_support=True)
        assert any("min_shared_tokens" in failure for failure in failures)


def test_logprob_shift_and_wrong_steps_are_visible() -> None:
    a, b = _dominant(1, 2), _dominant(2, 21)
    shifted = replace(a, logprob=a.logprob - 1, top=tuple((i, lp - 1) for i, lp in a.top))
    comp = compare_sequences((a,), (shifted,), tie_margin=0.4)
    failures = comp.check(DEEPSEEK_CROSS_THRESHOLDS, "shift", concentrated_support=True)
    assert any("head_mean_abs_diff" in failure for failure in failures)
    assert any("mean_abs_diff" in failure for failure in failures)
    with pytest.raises(ValueError, match="first decode split"):
        compare_sequences((a, b), (b, a), tie_margin=0.4, decode=True)
    with pytest.raises(ValueError, match="forced IDs"):
        compare_sequences((a, b), (a, a), tie_margin=0.4)
    with pytest.raises(ValueError, match="unequal"):
        compare_sequences((a, b), (b,), tie_margin=0.4)


def test_margins_distinguish_ties_from_confident_flips() -> None:
    tied = _distribution((1, 0.49), (2, 0.49))
    rival = _distribution((2, 0.9), (1, 0.09))
    comp = compare_sequences((tied,), (rival,), tie_margin=0.4, decode=True)
    assert comp.near_tie_flips == 1
    flip = comp.top1_flips[0].evidence
    assert flip.reference_winner.logprob_gap == 0
    assert flip.candidate_winner.logprob_gap == pytest.approx(math.log(10.0))
    assert flip.candidate_winner.mass_regret_lower == pytest.approx(0.81)
    reverse = compare_sequences((rival,), (tied,), tie_margin=0.4, decode=True)
    assert reverse.hard_top1_mismatches == 1


def test_invalid_top_rows_cannot_bypass_score_or_support_checks() -> None:
    valid = _distribution((1, 0.5), (2, 0.4))
    for row in (
        _distribution((1, 0.6), (2, 0.41)),
        _distribution((1, 0.6), (1, 0.4)),
        _distribution((1, 0.1), (2, 0.5)),
        _distribution((1, 0.5), (2, math.nan)),
        replace(valid, logprob=-1.0),
        replace(valid, token_id=3),
        replace(valid, token_id=3, logprob=math.log(0.25)),
        StepDist.from_dict({**valid.to_dict(), "token_id": 1.5}),
        StepDist.from_dict({**valid.to_dict(), "top": [[True, valid.logprob]]}),
    ):
        with pytest.raises(ValueError, match=r"prob|ranked|duplicate|cutoff|selected|Selected"):
            compare_step(valid, row, position=0, tie_margin=0.4)
    rounded = _distribution((1, 0.5), (2, 0.5 - 1e-8), (3, 1e-7))
    step = compare_step(rounded, rounded, position=0, tie_margin=0.4)
    assert step.js_divergence == 0
    assert step.evidence.reference_remainder == pytest.approx(0.0)


def test_peer_replay_requires_cold_identical_rank_prompt_and_continuation() -> None:
    step, other = _dominant(1, 2), _dominant(2, 21)
    lp = SequenceRun(2, 0, (1,), (), (step,), 0, 0, 0)
    fast = replace(lp, decode_steps=())
    pre = replace(lp, prompt_tokens=3, prefill_steps=(step,))
    a = PeerRuns((0, 9), 3, lp, fast, pre)
    for changed in (
        replace(a, rank=1),
        replace(a, prompt_ids=(0, 8)),
        replace(a, fast=replace(fast, cached_tokens=1)),
        replace(a, prefill=replace(pre, prefill_steps=(other,))),
        replace(a, prefill=replace(pre, prompt_tokens=2)),
    ):
        with pytest.raises(ValueError, match="peer"):
            _compare_peer_runs(a, changed, STRICT_SELF_THRESHOLDS, "strict")
    b = replace(a, fast=replace(fast, output_ids=(2,)))
    for left, right in ((a, b), (b, a)):
        _, errors = _compare_peer_runs(left, right, STRICT_SELF_THRESHOLDS, "strict")
        assert any("fastpath diverged" in e for e in errors)


def _full_policy() -> AccuracyEnv:
    name = "DeepSeek-observer"
    return AccuracyEnv(
        EngineAdapter(ApiClient("http://127.0.0.1", 1.0), engine="vllm", model=name),
        {"served_model_name": name},
        {"model": name, "engine": "vllm", "top_k": 20, "bos_token_id": 0, "eos_token_id": 1},
        THRESHOLD_PROFILES["deepseek"],
        {"model": name},
        require_full=True,
    )


def _decode(steps: tuple[StepDist, ...]) -> SequenceRun:
    return SequenceRun(4, 0, tuple(s.token_id for s in steps), (), steps, 0, 0, 0)


def test_full_decode_rejects_wrong_first_step_despite_identical_core() -> None:
    ref = (_dominant(2, 10),) * 16
    run = _decode((_dominant(3, 10), *ref[1:]))
    env = _full_policy()
    full, errors = env.compare_decode(ref, run, "long", long_context=True)
    assert full["decode_core_exception_eligible"]
    assert not full["decode_core_exception"]
    assert not full["historical_failures"]
    assert errors == full["standard_failures"]
    assert any("max_js" in e for e in errors)
    old, errors = replace(env, require_full=False).compare_decode(
        ref, run, "long", long_context=True
    )
    assert old["decode_core_exception"]
    assert old["raw_failures"]
    assert not errors


def test_full_decode_preserves_capped_and_aligned_post_eos_rows() -> None:
    first, end, bos = (_dominant(i, 10) for i in (2, 1, 0))
    ref = (first, end, bos, first, first)
    run = _decode((first, end, bos, _dominant(3, 10), end))
    metrics, errors = _full_policy().compare_decode(ref, run, "decode")
    assert not metrics["standard_failures"]
    assert metrics["steps_compared"] == len((first, end))
    assert metrics["full_history"]["steps_compared"] == len(ref) - 1
    assert metrics["full_history"]["first_ref_divergence"] == len(ref) - 2
    assert any("max_js" in e for e in errors)
    with pytest.raises(ValueError, match="unequal"):
        _full_policy().compare_decode(ref, _decode(ref[:-1]), "decode")
    with pytest.raises(ValueError, match="different token history"):
        _full_policy().compare_decode(ref, replace(run, decode_steps=ref), "decode")


def test_concentrated_support_requires_verified_reference_identity(tmp_path: Path) -> None:
    env = _full_policy()
    comp = compare_sequences((_dominant(1, 2),), (_dominant(1, 21),), tie_margin=0.4)
    assert env.check_reference(comp, DEEPSEEK_CROSS_THRESHOLDS, "ref")
    vocab = ChatVocabulary({bytes([i]): i for i in range(40)}, "", tmp_path)
    env = replace(env, vocabulary=vocab)
    assert not env.check_reference(comp, DEEPSEEK_CROSS_THRESHOLDS, "ref")
    for key, alternate in (("model", "other"), ("top_k", 10), ("engine", "sglang")):
        wrong = replace(env, reference={**(env.reference or {}), key: alternate})
        assert wrong.check_reference(comp, DEEPSEEK_CROSS_THRESHOLDS, "ref")


def test_full_mode_rejects_missing_or_empty_witnesses() -> None:
    name = "model"
    with pytest.raises(ValueError, match="matching vLLM"):
        validate_full_reference(None, name, name)
    witness = {
        "engine": "vllm",
        "model": name,
        "top_k": 20,
        "decode_tokens": 24,
        "prefill_score_tokens": 16,
        "cases": {},
    }
    with pytest.raises(ValueError, match="Incomplete reference cases"):
        validate_full_reference(witness, name, name)
    with pytest.raises(ValueError, match="matching vLLM"):
        validate_full_reference(witness, name, "other")


def test_bounds_enclose_known_full_vocabulary_js() -> None:
    p = (0.43, 0.35, 0.12, 0.07, 0.03)
    q = (0.09, 0.14, 0.39, 0.32, 0.06)
    exact = math.fsum(
        0.5 * x * math.log(2 * x / (u + v)) for u, v in zip(p, q, strict=True) for x in (u, v)
    )
    for k in range(1, len(p) + 1):
        a, b = (
            _distribution(*sorted(enumerate(row), key=lambda item: -item[1])[:k]) for row in (p, q)
        )
        bounds = compare_step(a, b, position=0, tie_margin=0.1).evidence
        assert bounds.shared_js <= bounds.lower_js <= exact + 1e-14
        assert bounds.upper_js >= exact - 1e-14
        if k == len(p):
            assert bounds.lower_js == pytest.approx(exact)
            assert bounds.upper_js == pytest.approx(exact)


def test_missing_runner_up_and_unlisted_forced_score_fail_in_both_directions() -> None:
    tails = tuple((i, 0.004) for i in range(18))
    ref, other = (_distribution((100, 0.5), (second, 0.4), *tails) for second in (101, 102))
    forced = replace(ref, token_id=201, logprob=-10.0)
    for left, right, gap in (
        (ref, other, math.log(100)),
        (forced, replace(forced, logprob=-50.0), 40.0),
    ):
        for a, b in ((left, right), (right, left)):
            prefix = (ref,) * 15
            summary = compare_sequences((*prefix, a), (*prefix, b), tie_margin=0.4)
            failure = summary.check(DEEPSEEK_CROSS_THRESHOLDS, "forced", concentrated_support=True)
            assert any("step 15" in error for error in failure)
            assert summary.worst_head_gap
            assert summary.worst_head_gap.abs_diff_lower == pytest.approx(gap)


@pytest.mark.parametrize("outside", [False, True])
def test_missing_head_cannot_use_mass_reserved_for_another_token(*, outside: bool) -> None:
    tails = tuple((i, 0.005) for i in range(19))
    left = _distribution((100, 0.8), (101, 0.1), *tails[:-1])
    right = _distribution((100, 0.900999 if outside else 0.904999), *tails)
    if outside:
        left = replace(left, token_id=500, logprob=math.log(0.004))
        right = replace(right, token_id=500, logprob=math.log(0.004))
    for a, b in ((left, right), (right, left)):
        summary = compare_sequences((a,), (b,), tie_margin=0.4)
        assert summary.worst_head_gap
        assert summary.worst_head_gap.token_id == left.top[1][0]
        cap = 1e-6 + (20 + outside) * 2.0**-23
        assert summary.worst_head_gap.abs_diff_lower == pytest.approx(math.log(0.1 / cap))
        errors = summary.check(DEEPSEEK_CROSS_THRESHOLDS, "forced", concentrated_support=True)
        assert any("token 101" in error for error in errors)


def test_missing_head_respects_loose_residual_ties_and_roundoff() -> None:
    tails = tuple((i, 0.005) for i in range(19))
    ref = _distribution((100, 0.8), (101, 0.1), *tails[:-1])
    tied = _distribution((100, 0.9), (101, 0.005), *tails[:-1])
    loose = _distribution((100, 0.9), *tails)
    rounded = _distribution((100, 0.9050002), *tails)
    for a, b, expected in (
        (ref, loose, math.log(20)),
        (tied, loose, 0.0),
        (ref, rounded, math.log(0.1 / (20 * 2.0**-23))),
    ):
        for left, right in ((a, b), (b, a)):
            row = compare_step(left, right, position=0, tie_margin=0.4)
            assert row.head_gap.abs_diff_lower == pytest.approx(expected)


def test_missing_winner_is_checked_even_below_the_head_floor() -> None:
    tails = tuple((i, 0.004) for i in range(19))
    left = _distribution((100, 0.005), *tails)
    right = _distribution(*tails, (101, 0.004))
    row = compare_step(left, right, position=0, tie_margin=0.4)
    assert row.head_gap.token_id == left.token_id
    assert row.head_gap.abs_diff_lower == pytest.approx(math.log(0.005 / 0.004))


def test_residual_must_fit_unobserved_vocabulary_and_selected_token() -> None:
    a = _distribution((1, 0.4), (0, 0.2))
    validate_step(a, 4, greedy=True)
    with pytest.raises(ValueError, match="residual"):
        validate_step(a, 3, greedy=True)
    with pytest.raises(ValueError, match="residual"):
        validate_step(replace(a, token_id=2, logprob=math.log(0.1)), 4, greedy=False)
    with pytest.raises(ValueError, match="outside"):
        validate_step(replace(a, token_id=4, logprob=math.log(0.2)), 4, greedy=False)
    tied = _distribution((0, 0.4), (1, 0.4))
    validate_step(replace(tied, token_id=1), 3, greedy=True)


def test_invalid_rows_after_first_split_are_rejected() -> None:
    left, right = _dominant(2, 10), _dominant(3, 10)
    for invalid, reason in (
        (replace(left, token_id=10, logprob=left.top[1][1]), "Greedy"),
        (replace(left, top=left.top[:-1]), "width"),
        (replace(left, logprob=0, top=((2, 0), *left.top[1:])), "mass"),
    ):
        with pytest.raises(ValueError, match=reason):
            _full_policy().compare_decode((left, left), _decode((right, invalid)), "decode")
        with pytest.raises(ValueError, match=reason):
            _full_policy().compare_decode((right, invalid), _decode((left, left)), "decode")


def test_native_sentinel_labels_and_greedy_positions_are_independent() -> None:
    params = {"max_new_tokens": 1, "temperature": 0.0}
    request = {
        "input_ids": [0, 1, 2],
        "logprob_start_len": 1,
        "return_logprob": True,
        "top_logprobs_num": 2,
        "sampling_params": params,
    }
    top = [[math.log(0.6), 1, None], [math.log(0.3), 0, None]]
    choice = [math.log(0.1), 2, None]
    meta = {
        "prompt_tokens": 3,
        "completion_tokens": 1,
        "cached_tokens": 0,
        "input_token_logprobs": [[None, 1, None], choice],
        "input_top_logprobs": [None, top],
        "output_token_logprobs": [top[0]],
        "output_top_logprobs": [top],
    }
    body = {"meta_info": meta, "output_ids": [1]}
    run = EngineAdapter.parse_native(request, body, vocab_size=3)
    assert run.prefill_steps[0].logprob == pytest.approx(math.log(0.1))
    for rows, reason in (
        ([[None, 0, None], choice], "sentinel"),
        ([[None, 1, None], top[0]], "forced continuation"),
    ):
        shifted = {**body, "meta_info": {**meta, "input_token_logprobs": rows}}
        with pytest.raises(ValueError, match=reason):
            EngineAdapter.parse_native(request, shifted, vocab_size=3)
    sampled = {"meta_info": {**meta, "output_token_logprobs": [choice]}, "output_ids": [2]}
    with pytest.raises(ValueError, match="Greedy"):
        EngineAdapter.parse_native(request, sampled, vocab_size=3)
    params["temperature"] = 0.5
    assert EngineAdapter.parse_native(request, sampled, vocab_size=3).output_ids == (2,)
    with pytest.raises(ValueError, match="Invalid native token"):
        EngineAdapter.parse_native(request, sampled, vocab_size=2)


def test_reference_bytes_bos_history_and_greedy_scores_are_bound() -> None:
    pieces = [b"<bos>", b"A", b"B"]
    ids = [0, 1]
    row = _distribution((1, 0.6), (2, 0.3))
    case = {
        "prompt_ids": ids,
        "prompt_tokens": len(ids),
        "prompt_sha256": token_ids_sha256(ids),
        "decode_output_ids": [1],
        "continuation_ids": [1],
        "prefill_steps": [row.to_dict()],
        "decode_steps": [row.to_dict()],
    }
    ref = {"bos_token_id": 0, "decode_tokens": 1, "prefill_score_tokens": 1, "top_k": 2}
    with pytest.raises(ValueError, match="prescribed text"):
        _validate_case(case, ref, pieces, "B")
    with pytest.raises(ValueError, match="BOS"):
        _validate_case(case, {**ref, "bos_token_id": 1}, pieces, "A")
    with pytest.raises(ValueError, match="shifted"):
        _validate_case({**case, "continuation_ids": [2]}, ref, pieces, "A")
    other = _distribution((2, 0.6), (1, 0.3))
    changed = replace(other, token_id=1, logprob=math.log(0.3)).to_dict()
    with pytest.raises(ValueError, match="Greedy"):
        _validate_case({**case, "decode_steps": [changed]}, ref, pieces, "A")


def test_reference_pin_cannot_be_inferred_from_changed_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "ref.json"
    raw = b'{"model":"v1"}'
    path.write_bytes(raw)
    adapter = _full_policy().adapter
    key = "SGLANG_ACCURACY_REF_SHA256"
    monkeypatch.delenv(key, raising=False)
    with pytest.raises(ValueError, match=key):
        load_reference(str(path), adapter, require_full=True)
    monkeypatch.setenv(key, hashlib.sha256(raw).hexdigest())
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match=key):
        load_reference(str(path), adapter, require_full=True)


def test_peer_label_cannot_override_server_mode_or_model_identity() -> None:
    primary = _full_policy().adapter
    peer = _full_policy().adapter
    primary.info = {
        "model_path": "/a",
        "tokenizer_path": "/a",
        "served_model_name": primary.model,
        "dp_size": 4,
        "batch_cuda_graphs": True,
    }
    peer.info = primary.info.copy()
    with pytest.raises(ValueError, match="graph modes"):
        validate_peer(primary, peer, "eager")
    peer.info["batch_cuda_graphs"] = False
    with pytest.raises(ValueError, match="graph modes"):
        validate_peer(primary, peer, "graph")
    for key, value in (("model_path", "/b"), ("tokenizer_path", "/b"), ("dp_size", 8)):
        peer.info = {**primary.info, "batch_cuda_graphs": False, key: value}
        with pytest.raises(ValueError, match=key):
            validate_peer(primary, peer, "eager")
