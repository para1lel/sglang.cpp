"""Probability evidence from top-k scores with an unobserved vocabulary tail."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from accuracy_suite import StepDist

FP32_EPSILON = 2.0**-23


@dataclass(frozen=True)
class WinnerGap:
    logprob_gap: float | None
    mass_regret_lower: float


@dataclass(frozen=True)
class HeadGap:
    position: int
    token_id: int
    abs_diff_lower: float
    selected: bool


def unseen_logprob_upper(other: StepDist, visible: dict[int, float]) -> float:
    outside = other.token_id not in visible
    unseen = 1.0 - math.fsum(math.exp(lp) for lp in visible.values())
    if outside:
        unseen -= math.exp(other.logprob)
    slack = (len(visible) + outside) * FP32_EPSILON
    return min(other.top[-1][1], math.log(max(0.0, unseen) + slack))


def _head_direction(
    step: StepDist, other: StepDist, opposing: dict[int, float], floor: float
) -> tuple[float, int]:
    bound = None
    best = (0.0, step.top[0][0])
    for token, lp in step.top:
        if lp < floor and token != step.top[0][0]:
            break
        if token == other.token_id:
            gap = abs(lp - other.logprob)
        elif token in opposing:
            gap = abs(lp - opposing[token])
        else:
            if bound is None:
                bound = unseen_logprob_upper(other, opposing)
            gap = max(0.0, lp - bound)
        best = max(best, (gap, token))
    return best


def head_gap(
    ref: StepDist,
    cand: StepDist,
    maps: tuple[dict[int, float], dict[int, float]],
    floor: float,
    position: int,
) -> HeadGap:
    gap, token = max(
        _head_direction(ref, cand, maps[1], floor), _head_direction(cand, ref, maps[0], floor)
    )
    if ref.token_id == cand.token_id and abs(ref.logprob - cand.logprob) > gap:
        return HeadGap(position, ref.token_id, abs(ref.logprob - cand.logprob), selected=True)
    return HeadGap(position, token, gap, selected=False)


@dataclass(frozen=True)
class DistributionEvidence:
    reference_remainder: float
    candidate_remainder: float
    shared_js: float
    lower_js: float
    upper_js: float
    shared_kl: float | None
    reference_winner: WinnerGap
    candidate_winner: WinnerGap


def _valid_logprob(value: float) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and value <= 0.0


def checked_scores(
    top: tuple[tuple[int, float], ...], token_id: int, logprob: float
) -> dict[int, float]:
    scores = dict(top)
    if not scores or len(scores) != len(top):
        raise ValueError("Missing or duplicate top token IDs")
    if type(token_id) is not int or token_id < 0 or not _valid_logprob(logprob):
        raise ValueError("Invalid selected token ID or logprob")
    previous = 0.0
    for tid, lp in top:
        if type(tid) is not int or tid < 0 or not _valid_logprob(lp) or lp > previous:
            raise ValueError("Expected ranked, finite, nonpositive top logprobs with valid IDs")
        previous = lp
    if token_id in scores:
        if scores[token_id] != logprob:
            raise ValueError("Selected token disagrees with ranked scores")
    elif logprob > top[-1][1]:
        raise ValueError("Selected token above cutoff missing from top scores")
    elif math.fsum(math.exp(lp) for lp in scores.values()) + math.exp(logprob) > (
        1.0 + (len(top) + 1) * FP32_EPSILON
    ):
        raise ValueError("Invalid probability mass including selected token")
    return scores


def validate_mass(scores: dict[int, float]) -> dict[int, float]:
    values = {tid: math.exp(lp) for tid, lp in scores.items()}
    mass = math.fsum(values.values())
    if not mass or mass > 1.0 + len(values) * FP32_EPSILON:
        raise ValueError(f"Invalid top probability mass {mass}")
    if mass > 1.0:
        for tid in values:
            values[tid] /= mass
    return values


def validate_step(step: StepDist, vocab_size: int | None, *, greedy: bool) -> None:
    scores = checked_scores(step.top, step.token_id, step.logprob)
    if greedy and (step.token_id not in scores or step.logprob != step.top[0][1]):
        raise ValueError("Greedy token logprob differs from the top score")
    values = validate_mass(scores)
    if vocab_size is None:
        return
    if step.token_id >= vocab_size or max(values) >= vocab_size:
        raise ValueError("Token outside the pinned vocabulary")
    ceiling = next(reversed(values.values()))
    if step.token_id not in values:
        values[step.token_id] = math.exp(step.logprob)
    remaining = 1.0 - math.fsum(values.values())
    if remaining > (vocab_size - len(values)) * ceiling + len(values) * FP32_EPSILON:
        raise ValueError("Infeasible residual probability mass for the pinned vocabulary")


def validate_history(
    rows: tuple[StepDist, ...],
    ids: tuple[int, ...],
    vocab_size: int | None = None,
    width: int | None = None,
) -> None:
    if not ids or tuple(step.token_id for step in rows) != ids:
        raise ValueError("Decode scores have a different token history")
    for step in rows:
        if width is not None and len(step.top) != width:
            raise ValueError("Unexpected decode row width")
        validate_step(step, vocab_size, greedy=True)


def _js_bin(p: float, q: float) -> float:
    if p == q:
        return 0.0
    total = p + q
    left = p * math.log(2 * p / total) if p else 0.0
    right = q * math.log(2 * q / total) if q else 0.0
    return max(0.0, (left + right) * 0.5)


def _winner_gap(scores: dict[int, float], probs: dict[int, float], rival: int) -> WinnerGap:
    winner = next(iter(scores))
    if rival in scores:
        return WinnerGap(scores[winner] - scores[rival], probs[winner] - probs[rival])
    tail = max(0.0, 1.0 - math.fsum(probs.values()))
    return WinnerGap(None, probs[winner] - min(tail, next(reversed(probs.values()))))


def _missing_js(side: dict[int, float], other: dict[int, float]) -> float:
    """Bound one-sided IDs both separately and as a group using the opposing kth score."""
    tail = max(0.0, 1.0 - math.fsum(other.values()))
    cap = min(tail, next(reversed(other.values())))
    missing = [v for tid, v in side.items() if tid not in other]
    mass = math.fsum(missing)
    group = _js_bin(mass, min(mass, tail, len(missing) * cap))
    individual = math.fsum(_js_bin(v, cap) for v in missing if v > cap)
    return max(individual, group)


def distribution_evidence(
    reference: dict[int, float], candidate: dict[int, float], shared: list[int]
) -> DistributionEvidence:
    """Keep each shared ID and one residual bucket. Bound the cost of splitting that bucket."""
    ref, cand = validate_mass(reference), validate_mass(candidate)
    p = max(0.0, 1.0 - math.fsum(ref[i] for i in shared))
    q = max(0.0, 1.0 - math.fsum(cand[i] for i in shared))
    common = math.fsum(_js_bin(ref[i], cand[i]) for i in shared)
    observed = common + _js_bin(p, q)
    if len(ref) == len(cand) == len(shared):
        lower = observed
    else:
        lower = max(observed, common + _missing_js(ref, cand) + _missing_js(cand, ref))
    upper = common + 0.5 * (p + q) * math.log(2.0)
    pairs = [(ref[i], cand[i]) for i in shared]
    pairs.append((p, q))
    kl = None
    if all(y or not x for x, y in pairs):
        kl = max(0.0, math.fsum(x * (math.log(x) - math.log(y)) for x, y in pairs if x))
    return DistributionEvidence(
        p,
        q,
        observed,
        lower,
        upper,
        kl,
        _winner_gap(reference, ref, next(iter(candidate))),
        _winner_gap(candidate, cand, next(iter(reference))),
    )
