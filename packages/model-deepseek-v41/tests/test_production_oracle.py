"""CPU regressions for Q2 history alignment, evidence integrity and rank-sensitive scoring."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from production_oracle import compare
from production_reference import DATA, WIDTH, Case, StepDist, check_cold, load, steps

if TYPE_CHECKING:
    from pathlib import Path


CASE = Case("after-eos", [0, 100], 3, 2)


def _peak(token: int) -> StepDist:
    tail = math.log(0.17 / (WIDTH - 1))
    pairs = ((token, math.log(0.8)), *((i, tail) for i in range(100, 100 + WIDTH - 1)))
    return StepDist(token, math.log(0.8), pairs)


def test_post_eos_split_includes_the_decision_but_excludes_the_changed_history() -> None:
    ref = (_peak(1), _peak(0), _peak(5))
    got = (_peak(1), _peak(3), _peak(4))
    result = compare(CASE, ref, got, cold=True)
    assert result["status"] == "fail"
    assert result["first_divergence"] == 1
    assert [row["position"] for row in result["steps"]] == [2, 3]
    assert result["steps"][1]["candidate_id"] == got[1].token_id
    assert result["steps"][1]["selected_abs"] is None
    assert result["steps"][1]["evidence"]["lower_js"] > math.log(2) / 2
    assert result["actual_ids"] == [1, 3, 4]
    with pytest.raises(ValueError, match="forced continuation mismatch"):
        compare(CASE, ref, got, cold=False)


def test_forced_rank_error_after_eos_fails_with_identical_selected_ids() -> None:
    ref = (_peak(1), _peak(0), _peak(5))
    tail = dict(ref[2].top)[100]
    wrong = replace(_peak(1000), token_id=5, logprob=tail)
    assert compare(CASE, ref, ref, cold=False)["status"] == "pass"
    result = compare(CASE, ref, (*ref[:2], wrong), cold=False)
    assert result["status"] == "fail"
    assert result["first_divergence"] is None
    assert result["legacy_errors"] == []
    assert result["coverage_errors"]
    missed = result["steps"][2]["missing_heads"]
    assert missed["reference"][0]["observed"]
    assert not missed["candidate"][0]["observed"]
    assert missed["reference"][0]["gap_lower"] == pytest.approx(math.log(0.8) - tail)
    assert result["steps"][2]["hard_top1_mismatch"]
    assert result["steps"][2]["ref_top1"] == ref[2].token_id
    assert result["steps"][2]["candidate_top1"] == wrong.top[0][0]


def test_missing_runner_up_fails_even_with_identical_winner_and_shared_tails() -> None:
    def row(runner_up: int) -> StepDist:
        top = (
            (5, math.log(0.5)),
            (runner_up, math.log(0.4)),
            *((i, math.log(0.004)) for i in range(100, 100 + WIDTH - 2)),
        )
        return StepDist(5, math.log(0.5), top)

    ref = (_peak(1), _peak(0), row(6))
    result = compare(CASE, ref, (*ref[:2], row(7)), cold=False)
    assert result["status"] == "fail"
    assert result["legacy_errors"] == []
    assert result["coverage_errors"]
    assert result["steps"][2]["evidence"]["shared_js"] == 0
    assert result["steps"][2]["missing_heads"]["reference"][0]["gap_lower"] == pytest.approx(
        math.log(100)
    )


def test_external_selection_limits_mass_available_to_a_missing_runner_up() -> None:
    def row(winner: float, *runner: tuple[int, float]) -> StepDist:
        top = ((1, math.log(winner)), *runner)
        tail = tuple((i, math.log(0.005)) for i in range(100, 100 + WIDTH - len(top)))
        return StepDist(5, math.log(0.002), top + tail)

    runner_id = 2
    left = (_peak(1), _peak(0), row(0.899, (runner_id, math.log(0.008))))
    right = (*left[:2], row(0.902999))
    for ref, got, side in ((left, right, "reference"), (right, left, "candidate")):
        result = compare(CASE, ref, got, cold=False)
        assert result["legacy_errors"] == []
        assert result["status"] == "fail"
        assert result["steps"][2]["selected_abs"] == 0
        missing = result["steps"][2]["missing_heads"][side]
        assert missing[0]["id"] == runner_id
        assert missing[0]["gap_lower"] > math.log(1000)


def test_nonlisted_forced_token_is_directly_measured_on_both_sides() -> None:
    row = replace(_peak(1000), token_id=5, logprob=-10.0)
    ref = (_peak(1), _peak(0), row)
    result = compare(CASE, ref, (*ref[:2], replace(row, logprob=-50.0)), cold=False)
    assert result["status"] == "fail"
    assert result["legacy_errors"] == []
    assert result["coverage_errors"]
    assert result["steps"][2]["selected_abs"] == pytest.approx(40)
    assert result["steps"][2]["evidence"]["lower_js"] == 0


@pytest.mark.parametrize("listed", [True, False])
def test_top_scores_must_admit_a_normalized_vocabulary(*, listed: bool) -> None:
    def forced(selected: float, alternative: float) -> StepDist:
        top = tuple((i, alternative) for i in range(WIDTH))
        return StepDist(0 if listed else WIDTH, selected, top)

    unit = -math.log(DATA["vocabulary"])
    valid = forced(unit, unit)
    one = replace(CASE, count=1)
    assert steps(one, [valid.token_id], [valid.to_dict()], cold=False) == (valid,)
    impossible = forced(-40, -40) if listed else forced(-50, unit)
    with pytest.raises(ValueError, match="Infeasible residual probability mass"):
        steps(one, [impossible.token_id], [impossible.to_dict()], cold=False)


@pytest.mark.parametrize("error", ["short", "duplicate", "order", "selected", "nonfinite", "id"])
def test_all_scores_are_checked_even_beyond_a_cold_split(error: str) -> None:
    rows = [_peak(i).to_dict() for i in (1, 3, 4)]
    for item in rows:
        item["id"] = item.pop("token_id")
    last = rows[-1]
    if error == "short":
        rows.pop()
    elif error == "duplicate":
        last["top"][-1] = last["top"][0]
    elif error == "order":
        last["top"].reverse()
    elif error == "selected":
        last["logprob"] = -5.0
    elif error == "nonfinite":
        last["top"][-1][1] = math.nan
    else:
        last["top"][-1][0] = 129280
    with pytest.raises(ValueError, match=r"sequence|duplicate|rank|[Ss]elected|selection|outside"):
        steps(CASE, [1, 3, 4], rows, cold=True)


@pytest.mark.parametrize(("key", "value"), [("rank", 1), ("cached", 1), ("prompt_tokens", 3)])
def test_cold_observation_requires_the_same_uncached_execution(key: str, value: int) -> None:
    raw = {**CASE.identity, "prompt_tokens": len(CASE.ids), "cached": 0, key: value}
    with pytest.raises(ValueError, match=key):
        check_cold(CASE, raw)


def test_replay_rejects_changed_files_and_ambiguous_token_keys(tmp_path: Path) -> None:
    path = tmp_path / "scores.json"
    path.write_bytes(b'{"token_id":123,"token_id":124}')
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load(path, "0" * 64)
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        load(path)
