"""Score the six Q2 continuations on forced and independent greedy histories."""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))

from accuracy_metrics import unseen_logprob_upper
from accuracy_suite import (
    DEEPSEEK_CROSS_THRESHOLDS,
    HEAD_LOGPROB_FLOOR,
    EngineAdapter,
    RequestOptions,
    compare_step,
    first_divergence_index,
)
from live_http import ApiClient
from production_reference import (
    CRITERIA,
    DATA,
    MODEL,
    R1_SHA256,
    WIDTH,
    capture,
    check_checkpoint,
    check_cold,
    digest,
    fields,
    fixtures,
    load,
    reference,
    require,
    save,
    steps,
)

if TYPE_CHECKING:
    from accuracy_suite import (
        SequenceRun,
        StepDist,
    )
    from production_reference import (
        Case,
        Json,
    )

MODE = "fixed_history_prefill_and_cold_decode"


def _check_server(info: Json, args: argparse.Namespace) -> None:
    fields(
        info,
        {
            "model_path": DATA["checkpoint"],
            "tokenizer_path": DATA["checkpoint"],
            "served_model_name": MODEL,
            "tp_size": 1,
            "pp_size": 1,
            "ep_size": args.ranks,
            "dp_size": args.ranks,
            "eager": args.mode == "eager",
            "batch_cuda_graphs": args.mode == "graph",
        },
        "native server",
    )


def _cold(case: Case, run: SequenceRun) -> Json:
    return {
        **case.identity,
        "prompt_tokens": run.prompt_tokens,
        "cached": run.cached_tokens,
        "output_ids": list(run.output_ids),
        "rows": [
            {"id": s.token_id, "logprob": s.logprob, "top": s.to_dict()["top"]}
            for s in run.decode_steps
        ],
        "drafted": run.mtp_drafted_tokens,
        "accepted": run.mtp_accepted_tokens,
        "rounds": run.mtp_rounds,
    }


def _observation(
    case: Case, ids: list[int], calls: list[Json], runs: tuple[SequenceRun, ...]
) -> Json:
    forced, cold = runs
    start = len(case.ids)
    return {
        **case.identity,
        "endpoint": calls[0]["endpoint"].removesuffix("/generate"),
        "cached": forced.cached_tokens,
        "prompt_tokens": forced.prompt_tokens,
        "cache_salt": calls[0]["request"]["cache_salt"],
        "forced_ids": ids,
        "predicted_positions": list(range(start, start + case.count)),
        "output_ids": list(forced.output_ids),
        "steps": [s.to_dict() for s in forced.prefill_steps],
        "decode_salt": calls[1]["request"]["cache_salt"],
        "cold_decode": _cold(case, cold),
    }


def _runs(case: Case, ids: list[int], endpoint: str, calls: list[Json]) -> tuple[SequenceRun, ...]:
    results = []
    for call, forced in zip(calls, (True, False), strict=True):
        fields(call, {"endpoint": endpoint + "/generate", "rank": case.rank}, case.name)
        request = call["request"]
        expected = {
            "input_ids": case.ids + ids if forced else case.ids,
            "data_parallel_rank": case.rank,
            "cache_salt": request["cache_salt"],
            "return_logprob": True,
            "top_logprobs_num": WIDTH,
            "sampling_params": {
                "temperature": 0.0,
                "ignore_eos": True,
                "max_new_tokens": 1 if forced else case.count,
            },
        }
        if forced:
            expected["logprob_start_len"] = len(case.ids) - 1
        require(request == expected, f"{case.name}: wrong native request geometry or sampling")
        results.append(
            EngineAdapter.parse_native(request, call["response"], vocab_size=DATA["vocabulary"])
        )
    return tuple(results)


def _live(args: argparse.Namespace, cases: Json, report: Json) -> None:
    check_checkpoint()
    client = ApiClient(args.url, 1200)
    report.update(url=client.base_url, server=client.native_info(), calls={}, observations={})
    _check_server(report["server"], args)
    for name, case in fixtures().items():
        ids = cases[name]["output_ids"]
        engine = EngineAdapter(client, model=MODEL, dp_rank=case.rank)
        engine.vocab_size = DATA["vocabulary"]
        _check_server(engine.info, args)
        engine.observations = report["calls"][name] = []
        forced = engine.score_prefill(
            case.ids + ids, len(case.ids), RequestOptions(top_k=WIDTH, cache_salt=uuid4().hex)
        )
        cold = engine.decode_greedy(
            case.ids, case.count, RequestOptions(top_k=WIDTH, cache_salt=uuid4().hex)
        )
        report["observations"][name] = _observation(case, ids, engine.observations, (forced, cold))


def _replay(args: argparse.Namespace, report: Json) -> None:
    raw = load(args.replay, args.replay_sha256)
    fields(raw, {"mode": MODE, "reference_sha256": report["reference_sha256"]}, "replay")
    require("error" not in raw, "Replay contains an execution error")
    report.update(
        url=raw["url"],
        server=raw["server"],
        observations=raw["observations"],
        replay_sha256=args.replay_sha256,
        replay=str(args.replay),
    )
    if "schema" in raw:
        fields(raw, {"schema": 2}, "replay")
        report["calls"] = raw["calls"]
    else:
        require(report["reference_sha256"] == R1_SHA256, "Legacy replay requires original R1")
        require("calls" not in raw, "Native calls require schema 2")
        report["legacy_compact_replay"] = True
    _check_server(report["server"], args)


def _legacy_step(index: int, ref: StepDist, got: StepDist) -> Json:
    left, right = dict(ref.top), dict(got.top)
    shared = left.keys() & right.keys()
    diffs = sorted(((abs(left[k] - right[k]), k) for k in shared), reverse=True)
    peak, worst = diffs[0] if diffs else (None, None)
    mean = sum(x for x, _ in diffs) / len(diffs) if diffs else None
    errors = []
    if len(diffs) < CRITERIA["min_overlap"]:
        errors.append(f"step {index}: top alternatives overlap {len(diffs)}")
    if diffs and (peak > CRITERIA["peak"] or mean > CRITERIA["mae"]):
        errors.append(f"step {index}: peak {peak:.5f}, mean {mean:.5f}, worst token {worst}")
    if ref.token_id != got.token_id:
        errors.append(f"step {index}: expected token {ref.token_id}, actual {got.token_id}")
    return {
        "step": index,
        "overlap": len(diffs),
        "max_abs": peak,
        "mean_abs": mean,
        "max_abs_token": worst,
        "errors": errors,
    }


def _missing_heads(leader: StepDist, other: StepDist) -> list[Json]:
    visible = dict(other.top)
    cap = None
    missing = []
    for rank, (token, score) in enumerate(leader.top, 1):
        if rank > 1 and score < HEAD_LOGPROB_FLOOR:
            break
        if token in visible:
            continue
        known = token == other.token_id
        if known:
            upper = other.logprob
        else:
            if cap is None:
                cap = unseen_logprob_upper(other, visible)
            upper = cap
        missing.append(
            {
                "rank": rank,
                "id": token,
                "logprob": score,
                "observed": known,
                "other_logprob_upper": upper,
                "gap_lower": abs(score - upper) if known else max(0.0, score - upper),
            }
        )
    return missing


def _coverage(index: int, left: StepDist, right: StepDist) -> Json:
    missing = {
        "reference": _missing_heads(left, right),
        "candidate": _missing_heads(right, left),
    }
    errors = [
        f"step {index}: {side} rank {bound['rank']} token {bound['id']} missing "
        f"in opposite top-{WIDTH}, absolute gap at least {bound['gap_lower']:.5f}"
        for side, bounds in missing.items()
        for bound in bounds
        if bound["gap_lower"] > CRITERIA["peak"]
    ]
    delta = None
    if left.token_id == right.token_id:
        delta = abs(left.logprob - right.logprob)
        if delta > CRITERIA["peak"]:
            errors.append(f"step {index}: selected token {left.token_id} gap {delta:.5f}")
    return {"missing_heads": missing, "selected_abs": delta, "coverage_errors": errors}


def compare(
    case: Case, ref: tuple[StepDist, ...], got: tuple[StepDist, ...], *, cold: bool
) -> Json:
    require(len(ref) == len(got) == case.count > 0, f"{case.name}: incomplete comparison")
    expected = tuple(s.token_id for s in ref)
    actual = tuple(s.token_id for s in got)
    split = first_divergence_index(expected, actual)
    require(cold or split is None, f"{case.name}: forced continuation mismatch")
    count = case.count if split is None else split + 1
    history = case.ids.copy()
    rows, legacy, coverage = [], [], []
    for index in range(count):
        left, right = ref[index], got[index]
        row = _legacy_step(index, left, right)
        row.update(_coverage(index, left, right))
        legacy.extend(row["errors"])
        coverage.extend(row["coverage_errors"])
        dist = compare_step(
            left, right, position=len(history), tie_margin=DEEPSEEK_CROSS_THRESHOLDS.tie_margin
        )
        row.update(
            position=len(history),
            history_sha256_le_u32=digest(history),
            selected_id=left.token_id,
            candidate_id=right.token_id,
            ref_top1=dist.ref_top1,
            candidate_top1=dist.cand_top1,
            hard_top1_mismatch=dist.hard_top1_mismatch,
            concentrated=dist.concentrated,
            evidence=asdict(dist.evidence),
        )
        rows.append(row)
        history.append(left.token_id)
    return {
        "expected_ids": list(expected),
        "actual_ids": list(actual),
        "criteria": CRITERIA,
        "first_divergence": split,
        "steps": rows,
        "legacy_errors": legacy,
        "coverage_errors": coverage,
        "errors": legacy + coverage,
        "status": "fail" if legacy or coverage else "pass",
    }


def _validate_observation(case: Case, ref: Json, obs: Json, endpoint: str) -> None:
    ids = ref["output_ids"]
    fields(ref, {**case.identity, "prompt_ids": case.ids}, case.name)
    start = len(case.ids)
    fields(
        obs,
        {
            **case.identity,
            "endpoint": endpoint,
            "cached": 0,
            "prompt_tokens": start + case.count,
            "forced_ids": ids,
            "predicted_positions": list(range(start, start + case.count)),
        },
        case.name,
    )
    cold = obs["cold_decode"]
    drafted, accepted, rounds = (cold[k] for k in ("drafted", "accepted", "rounds"))
    require(
        all(type(i) is int and i >= 0 for i in (drafted, accepted, rounds))
        and accepted <= min(drafted, case.count)
        and rounds <= case.count,
        f"{case.name}: inconsistent cold decoding counters",
    )
    (token,) = obs["output_ids"]
    require(type(token) is int and 0 <= token < DATA["vocabulary"], f"{case.name}: probe token")


def evaluate(cases: Json, report: Json) -> None:
    corpus = fixtures()
    require(cases.keys() == report["observations"].keys() == corpus.keys(), "Incomplete Q2 corpus")
    if "calls" in report:
        require(report["calls"].keys() == corpus.keys(), "Incomplete native calls")
    gateway = ApiClient(report["url"], 1200)
    comparisons = report["comparisons"] = {}
    salts = set()
    for name, case in corpus.items():
        ref, obs = cases[name], report["observations"][name]
        endpoint = gateway.backend(case.rank, report["server"]["dp_size"]).base_url
        _validate_observation(case, ref, obs, endpoint)
        cold = obs["cold_decode"]
        require(
            cold["drafted"] == cold["rounds"] * report["server"]["mtp_steps"],
            f"{name}: inconsistent draft count",
        )
        for key in ("cache_salt", "decode_salt"):
            salt = obs[key]
            require(isinstance(salt, str) and salt and salt not in salts, f"{name}: cache salt")
            salts.add(salt)
        ids = ref["output_ids"]
        if "calls" in report:
            calls = report["calls"][name]
            runs = _runs(case, ids, endpoint, calls)
            require(obs == _observation(case, ids, calls, runs), f"{name}: raw response mismatch")
        comparisons[name] = compare(
            case,
            steps(case, ids, ref["prefill_steps"], cold=False),
            steps(case, ids, obs["steps"], cold=False),
            cold=False,
        )
        comparisons[name + "-cold-decode"] = compare(
            case,
            steps(case, ids, ref["decode_rows"], cold=True),
            check_cold(case, obs["cold_decode"]),
            cold=True,
        )
    report["evidence_scope"] = "raw_calls" if "calls" in report else "compact_diagnostic_only"
    report["status"] = "fail"
    if all(c["status"] == "pass" for c in comparisons.values()):
        report["status"] = "pass" if "calls" in report else "unverified"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--url", help="Native loopback DEP gateway")
    source.add_argument("--replay", type=Path, help="Sealed native heldout JSON")
    source.add_argument("--capture", help="Direct pinned vLLM target-only endpoint")
    parser.add_argument(
        "--launch", type=Path, help="vLLM command, rank_uuids and identity.vllm_revision"
    )
    parser.add_argument(
        "--source", required=True, type=Path, help="Raw reference JSON, new for capture"
    )
    parser.add_argument("--out", required=True, type=Path, help="Exclusive output JSON")
    parser.add_argument("--wire", type=Path, help="Audit original R1 compressed HTTP directory")
    parser.add_argument("--reference", type=Path, help="Frozen heldout_top20.json")
    parser.add_argument(
        "--reference-sha256", default=R1_SHA256, help="Pinned digest, defaults to R1"
    )
    parser.add_argument("--replay-sha256", help="Archived native digest from the evidence manifest")
    parser.add_argument("--mode", choices=("graph", "eager"))
    parser.add_argument("--ranks", type=int, choices=(4, 8))
    args = parser.parse_args()
    if args.capture:
        if not args.launch or args.source == args.out or args.source.exists():
            parser.error("--capture requires --launch and a distinct new --source")
        if args.reference or args.wire or args.ranks or args.mode or args.replay_sha256:
            parser.error("Unexpected scoring arguments during reference capture")
    else:
        if not (args.reference and args.reference_sha256 and args.ranks and args.mode):
            parser.error("Scoring requires --reference, --ranks and --mode with pinned reference")
        if args.launch or bool(args.replay) != bool(args.replay_sha256):
            parser.error("Use --launch only for capture and --replay-sha256 exactly with --replay")
    if args.out.exists():
        parser.error("--out must not exist")
    return args


def main() -> int:
    args = arguments()
    if args.capture:
        capture(args.capture, args.launch, args.source, args.out)
        return 0
    report = {
        "status": "fail",
        "mode": MODE,
        "source": str(args.source),
        "reference": str(args.reference),
        "observer_sha256": {
            module: sha256(Path(sys.modules[module].__file__).read_bytes()).hexdigest()
            for module in (
                __name__,
                "production_reference",
                "accuracy_suite",
                "accuracy_metrics",
                "live_http",
            )
        },
    }
    try:
        cases, identity = reference(args)
        report.update(identity)
        if args.replay:
            _replay(args, report)
        else:
            _live(args, cases, report)
        if "calls" in report:
            report["schema"] = 2
        evaluate(cases, report)
    except (KeyError, IndexError, TypeError, ValueError, OSError, RuntimeError) as error:
        report["error"] = repr(error)
        raise
    finally:
        pin = save(args.out, report)
    for name, result in report["comparisons"].items():
        print(name, result["status"], "matched rows", len(result["steps"]), result["errors"][:1])
    print(report["status"], pin, args.out)
    return int(report["status"] != "pass")


if __name__ == "__main__":
    sys.exit(main())
