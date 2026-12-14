"""Score finalized AgentX profiling requests from the pinned harness exports."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator

Row = dict[str, Any]
DEEPSEEK_CHIPS = 4
DEEPSEEK_CHIP_COUNTS = (2, 4, 8)
ALLOWED_CHIP_COUNTS = (1, *DEEPSEEK_CHIP_COUNTS)
DEEPSEEK_PROFILE_SECONDS = 3_600
DEEPSEEK_SCREEN_SECONDS = 1_200
DEEPSEEK_CONCURRENCY = 256
ALLOWED_CONCURRENCIES = (1, 4, 8, 16, 24, 48, 64, 96, 128, 192, 256, 512)
DEEPSEEK_DRAIN_SECONDS = 30
DEEPSEEK_CONTEXT = 1_048_576
DEEPSEEK_TRACE_ENTRIES = 393
MIN_DURATION_COVERAGE = 0.95
MAX_FAILURE_FRACTION = 0.10
DEEPSEEK_TRACE = "semianalysis_cc_traces_weka_062126"


@dataclass(frozen=True)
class DeepseekPolicy:
    concurrency: int = DEEPSEEK_CONCURRENCY
    screen: bool = False
    diagnostic_seconds: int | None = None


def records(path: Path) -> Iterator[Row]:
    with path.open(encoding="utf-8") as stream:
        lines = enumerate(stream, 1)
        number = 0
        try:
            for number, line in lines:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise TypeError(f"Expected a JSON object at {path}:{number}")
                yield row
        except ValueError as error:
            raise ValueError(f"Invalid JSON at {path}:{number}") from error


def profiling_rows(path: Path, seen: set[str]) -> Iterator[tuple[str, Row]]:
    for row in records(path):
        metadata = row["metadata"]
        if metadata["benchmark_phase"] != "profiling":
            continue
        request_id = metadata["x_request_id"]
        if not request_id or request_id in seen:
            raise ValueError(f"Missing or duplicate profiling request ID in {path}")
        seen.add(request_id)
        yield request_id, row


def terminal_data(row: Row) -> Iterator[str]:
    for response in reversed(row.get("responses") or []):
        data = "\n".join(
            packet["value"]
            for packet in response.get("packets", [])
            if packet["name"] == "data" and packet.get("value")
        )
        if data:
            yield data


def final_usage(raw: Row, profile: Row | None) -> tuple[str | None, Row | None]:
    metadata = raw["metadata"]
    if metadata.get("context_overflow_skip"):
        return "overflow_skip", None
    if metadata.get("was_cancelled"):
        return "cancelled", None
    status = nonnegative_int(raw.get("status"))
    if (
        raw.get("error")
        or (profile and profile.get("error"))
        or status is None
        or not HTTPStatus.OK <= status < HTTPStatus.MULTIPLE_CHOICES
    ):
        return "request_or_transport_error", None
    return stream_usage(raw)


def stream_usage(raw: Row) -> tuple[str | None, Row | None]:
    events = terminal_data(raw)
    if next(events, None) != "[DONE]":
        return "missing_done", None
    try:
        frame = json.loads(next(events, ""))
        if not isinstance(frame, dict) or frame.get("error"):
            return "missing_finish_choice", None
        usage = {}
        if frame.get("choices") == []:
            usage = frame.get("usage") or {}
            frame = json.loads(next(events, ""))
        choices = (
            frame.get("choices") if isinstance(frame, dict) and not frame.get("error") else None
        )
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            return "missing_finish_choice", None
        reason = choices[0].get("finish_reason")
        if not isinstance(reason, str) or not reason or reason in {"error", "abort", "cancelled"}:
            return "missing_finish_choice", None
    except json.JSONDecodeError:
        return "malformed_terminal_event", None
    return None, usage if isinstance(usage, dict) else {}


def nonnegative_int(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def trace_blocks(path: Path) -> dict[tuple[str, int], tuple[int, int] | None]:
    manifest = json.loads(path.read_bytes())
    turns = {}
    for conversation in json.loads(manifest["dataset_metadata_json"])["conversations"]:
        for index, turn in enumerate(conversation["turns"]):
            key = conversation["conversation_id"], index
            if key in turns:
                raise ValueError(f"Duplicate manifest turn {key!r}")
            hit = turn.get("theoretical_prefix_cache_hit_blocks")
            total = nonnegative_int(turn.get("theoretical_prefix_cache_total_blocks"))
            turns[key] = (
                (max(0, min(hit, total)), total) if type(hit) is int and total is not None else None
            )
    return turns


def metric(profile: Row, name: str) -> float | None:
    return profile.get("metrics", {}).get(name, {}).get("value")


def collect_usage(
    usage: Row,
    profile: Row | None,
    coverage: Counter[str],
    totals: Counter[str],
    ratios: list[float],
) -> None:
    prompt = nonnegative_int(usage.get("prompt_tokens"))
    completion = nonnegative_int(usage.get("completion_tokens"))
    if prompt is None or completion is None:
        return
    coverage["final_token_usage"] += 1
    totals["input_tokens"] += prompt
    totals["output_tokens"] += completion
    details = usage.get("prompt_tokens_details")
    cached = nonnegative_int(details.get("cached_tokens")) if isinstance(details, dict) else None
    if cached is not None and cached <= prompt:
        coverage["final_cache_usage"] += 1
        totals["cached_input_tokens"] += cached
    if profile is None:
        return
    if (
        metric(profile, "input_sequence_length") != prompt
        or metric(profile, "output_sequence_length") != completion
    ):
        coverage["profile_token_count_mismatches"] += 1
        return
    if not completion:
        coverage["zero_output_tokens"] += 1
        return
    latency_ms = metric(profile, "request_latency")
    if type(latency_ms) in (float, int) and math.isfinite(latency_ms) and latency_ms > 0:
        ratios.append(latency_ms / 1_000 / completion)
    else:
        coverage["missing_positive_latency"] += 1


def reciprocal_p90(ratios: list[float]) -> float:
    ratios.sort()
    index = (len(ratios) - 1) * 0.90
    lower, upper = math.floor(index), math.ceil(index)
    return 1 / (ratios[lower] + (index - lower) * (ratios[upper] - ratios[lower]))


def harness_coverage(
    aggregate: Row,
    exported_non_skip_rows: int,
    finalized: int,
    trace: tuple[int, int] | None,
) -> tuple[dict[str, float], list[str]]:
    counts = {
        name: aggregate.get(name, {}).get("avg", 0)
        for name in ("request_count", "error_request_count", "skipped_context_overflow_count")
    }
    issues = []
    if exported_non_skip_rows + counts["skipped_context_overflow_count"] != sum(counts.values()):
        issues.append("Profiling raw rows plus overflow skips differ from harness accounting")
    if finalized != counts["request_count"]:
        issues.append("Finalized profiling streams differ from the harness valid request count")
    elif trace and trace[1]:
        theoretical = aggregate.get("theoretical_prefix_cache_hit") or {}
        if (theoretical.get("sum"), theoretical.get("count")) != trace:
            issues.append("Trace blocks differ from the harness theoretical cache aggregate")
    return counts, issues


def request_coverage(
    aggregate: Row,
    unmatched: int,
    coverage: Counter[str],
    chip_seconds: float | None,
    *,
    allow_harness_invalid: bool = False,
) -> list[str]:
    finalized = coverage["finalized"]
    issues = []
    if unmatched:
        issues.append("Some profiling metric rows have no raw SSE row")
    if coverage["profile"] != finalized:
        issues.append("Some finalized streams have no per-request metric row")
    if coverage["profile_token_count_mismatches"] or coverage["missing_positive_latency"]:
        issues.append(
            "Some finalized streams lack matching token counts or positive request latency"
        )
    required = ("final_token_usage", "final_cache_usage", "trace_blocks")
    if not chip_seconds or any(coverage[name] != finalized for name in required):
        issues.append("Some required usage, trace blocks or timestamps are unavailable")
    submission_valid = aggregate.get("metadata", {}).get("submission_valid")
    if aggregate.get("was_cancelled") or (not allow_harness_invalid and submission_valid is False):
        issues.append("The harness marked this run cancelled or an invalid submission")
    return issues


def duration_coverage(metadata: Row, issues: list[str], profile_seconds: int) -> Row:
    phases = metadata.get("metric_duration_coverage") or []
    profiling = [phase for phase in phases if phase.get("phase_name") == "profiling"]
    if len(profiling) != 1 or profiling[0].get("expected_duration_seconds") != profile_seconds:
        issues.append(f"Expected one {profile_seconds}-second profiling duration coverage record")
        return {}
    phase = profiling[0]
    for name in ("ttft_ratio", "inter_token_latency_ratio"):
        ratio = phase.get(name)
        if type(ratio) not in (float, int) or not MIN_DURATION_COVERAGE <= ratio <= 1:
            issues.append(f"Profiling {name} must cover at least 95% of the configured window")
    return phase


def deepseek_workload(
    aggregate: Row,
    metadata: Row,
    issues: list[str],
    concurrency: int,
) -> float | None:
    provenance = metadata.get("dataset") or {}
    config = aggregate.get("input_config") or {}
    datasets = config.get("datasets") or []
    phases = [phase for phase in config.get("phases", []) if phase.get("kind") == "profiling"]
    if (
        metadata.get("scenario") != "agentx"
        or provenance.get("loader") != DEEPSEEK_TRACE
        or provenance.get("num_dataset_entries") != DEEPSEEK_TRACE_ENTRIES
        or len(datasets) != 1
        or datasets[0].get("max_context_length") != DEEPSEEK_CONTEXT
    ):
        issues.append("Expected all 393 entries of the full AgentX June 21 WEKA replay at 1M")
    if (
        len(phases) != 1
        or phases[0].get("concurrency") != concurrency
        or phases[0].get("grace_period") != DEEPSEEK_DRAIN_SECONDS
    ):
        issues.append(f"Expected profiling concurrency {concurrency} and a 30-second grace period")
    return phases[0].get("duration") if len(phases) == 1 else None


def check_deepseek_duration(
    configured_duration: float | None,
    policy: DeepseekPolicy,
    issues: list[str],
) -> int:
    if policy.diagnostic_seconds is not None:
        if configured_duration != policy.diagnostic_seconds:
            issues.append(
                f"Expected a configured profiling duration of {policy.diagnostic_seconds} seconds"
            )
        return policy.diagnostic_seconds
    if policy.screen:
        if configured_duration != DEEPSEEK_SCREEN_SECONDS:
            issues.append("Expected a configured profiling duration of 1200 seconds for the screen")
        return DEEPSEEK_SCREEN_SECONDS
    if configured_duration == DEEPSEEK_SCREEN_SECONDS:
        issues.append("The 1200-second screen is ineligible for formal scoring")
    elif configured_duration != DEEPSEEK_PROFILE_SECONDS:
        issues.append("Expected a configured profiling duration of 3600 seconds for formal scoring")
    return DEEPSEEK_PROFILE_SECONDS


def deepseek_coverage(
    aggregate: Row,
    counts: dict[str, float],
    issues: list[str],
    *,
    has_denominators: bool,
    policy: DeepseekPolicy,
) -> tuple[Row, Row]:
    metadata = aggregate.get("metadata") or {}
    if policy.diagnostic_seconds is None and metadata.get("submission_valid") is not True:
        issues.append("A valid AgentX submission verdict is required")
    configured_duration = deepseek_workload(aggregate, metadata, issues, policy.concurrency)
    profile_seconds = check_deepseek_duration(configured_duration, policy, issues)
    completed = aggregate.get("completed_request_count", {}).get("avg")
    if not completed:
        completed = counts["request_count"] + counts["error_request_count"]
    failures = counts["error_request_count"] / completed if completed > 0 else None
    if failures is None or failures > MAX_FAILURE_FRACTION:
        issues.append("Profiling failure fraction must be at most 10% of completed attempts")
    timings = {
        "p90_ttft_ms": aggregate.get("time_to_first_token", {}).get("p90"),
        "p90_itl_ms": aggregate.get("inter_token_latency", {}).get("p90"),
    }
    if any(
        type(value) not in (int, float) or not math.isfinite(value) or value < 0
        for value in timings.values()
    ):
        issues.append("The harness is missing profiling p90 TTFT or ITL")
    phase = duration_coverage(metadata, issues, profile_seconds)
    if not has_denominators:
        issues.append("Required cache hit or interactivity metrics have no denominator")
    coverage = {
        "configured_concurrency": policy.concurrency,
        "submission_valid": metadata.get("submission_valid"),
        "submission_invalid_reasons": metadata.get("submission_invalid_reasons", []),
        "failure_fraction": failures,
        "metric_duration_coverage": phase,
    }
    if policy.diagnostic_seconds is not None:
        coverage.update(
            run_mode=f"deepseek-v41-diagnostic-{policy.diagnostic_seconds}s",
            harness_submission_valid=coverage["submission_valid"],
            harness_submission_invalid_reasons=coverage["submission_invalid_reasons"],
            submission_valid=False,
            submission_invalid_reasons=["diagnostic_run"],
        )
    elif policy.screen or configured_duration == DEEPSEEK_SCREEN_SECONDS:
        coverage.update(
            run_mode="deepseek-v41-screen",
            harness_submission_valid=coverage["submission_valid"],
            harness_submission_invalid_reasons=coverage["submission_invalid_reasons"],
            submission_valid=False,
            submission_invalid_reasons=["diagnostic_screen"],
        )
    return timings, coverage


@dataclass
class ProfilingSamples:
    excluded: Counter[str]
    coverage: Counter[str]
    totals: Counter[str]
    ratios: list[float]
    raw_ids: set[str]
    first: int | None = None
    last: int | None = None


def collect_profiling_samples(
    paths: list[Path],
    profiles: dict[str, Row],
    trace: dict[tuple[str, int], tuple[int, int] | None],
) -> ProfilingSamples:
    samples = ProfilingSamples(Counter(), Counter(), Counter(), [], set())
    for path in paths:
        for request_id, raw in profiling_rows(path, samples.raw_ids):
            metadata = raw["metadata"]
            profile = profiles.pop(request_id, None)
            if profile is not None and profile["metadata"] != metadata:
                raise ValueError(f"Raw and profile metadata differ for request {request_id}")
            problem, usage = final_usage(raw, profile)
            if problem:
                samples.excluded[problem] += 1
                continue
            samples.coverage["finalized"] += 1
            samples.coverage["profile"] += profile is not None
            start = nonnegative_int(metadata.get("request_start_ns"))
            end = nonnegative_int(metadata.get("request_end_ns"))
            if start is not None and end is not None and 0 < start <= end:
                samples.first = start if samples.first is None else min(samples.first, start)
                samples.last = end if samples.last is None else max(samples.last, end)
                samples.coverage["timestamps"] += 1
            blocks = trace.get((metadata.get("conversation_id"), metadata.get("turn_index")))
            if blocks is not None:
                samples.totals["hit_blocks"] += blocks[0]
                samples.totals["total_blocks"] += blocks[1]
                samples.coverage["trace_blocks"] += 1
            collect_usage(usage, profile, samples.coverage, samples.totals, samples.ratios)
    return samples


def is_deepseek_run(aggregate: Row, chips: int, policy: DeepseekPolicy) -> bool:
    loader = (aggregate.get("metadata") or {}).get("dataset", {}).get("loader")
    return (
        loader == DEEPSEEK_TRACE
        or chips in (4, 8)
        or policy.screen
        or policy.diagnostic_seconds is not None
    )


def score(
    run: Path,
    manifest: Path,
    chips: int,
    *,
    policy: DeepseekPolicy | None = None,
) -> Row:
    active_policy = policy or DeepseekPolicy()
    merged = run / "profile_export_raw.jsonl"
    shards = run / "raw_records"
    paths = [merged] if merged.is_file() else sorted(shards.glob("raw_records_*.jsonl"))
    if not paths:
        raise ValueError(f"No raw SSE exports in {run}")
    aggregate = json.loads((run / "profile_export_aiperf.json").read_bytes())
    profiles = dict(profiling_rows(run / "profile_export.jsonl", set()))
    samples = collect_profiling_samples(paths, profiles, trace_blocks(manifest))
    finalized = samples.coverage["finalized"]
    if not finalized:
        raise ValueError(f"No finalized profiling SSE streams in {run}: {dict(samples.excluded)}")
    seconds = (
        (samples.last - samples.first) / 1e9
        if samples.coverage["timestamps"] == finalized
        and samples.first is not None
        and samples.last is not None
        else None
    )
    chip_seconds = seconds * chips if seconds else None
    trace_total = (samples.totals["hit_blocks"], samples.totals["total_blocks"])
    counts, issues = harness_coverage(
        aggregate,
        len(samples.raw_ids) - samples.excluded["overflow_skip"],
        finalized,
        trace_total if samples.coverage["trace_blocks"] == finalized else None,
    )
    issues.extend(
        request_coverage(
            aggregate,
            len(profiles),
            samples.coverage,
            chip_seconds,
            allow_harness_invalid=active_policy.diagnostic_seconds is not None,
        )
    )
    token_seconds = chip_seconds if samples.coverage["final_token_usage"] == finalized else None
    cached = samples.totals["cached_input_tokens"]
    inputs, outputs = samples.totals["input_tokens"], samples.totals["output_tokens"]
    hits, blocks = trace_total
    timing_metrics, deepseek = {}, {}
    if is_deepseek_run(aggregate, chips, active_policy):
        timing_metrics, deepseek = deepseek_coverage(
            aggregate,
            counts,
            issues,
            has_denominators=bool(inputs and blocks and samples.ratios),
            policy=active_policy,
        )
    return {
        "metrics": {
            **timing_metrics,
            "p90_e2e_normalized_interactivity_output_tokens_per_s_per_user": (
                reciprocal_p90(samples.ratios) if samples.ratios else None
            ),
            "input_tokens_per_s_per_chip": inputs / token_seconds if token_seconds else None,
            "output_tokens_per_s_per_chip": outputs / token_seconds if token_seconds else None,
            "actual_kv_hit_pct": (
                100 * cached / inputs
                if samples.coverage["final_cache_usage"] == finalized and inputs
                else None
            ),
            "theoretical_kv_hit_pct": (
                100 * hits / blocks
                if samples.coverage["trace_blocks"] == finalized and blocks
                else None
            ),
        },
        "observation": {
            "first_start_ns": samples.first,
            "last_response_end_ns": samples.last,
            "seconds": seconds,
            "physical_chips": chips,
            "e2e_sample_count": len(samples.ratios),
            **samples.totals,
        },
        "coverage": {
            "raw_profiling_rows": len(samples.raw_ids),
            "excluded": dict(samples.excluded),
            "finalized": dict(samples.coverage),
            "profiling_metric_rows_without_raw": len(profiles),
            "harness_profiling_counts": counts,
            **deepseek,
            "issues": issues,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="AgentX artifact directory")
    parser.add_argument("--chips", type=int, choices=ALLOWED_CHIP_COUNTS, required=True)
    parser.add_argument(
        "--concurrency",
        type=int,
        choices=ALLOWED_CONCURRENCIES,
        default=DEEPSEEK_CONCURRENCY,
        help="Configured DeepSeek profiling concurrency",
    )
    parser.add_argument(
        "--manifest", type=Path, required=True, help="The exact run's dataset mmap manifest"
    )
    validity = parser.add_mutually_exclusive_group()
    validity.add_argument(
        "--require-valid", action="store_true", help="Return nonzero when coverage is incomplete"
    )
    validity.add_argument(
        "--screen", action="store_true", help="Check coverage for the 1200-second DeepSeek screen"
    )
    validity.add_argument(
        "--diagnostic-seconds",
        type=int,
        default=None,
        help="Check coverage for a <1200-second DeepSeek diagnostic run",
    )
    args = parser.parse_args()
    if args.screen and args.chips not in DEEPSEEK_CHIP_COUNTS:
        parser.error("--screen requires --chips in {2, 4, 8}")
    if args.diagnostic_seconds is not None:
        if args.chips not in DEEPSEEK_CHIP_COUNTS:
            parser.error("--diagnostic-seconds requires --chips in {2, 4, 8}")
        if not 0 < args.diagnostic_seconds < DEEPSEEK_SCREEN_SECONDS:
            parser.error("--diagnostic-seconds must be in (0, 1200)")
    policy = DeepseekPolicy(
        concurrency=args.concurrency,
        screen=args.screen,
        diagnostic_seconds=args.diagnostic_seconds,
    )
    try:
        result = score(args.run, args.manifest, args.chips, policy=policy)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Scoring failed: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    if (args.require_valid or args.screen or args.diagnostic_seconds is not None) and result[
        "coverage"
    ]["issues"]:
        parser.exit(1, "Scoring coverage failed. See coverage.issues in the JSON output.\n")


if __name__ == "__main__":
    main()
