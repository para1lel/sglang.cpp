import argparse
import json
import math
import re
import sys
import time
from array import array
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import file_digest, sha256
from http import HTTPStatus
from http.client import HTTPConnection, HTTPSConnection
from pathlib import Path
from typing import Any, TypeAlias
from urllib.parse import urlsplit

FIXTURES = Path(__file__).with_name("production_fixtures.json")
METRIC = re.compile(r'^sglang_cpp:dep_(\w+)(?:\{dp_rank="([0-3])"\})? (\d+)$')
ALL_RANKS_WAVES_METRIC = "all_ranks_active_waves_total"
ALL_RANKS_WAVES_PROMETHEUS = f"sglang_dep_{ALL_RANKS_WAVES_METRIC} "
TOKEN_LABEL = re.compile(r"^token_id:(\d+)$")
RANKS = range(4)
REPLAY_CASES = (("primer", "replay", 1536), ("primer_256", "replay_256", 256))
PAGE_TOKENS = 256
REFERENCE_REWIND = 128
TOKEN_WORD_BYTES = 4
MIN_LOGPROB = -9999.0
SCORE_EPSILON = 1e-5

Json: TypeAlias = dict[str, Any]
Scores: TypeAlias = list[list[tuple[int, float]]]
Jobs: TypeAlias = list[tuple["Case", int]]


@dataclass(frozen=True)
class Case:
    name: str
    ids: list[int]
    output: int
    rank: int
    salt: str

    @property
    def sha(self) -> str:
        packed = array("I", self.ids)
        if packed.itemsize != TOKEN_WORD_BYTES:
            raise RuntimeError("Token digest requires a 32-bit unsigned int")
        if sys.byteorder != "little":
            packed.byteswap()
        return sha256(packed.tobytes()).hexdigest()


def need(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def fixtures() -> tuple[Json, dict[str, Case]]:
    data = json.loads(FIXTURES.read_bytes())
    prefix = data["prefix"]
    cases = {}
    for rank, (name, ids) in enumerate(data["short"].items()):
        cases[name] = Case(name, ids, data["short_output_tokens"], rank, f"short-{name}")
    for name in ("replay", "primer", "replay_256", "primer_256", "long"):
        spec = prefix[name]
        suffix = prefix["primer_suffix" if name.startswith("primer") else "recall_suffix"]
        fill = spec["prompt_tokens"] - len(prefix["marker"]) - len(suffix)
        count, remain = divmod(fill, len(prefix["background"]))
        ids = prefix["marker"] + prefix["background"] * count + prefix["background"][:remain]
        ids.extend(suffix)
        case = Case(name, ids, spec["output_tokens"], 0, name)
        need(case.sha == spec["sha256_le_u32"], f"{name} prompt digest changed")
        cases[name] = case
    for primer, replay, hit in REPLAY_CASES:
        need(cases[replay].ids[:hit] == cases[primer].ids[:hit], f"{replay}: shared prefix differs")
        need(
            cases[replay].ids[hit + 1] != cases[primer].ids[hit + 1],
            f"{replay}: primer has no distinct suffix",
        )
    need(len(cases["long"].ids) + cases["long"].output == data["context"], "Context is not full")
    return data, cases


def http(
    url: str,
    path: str,
    timeout: float,
    payload: Json | None = None,
    headers: dict[str, str] | None = None,
) -> str:
    address = urlsplit(url)
    need(address.scheme in {"http", "https"} and bool(address.hostname), f"Invalid URL {url}")
    request_headers = dict(headers or {})
    body = None
    if payload is not None:
        body = json.dumps(payload, separators=(",", ":")).encode()
        request_headers["Content-Type"] = "application/json"
    connection_type = HTTPSConnection if address.scheme == "https" else HTTPConnection
    connection = connection_type(address.hostname, address.port, timeout=timeout)
    try:
        endpoint = address.path.rstrip("/") + path
        connection.request("POST" if body else "GET", endpoint, body, request_headers)
        response = connection.getresponse()
        if response.status >= HTTPStatus.BAD_REQUEST:
            raise RuntimeError(f"{path}: HTTP {response.status}: {response.read(1024).decode()}")
        return response.read().decode()
    finally:
        connection.close()


def read_metrics(url: str, timeout: float) -> Json:
    metrics = {"global": {}, "ranks": [{}, {}, {}, {}]}
    for line in http(url, "/metrics", timeout).splitlines():
        matched = METRIC.fullmatch(line)
        if matched:
            name, rank, value = matched.groups()
            dest = metrics["global"] if rank is None else metrics["ranks"][int(rank)]
            dest[name] = int(value)
        elif line.startswith(ALL_RANKS_WAVES_PROMETHEUS):
            metrics["global"][ALL_RANKS_WAVES_METRIC] = int(
                line.removeprefix(ALL_RANKS_WAVES_PROMETHEUS)
            )
    need(metrics["global"].get("rank_count") == len(RANKS), f"Expected four DEP ranks: {metrics}")
    return metrics


def native_info(args: argparse.Namespace, data: Json) -> Json:
    info = json.loads(http(args.url, "/get_server_info", args.timeout))
    expected = {
        "model_path": data["checkpoint"],
        "dp_size": 4,
        "tp_size": 1,
        "ep_size": 4,
        "mtp_steps": 5 if args.mode == "draft" else 0,
        "dep_prefix_rewind_rows": args.rewind,
    }
    for key, value in expected.items():
        need(info.get(key) == value, f"Server {key}: expected {value}, got {info.get(key)}")
    if args.mode != "draft":
        enabled = args.mode == "hit"
        need(info.get("resident_prefix_cache") == enabled, f"Expected prefix cache {enabled}")
    return info


def native_request(args: argparse.Namespace, data: Json, case: Case) -> Json:
    payload = {
        "input_ids": case.ids,
        "return_logprob": True,
        "top_logprobs_num": data["top_logprobs"],
        "data_parallel_rank": case.rank,
        "cache_salt": f"{args.namespace}:{case.salt}",
        "sampling_params": {"temperature": 0.0, "ignore_eos": True, "max_new_tokens": case.output},
    }
    body = json.loads(http(args.url, "/generate", args.timeout, payload))
    meta = body["meta_info"]
    ids = body["output_ids"]
    scores = meta["output_token_logprobs"]
    top = meta["output_top_logprobs"]
    need([row[1] for row in scores] == ids, f"{case.name}: selected score IDs differ from output")
    need(meta["finish_reason"]["type"] == "length", f"{case.name}: {meta['finish_reason']}")
    return result(
        case,
        data,
        ids,
        [row[0] for row in scores],
        [[(row[1], row[0]) for row in step] for step in top],
        prompt=meta["prompt_tokens"],
        cached=meta["cached_tokens"],
        drafted=meta["mtp_drafted_tokens"],
        accepted=meta["mtp_accepted_tokens"],
        rounds=meta["mtp_rounds"],
    )


def reference_request(args: argparse.Namespace, data: Json, case: Case) -> Json:
    payload = {
        "model": data["official_model"].split("/")[-1],
        "prompt": case.ids,
        "temperature": 0.0,
        "max_tokens": case.output,
        "ignore_eos": True,
        "logprobs": data["top_logprobs"],
        "return_token_ids": True,
        "return_tokens_as_token_ids": True,
        "cache_salt": f"{args.namespace}:{case.salt}",
    }
    headers = {"X-data-parallel-rank": str(case.rank)}
    body = json.loads(http(args.url, "/v1/completions", args.timeout, payload, headers))
    (choice,) = body["choices"]
    need(choice["finish_reason"] == "length", f"{case.name}: {choice['finish_reason']}")
    need(choice["prompt_token_ids"] == case.ids, f"{case.name}: reference changed prompt IDs")
    ids = choice["token_ids"]
    scores = choice["logprobs"]
    need(
        [token_id(label) for label in scores["tokens"]] == ids,
        f"{case.name}: reference score IDs differ from output",
    )
    top = [[(token_id(key), value) for key, value in row.items()] for row in scores["top_logprobs"]]
    use = body["usage"]
    return result(
        case,
        data,
        ids,
        scores["token_logprobs"],
        top,
        prompt=use["prompt_tokens"],
        cached=use["prompt_tokens_details"]["cached_tokens"],
    )


def token_id(label: str) -> int:
    match = TOKEN_LABEL.fullmatch(label)
    need(match is not None, f"Expected reference token_id:<id>, got {label!r}")
    return int(match.group(1))


def result(
    case: Case, data: Json, ids: list[int], scores: list[float], top: Scores, **stats: int
) -> Json:
    prompt_count = stats.pop("prompt")
    need(prompt_count == len(case.ids), f"{case.name}: executed {prompt_count} prompt tokens")
    need(
        len(ids) == len(scores) == len(top) == case.output,
        f"{case.name}: wanted {case.output} tokens and score rows, got {len(ids)}, "
        f"{len(scores)}, {len(top)}",
    )
    width = data["top_logprobs"]
    rows = []
    for index, (token, score, alternatives) in enumerate(zip(ids, scores, top, strict=True)):
        need(
            type(token) is int and 0 <= token < data["vocabulary"],
            f"{case.name}[{index}]: invalid token {token}",
        )
        ordered = sorted(alternatives, key=lambda item: -item[1])[:width]
        alternatives_by_id = dict(ordered)
        need(
            len(alternatives_by_id) == width and token in alternatives_by_id,
            f"{case.name}[{index}]: expected {width} distinct alternatives including {token}",
        )
        need(
            all(
                type(key) is int
                and 0 <= key < data["vocabulary"]
                and math.isfinite(value)
                and MIN_LOGPROB < value <= 0
                for key, value in ordered
            ),
            f"{case.name}[{index}]: invalid alternatives {ordered}",
        )
        need(
            math.isfinite(score) and abs(score - alternatives_by_id[token]) < SCORE_EPSILON,
            f"{case.name}[{index}]: selected score {score} differs from its alternative",
        )
        need(ordered[0][1] - score <= SCORE_EPSILON, f"{case.name}[{index}]: non-greedy {token}")
        rows.append({"id": token, "logprob": score, "top": ordered})
    return {
        "input_sha256_le_u32": case.sha,
        "prompt_tokens": prompt_count,
        "output_ids": ids,
        "rows": rows,
        "rank": case.rank,
        **stats,
    }


def delta(before: Json, after: Json, rank: int, metric: str) -> int:
    return after["ranks"][rank][metric] - before["ranks"][rank][metric]


def run_native(args: argparse.Namespace, data: Json, report: Json, key: str, jobs: Jobs) -> Json:
    before = read_metrics(args.url, args.timeout)
    report["observations"][key] = {"before": before, "requests": {}}
    observation = report["observations"][key]
    failures = {}
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {job.name: pool.submit(native_request, args, data, job) for job, _ in jobs}
    for name, future in futures.items():
        error = future.exception()
        if error is None:
            observation["requests"][name] = future.result()
        else:
            failures[name] = str(error)
    if failures:
        observation["request_errors"] = failures
    after = read_metrics(args.url, args.timeout)
    observation["after"] = after
    if failures:
        raise RuntimeError(f"{key}: {failures}")
    check_native(args, key, jobs, observation)
    return observation["requests"]


def check_native(args: argparse.Namespace, key: str, jobs: Jobs, observation: Json) -> None:
    before, after = observation["before"], observation["after"]
    expected_ranks = {job.rank: (job, hit) for job, hit in jobs}
    need(after["global"]["cache_epoch"] == before["global"]["cache_epoch"], "Cache epoch changed")
    waves = after["global"]["waves_total"] - before["global"]["waves_total"]
    need(waves > 0, f"{key}: no target wave executed")
    for rank in RANKS:
        expected = expected_ranks.get(rank)
        observed = after["ranks"][rank]
        need(
            observed["active"] == 0 and observed["waiting"] == 0 and observed["pinned_pages"] == 0,
            f"{key}: rank {rank} failed to retire its completed work",
        )
        if expected is None:
            for metric in (
                "admitted_total",
                "matched_rows_total",
                "replay_rows_total",
                "fresh_rows_total",
                "verify_rows_total",
                "draft_rows_total",
            ):
                need(delta(before, after, rank, metric) == 0, f"{key}: idle rank {rank} {metric}")
            if len(jobs) == 1:
                dummy = delta(before, after, rank, "dummy_waves_total")
                need(dummy == waves, f"{key}: rank {rank} dummy waves {dummy}, expected {waves}")
            continue
        job, hit = expected
        request = observation["requests"][job.name]
        need(request["cached"] == hit, f"{key}: {job.name} cached {request['cached']}, want {hit}")
        totals = {
            "admitted_total": 1,
            "cache_hits_total": int(hit > 0),
            "cache_misses_total": int(hit == 0),
            "matched_rows_total": hit,
            "replay_rows_total": min(hit, args.rewind),
            "fresh_rows_total": len(job.ids) - hit,
        }
        for metric, count in totals.items():
            seen = delta(before, after, rank, metric)
            need(seen == count, f"{key}: rank {rank} {metric} {seen}, expected {count}")
        need(
            observed["max_target_rows_observed"] <= after["global"]["max_target_rows_per_rank"],
            f"{key}: rank {rank} exceeded target wave capacity",
        )
        if args.mode != "draft":
            need(
                (request["drafted"], request["accepted"], request["rounds"]) == (0, 0, 0),
                f"{key}: draft used in a target-only run",
            )
            for metric in ("draft_rows_total", "verify_rows_total", "accepted_draft_rows_total"):
                need(delta(before, after, rank, metric) == 0, f"{key}: target-only {metric}")
        else:
            rounds = request["rounds"]
            need(
                rounds > 0 and request["drafted"] == 5 * rounds,
                f"{key}: rank {rank} expected five proposals per round",
            )
            need(
                delta(before, after, rank, "draft_rows_total") == request["drafted"],
                f"{key}: rank {rank} scheduler and request draft rows differ",
            )
            need(
                delta(before, after, rank, "accepted_draft_rows_total") == request["accepted"],
                f"{key}: rank {rank} scheduler and request accepted rows differ",
            )
            need(
                delta(before, after, rank, "verify_rows_total") == 6 * rounds,
                f"{key}: rank {rank} expected six target verification rows per round",
            )


def cold_case(case: Case, label: str) -> Case:
    return Case(case.name, case.ids, case.output, case.rank, label)


def check_checkpoint(data: Json) -> None:
    root = Path(data["checkpoint"])
    for file, expected in data["official_sha256"].items():
        actual = sha256((root / file).read_bytes()).hexdigest()
        need(actual == expected, f"{file}: checkpoint fingerprint {actual}, expected {expected}")


def load_launch(args: argparse.Namespace, data: Json, report: Json) -> None:
    launch = json.loads(args.launch.read_bytes())
    report["launch"] = launch
    command = launch["command"]
    identity = launch["identity"]
    need(len(launch["rank_uuids"]) == len(RANKS), "Launch must assign four GPUs")
    need(data["checkpoint"] in command, "Launch checkpoint differs from the fixture")
    if args.mode == "reference":
        need(identity["vllm_revision"] == data["reference_revision"], "Wrong reference revision")
        required = {"--enable-prompt-tokens-details", "--enable-prefix-caching"}
        need(required.issubset(command), "Reference must report prefix-cache hits")
        need("--logprobs-mode" in command, "Missing reference logprob mode")
        logprob_mode = command[command.index("--logprobs-mode") + 1]
        need(logprob_mode == "raw_logprobs", f"Wrong reference logprob mode: {logprob_mode}")
        need("--speculative-config" not in command, "Reference must run target-only")
        return
    files = identity["files"]
    need(any(Path(path).name == "sglang-server" for path in files), "Missing native executable")
    for path, expected in files.items():
        with Path(path).open("rb") as source:
            actual = file_digest(source, "sha256").hexdigest()
        need(actual == expected, f"{path}: launch fingerprint {actual}, expected {expected}")
    report["candidate"] = sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def read_artifact(path: Path, data: Json, mode: str, observation: str) -> Json:
    artifact = json.loads(path.read_bytes())
    need(
        artifact["mode"] == mode and artifact.get(observation),
        f"{path}: expected a completed {observation} observation ({mode})",
    )
    need(
        artifact["fixtures_sha256"] == sha256(FIXTURES.read_bytes()).hexdigest(),
        f"{path}: stale fixture",
    )
    need(artifact["reference_revision"] == data["reference_revision"], f"{path}: reference changed")
    return artifact


def compare(report: Json, label: str, expected: Json, actual: Json, tolerance: Json) -> None:
    need(
        expected["input_sha256_le_u32"] == actual["input_sha256_le_u32"],
        f"{label}: comparisons require identical native-ID prompts",
    )
    need(len(expected["rows"]) == len(actual["rows"]), f"{label}: output lengths differ")
    observation = {
        "expected_ids": expected["output_ids"],
        "actual_ids": actual["output_ids"],
        "criteria": tolerance,
        "steps": [],
        "errors": [],
    }
    report["comparisons"][label] = observation
    errors = observation["errors"]
    for index, (ref, got) in enumerate(zip(expected["rows"], actual["rows"], strict=True)):
        ref_top, got_top = dict(ref["top"]), dict(got["top"])
        overlap = ref_top.keys() & got_top.keys()
        diffs = sorted(((abs(ref_top[key] - got_top[key]), key) for key in overlap), reverse=True)
        peak, worst = diffs[0] if diffs else (None, None)
        mean = sum(value for value, _ in diffs) / len(diffs) if diffs else None
        observation["steps"].append(
            {
                "step": index,
                "overlap": len(diffs),
                "max_abs": peak,
                "mean_abs": mean,
                "max_abs_token": worst,
            }
        )
        if len(diffs) < tolerance["min_overlap"]:
            errors.append(f"step {index}: top alternatives overlap {len(diffs)}")
        if diffs and (peak > tolerance["peak"] or mean > tolerance["mae"]):
            errors.append(f"step {index}: peak {peak:.5f}, mean {mean:.5f}, worst token {worst}")
        if ref["id"] != got["id"]:
            errors.append(f"step {index}: expected token {ref['id']}, actual {got['id']}")
            break


def measure_reference(
    args: argparse.Namespace, data: Json, cases: dict[str, Case], report: Json
) -> None:
    report["comparisons"] = {}
    cold = report["reference_cold"] = {}
    for name in ["long"] if args.long else [*data["short"], "replay", "replay_256"]:
        cold[name] = reference_request(args, data, cold_case(cases[name], f"cold-{name}"))
        need(cold[name]["cached"] == 0, f"{name}: reference cold request hit cache")
    report["reference_cold_complete"] = True
    if not args.long:
        primers = report["reference_primers"] = {}
        replays = report["reference_replays"] = {}
        for primer, replay, _ in REPLAY_CASES:
            primers[primer] = reference_request(args, data, cold_case(cases[primer], primer))
            need(primers[primer]["cached"] == 0, f"{primer}: reference primer hit cache")
            warm = reference_request(args, data, cold_case(cases[replay], primer))
            replays[replay] = warm
        for _, replay, hit in REPLAY_CASES:
            warm = replays[replay]
            need(warm["cached"] == hit, f"{replay}: reference hit {warm['cached']}, want {hit}")
            compare(
                report,
                f"reference-cold-vs-{replay}",
                cold[replay],
                warm,
                data["tolerances"]["reference"],
            )
        report["reference_replays_complete"] = True


def measure_target(
    args: argparse.Namespace, data: Json, cases: dict[str, Case], report: Json
) -> None:
    reference = {}
    ref_tolerance = data["tolerances"]["reference"]
    if args.reference:
        artifact = read_artifact(args.reference, data, "reference", "reference_cold_complete")
        need(artifact["long"] == args.long, "Reference and native context modes differ")
        reference = artifact["reference_cold"]
    if args.long:
        case = cases["long"]
        capacity = report["server"]["dep_cache_pages_per_rank"] * PAGE_TOKENS
        need(capacity >= len(case.ids) + case.output, "Insufficient full-context DEP pages")
        actual = run_native(args, data, report, "long", [(case, 0)])["long"]
        before = report["observations"]["long"]["before"]
        after = report["observations"]["long"]["after"]
        waves = after["global"]["waves_total"] - before["global"]["waves_total"]
        rows = after["global"]["max_target_rows_per_rank"]
        need(waves >= math.ceil(len(case.ids) / rows), "1M prompt was not chunked")
        if reference:
            compare(report, "reference-long", reference["long"], actual, ref_tolerance)
        return
    replay = {}
    for _, name, _ in REPLAY_CASES:
        replay |= run_native(args, data, report, f"{name}-cold", [(cases[name], 0)])
    short = run_native(args, data, report, "rank4", [(cases[n], 0) for n in data["short"]])
    base = cases["replay"]
    load_cases = [
        (Case(f"replay-r{rank}", base.ids, base.output, rank, f"load-{rank}"), 0) for rank in RANKS
    ]
    load = run_native(args, data, report, "rank4-load", load_cases)
    for name, measured in load.items():
        compare(
            report, f"native-load-{name}", replay["replay"], measured, data["tolerances"]["native"]
        )
    if reference:
        for name, measured in (replay | short).items():
            compare(report, f"reference-{name}", reference[name], measured, ref_tolerance)
        for name, measured in load.items():
            compare(report, f"reference-load-{name}", reference["replay"], measured, ref_tolerance)
    check_rank4_overlap(report)


def check_rank4_overlap(report: Json) -> None:
    observation = report["observations"]["rank4-load"]
    before, after = observation["before"], observation["after"]
    waves = after["global"]["waves_total"] - before["global"]["waves_total"]
    active = [waves - delta(before, after, rank, "dummy_waves_total") for rank in RANKS]
    lower = max(0, sum(active) - (len(RANKS) - 1) * waves)
    upper = min(active)
    overlap = {
        "waves": waves,
        "active_rank_waves": active,
        "lower_bound": lower,
        "upper_bound": upper,
    }
    report["rank4_load_overlap"] = overlap
    metric = ALL_RANKS_WAVES_METRIC
    if metric in before["global"] and metric in after["global"]:
        exact = after["global"][metric] - before["global"][metric]
        overlap["observed"] = exact
        need(lower <= exact <= upper, "Four-rank wave counter is inconsistent with rank metrics")
        lower = exact
    if lower > 0:
        return
    if upper == 0 or "observed" in overlap:
        reason = "No all-four target wave observed"
    else:
        reason = "All-four target wave overlap is unproven by aggregate metrics"
    report.setdefault("qualification_errors", []).append(reason)


def measure_hit(
    args: argparse.Namespace, data: Json, cases: dict[str, Case], report: Json, target: Json
) -> None:
    tolerance = data["tolerances"]["reference"]
    reference = {}
    if args.rewind == REFERENCE_REWIND and args.reference:
        artifact = read_artifact(args.reference, data, "reference", "reference_replays_complete")
        reference = artifact["reference_replays"]
    for primer, replay, hit in REPLAY_CASES:
        cold = target[f"{replay}-cold"]["requests"][replay]
        run_native(args, data, report, primer, [(cases[primer], 0)])
        cache_state = report["observations"][primer]["after"]["ranks"][0]
        pages = report["observations"][primer]["after"]["global"]["page_tokens"]
        need(
            pages == PAGE_TOKENS and cache_state["resident_pages"] >= hit // pages,
            f"{primer}: expected published {PAGE_TOKENS}-row pages",
        )
        warm = cold_case(cases[replay], primer)
        hit_result = run_native(args, data, report, replay, [(warm, hit)])[replay]
        compare(report, f"cold-vs-{replay}-{args.rewind}", cold, hit_result, tolerance)
        if reference:
            compare(
                report,
                f"reference-{replay}-{args.rewind}",
                reference[replay],
                hit_result,
                tolerance,
            )


def measure_native(
    args: argparse.Namespace, data: Json, cases: dict[str, Case], report: Json
) -> None:
    report["server"] = native_info(args, data)
    report["observations"] = {}
    report["comparisons"] = {}
    if args.mode == "target":
        measure_target(args, data, cases, report)
        return
    artifact = read_artifact(args.target, data, "target", "observations_complete")
    need(not artifact["long"], "Expected compact native target observations")
    need(artifact["candidate"] == report["candidate"], "Native candidate changed between modes")
    target = artifact["observations"]
    if args.mode == "hit":
        measure_hit(args, data, cases, report, target)
        return
    requests = run_native(args, data, report, "rank4-draft", [(cases[n], 0) for n in data["short"]])
    need(any(r["accepted"] > 0 for r in requests.values()), "No draft proposal accepted")
    need(
        any(r["drafted"] > r["accepted"] for r in requests.values()),
        "No draft rejection demonstrated",
    )
    for name, measured in requests.items():
        need(
            0 <= measured["accepted"] <= measured["drafted"],
            f"{name}: invalid acceptance count {measured['accepted']}",
        )
        compare(
            report,
            f"draft-{name}",
            target["rank4"]["requests"][name],
            measured,
            data["tolerances"]["native"],
        )


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("fixtures")
    for mode in ("reference", "target", "hit", "draft"):
        command = commands.add_parser(mode)
        command.add_argument("--url", required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--namespace", required=True)
        command.add_argument("--timeout", type=float, default=600)
        command.add_argument("--launch", type=Path, required=True)
        if mode != "reference":
            command.add_argument("--rewind", type=int, default=140)
        if mode in ("reference", "target"):
            command.add_argument("--long", action="store_true")
        if mode in ("target", "hit"):
            command.add_argument("--reference", type=Path)
        if mode in ("hit", "draft"):
            command.add_argument("--target", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    data, cases = fixtures()
    check_checkpoint(data)
    if args.mode == "fixtures":
        print(
            json.dumps(
                {
                    name: {"tokens": len(case.ids), "sha256_le_u32": case.sha}
                    for name, case in cases.items()
                },
                indent=2,
            )
        )
        return
    report = {
        "mode": args.mode,
        "fixtures_sha256": sha256(FIXTURES.read_bytes()).hexdigest(),
        "reference_revision": data["reference_revision"],
        "namespace": args.namespace,
        "url": args.url,
        "long": getattr(args, "long", False),
    }
    start = time.monotonic()
    with args.out.open("x", encoding="utf-8") as output:
        try:
            load_launch(args, data, report)
            if args.mode == "reference":
                measure_reference(args, data, cases, report)
            else:
                measure_native(args, data, cases, report)
                report["observations_complete"] = True
            errors = {
                name: row["errors"]
                for name, row in report.get("comparisons", {}).items()
                if row["errors"]
            }
            qualification = report.get("qualification_errors", [])
            need(
                not errors and not qualification,
                f"Differential mismatches {errors}, qualification errors {qualification}",
            )
            external_pending = (
                args.mode == "target" or (args.mode == "hit" and args.rewind == REFERENCE_REWIND)
            ) and not args.reference
            report["status"] = "observed" if external_pending else "pass"
        except Exception as error:
            report["status"] = "fail"
            report["error"] = str(error)
            raise
        finally:
            report["elapsed_s"] = time.monotonic() - start
            json.dump(report, output, indent=2, allow_nan=False)
            output.write("\n")
    print(f"{args.mode} {report['status']}: {args.out}")


if __name__ == "__main__":
    main()
