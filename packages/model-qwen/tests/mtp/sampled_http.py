"""Compare sampled HTTP output and stop behavior against native K0."""

import argparse
import http.client
import json
import os
import re
import sys
import time
from base64 import b64encode
from collections.abc import Generator, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from http import HTTPStatus
from pathlib import Path
from threading import Barrier
from typing import Any, TypedDict, Unpack
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "generation-scheduler/tests"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "sequence-cache/tests/prefix"))
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / ".agents/checks"))
from batch.run_native import Stream, choose_port, require, write_json
from checkpoint_prompts import load_prompt
from live_controls import GDN_ENTRIES, Controls
from mtp.run_native import launch_server
from tool_process import run_executable

Json = dict[str, Any]
Request = tuple[str, Json]
MIN_STOP_INDEX = 3
INTERRUPTED_TOKENS = 5
LONG_PROMPT_MIN = 512
COHORT_WIDTH = 4


class ServerOptions(TypedDict, total=False):
    flags: Sequence[str]
    token_budget: int


CHECKPOINT = Path("/data0/shared/Qwen3.8-27B-FP8")
TOKEN_BUDGET = 32768
CACHE_BOUNDARY = 8192
NO_DEVICE = "Select device for CUDA arena startup: no CUDA-capable device is detected"
TEXT = "/v1/completions"
CHAT = "/v1/chat/completions"
COMMON = {"model": "Qwen3.8-27B-FP8", "return_token_ids": True}
MAIN = COMMON | {
    "prompt": "The first three prime numbers are",
    "max_tokens": 20,
    "ignore_eos": True,
    "temperature": 0.83,
    "top_p": 0.9,
    "top_k": 48,
    "min_p": 0.015,
    "seed": -(2**63),
}
EOS = COMMON | {
    "messages": [{"role": "user", "content": "Reply with exactly the word yes."}],
    "enable_thinking": False,
    "max_tokens": 24,
    "temperature": 0.4,
    "top_k": 20,
    "seed": 14,
}
MASKED_CHOICES = ("Please reply with yes today.", "Please reply with no today.")
MASKED = MAIN | {
    "prompt": "Choose one reply.",
    "max_tokens": 12,
    "ebnf": "root ::= " + " | ".join(map(json.dumps, MASKED_CHOICES)),
    "top_p": 1,
    "min_p": 0,
    "ignore_eos": False,
}
LONG = MAIN | {
    "prompt": "The first three prime numbers are 2, 3, and 5.\n" * 48 + MAIN["prompt"],
    "max_tokens": 12,
}
COUNTERS = re.compile(rb"drafted=(\d+) accepted=(\d+) verified=(\d+) replayed=(\d+)")
LANES = re.compile(rb"^batch verify lanes=(\d+) rows=(\d+) ", re.MULTILINE)
GRAPH = re.compile(rb"^batch graph_slots=\d+", re.MULTILINE)


@contextmanager
def server(
    args: argparse.Namespace,
    output: Path,
    width: int,
    depth: int,
    **options: Unpack[ServerOptions],
) -> Generator[tuple[int, Path], None, None]:
    flags = options.get("flags", ())
    token_budget = options.get("token_budget", TOKEN_BUDGET)
    output.mkdir()
    port = choose_port()
    command = [
        str(args.server),
        "--checkpoint",
        str(args.checkpoint),
        "--device",
        "0",
        "--port",
        str(port),
        "--max-active",
        str(width),
        "--mtp-steps",
        str(depth),
        "--max-num-batched-tokens",
        str(token_budget),
        "--trace-batches",
        *flags,
    ]
    with launch_server(command, port, output) as (log, health):
        write_json(output / "health.json", health)
        require(
            health.get("max_active") == width
            and health.get("max_num_batched_tokens") == token_budget,
            health,
        )
        yield port, log


@contextmanager
def post_response(
    port: int, route: str, body: Json, status: int, barrier: Barrier | None = None
) -> Generator[http.client.HTTPResponse, None, None]:
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=60)) as connection:
        if barrier:
            barrier.wait(timeout=15)
        connection.request(
            "POST",
            route,
            json.dumps(body),
            {"Content-Type": "application/json", "Connection": "close"},
        )
        with connection.getresponse() as response:
            require(
                response.status == status,
                (response.status, response.read() if response.status != status else None),
            )
            yield response


def post(port: int, route: str, body: Json, *, barrier: Barrier | None = None) -> list[Json]:
    body = body | {"stream": True, "stream_options": {"include_usage": True}}
    with post_response(port, route, body, HTTPStatus.OK, barrier) as response:
        require(response.headers.get_content_type() == "text/event-stream", response.headers)
        frames = []
        while line := response.readline():
            require(line.startswith(b"data: ") and response.readline() == b"\n", line)
            if line == b"data: [DONE]\n":
                require(response.read(1) == b"", "Bytes after [DONE]")
                return frames
            frames.append(json.loads(line[6:]))
    raise AssertionError("Missing SSE [DONE]")


def post_json(port: int, route: str, body: Json, status: int = HTTPStatus.OK) -> Json:
    with post_response(port, route, body, status) as response:
        return json.load(response)


def transcript(frames: Sequence[Json]) -> Json:
    tokens, prompts, content, finishes, usages = [], [], [], [], []
    for frame in frames:
        if "prompt_token_ids" in frame:
            prompts.append(frame["prompt_token_ids"])
        for choice in frame["choices"]:
            tokens.extend(choice.get("token_ids", []))
            if "prompt_token_ids" in choice:
                prompts.append(choice["prompt_token_ids"])
            if choice["finish_reason"]:
                finishes.append(choice["finish_reason"])
            message = choice.get("delta", choice.get("message", {}))
            content.append(choice.get("text", message.get("content") or ""))
        if frame.get("usage") is not None:
            usages.append(frame["usage"])
    (prompt,) = prompts
    (finish,) = finishes
    (usage,) = usages
    require(usage["completion_tokens"] == len(tokens), usage)
    return {
        "prompt": prompt,
        "tokens": tokens,
        "text": "".join(content),
        "finish": finish,
        "usage": usage,
    }


def cohort(port: int, cases: Sequence[Request]) -> list[list[Json]]:
    barrier = Barrier(len(cases))

    def client(case: Request) -> list[Json]:
        return post(port, *case, barrier=barrier)

    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        return list(pool.map(client, cases))


def stop_case(wanted: Json) -> Json:
    ids = wanted["tokens"]
    index, token = next(
        (index, token)
        for index, token in enumerate(ids)
        if index >= MIN_STOP_INDEX and token not in ids[:index]
    )
    return MAIN | {"stop_token_ids": [token], "ignore_eos": False, "max_tokens": index + 1}


def media_body() -> Json:
    pixels = b64encode(bytes((195, 30, 30)) * (64 * 64)).decode()
    image = {
        "type": "image_url",
        "image_url": {
            "url": f"data:application/x-sglang-rgb8;base64,{pixels}",
            "width": 64,
            "height": 64,
        },
    }
    text = {"type": "text", "text": "What color is the image? Reply with one word."}
    return EOS | {
        "messages": [{"role": "user", "content": [image, text]}],
        "max_tokens": 4,
        "ignore_eos": True,
    }


def check_media(port: int, log: Path, depth: int) -> Json:
    body = media_body()
    offset = log.stat().st_size
    error = post_json(port, CHAT, body | {"mtp_steps": 1}, HTTPStatus.BAD_REQUEST)
    require("Unsupported chat completion option: mtp_steps" in error["error"]["message"], error)
    require(log.stat().st_size == offset, "Rejected media request produced generation traces")
    frames = post(port, CHAT, body)
    row = transcript(frames)
    require(len(row["tokens"]) == body["max_tokens"] and row["finish"] == "length", row)
    rounds = COUNTERS.findall(log.read_bytes()[offset:])
    require(
        any(int(row[0]) > 0 and int(row[2]) > 0 for row in rounds) == bool(depth),
        ("Unexpected media proposal and verification activity", depth, rounds),
    )
    return {"error": error, "wire": frames, "transcript": row}


def sampled_stream(port: int, body: Json) -> Stream:
    stream = Stream(port, {"name": "sampled", "prompt": [], "max_tokens": body["max_tokens"]})
    stream.request = body | {"stream": True, "stream_options": {"include_usage": True}}
    return stream


def first_token(stream: Stream, wanted: Json) -> None:
    stream.open()
    frame = stream.event()
    (choice,) = frame["choices"]
    require(choice["token_ids"] == wanted["tokens"][:1] and choice["finish_reason"] is None, frame)


def check_cancellation(port: int, log: Path, width: int, depth: int, wanted: Json) -> Json:
    offset = log.stat().st_size
    with sampled_stream(port, MAIN | {"max_tokens": 4096}) as stream:
        stream.post()
        stream.open()
        emitted = []
        while len(emitted) < INTERRUPTED_TOKENS:
            (choice,) = stream.event()["choices"]
            require(choice["finish_reason"] is None, choice)
            emitted.extend(choice["token_ids"])
        require(emitted == wanted["tokens"][: len(emitted)], emitted)
        stream.reset()
        interrupted = stream.evidence()
    trace = log.read_bytes()[offset:]
    if depth:
        require(COUNTERS.search(trace), "Interrupted request had no verifier trace")
    if width == 1:
        deadline = time.monotonic() + 15
        while b"batch width=0 decode=0" not in trace and time.monotonic() < deadline:
            time.sleep(0.02)
            trace = log.read_bytes()[offset:]
        require(b"batch width=0 decode=0" in trace, "Request did not retire after TCP reset")
    replay = post(port, TEXT, MAIN)
    require(transcript(replay) == wanted, "TCP reset changed the next seeded request")
    return {"interrupted": interrupted, "before_replay_trace": trace.decode(), "replay": replay}


class CompletionLogprobs(TypedDict):
    tokens: list[str]
    text_offset: list[int]
    token_logprobs: list[float]
    top_logprobs: list[dict[str, float]]


def check_minimum_logprobs(actual: CompletionLogprobs, expected: CompletionLogprobs) -> None:
    tolerance = 4e-6
    require(actual["tokens"] == expected["tokens"], "Scored tokens differ")
    require(actual["text_offset"] == expected["text_offset"], "Scored token offsets differ")
    for value, target in zip(actual["token_logprobs"], expected["token_logprobs"], strict=True):
        require(abs(value - target) <= tolerance, (value, target))
    for row, target in zip(actual["top_logprobs"], expected["top_logprobs"], strict=True):
        require(row.keys() == target.keys(), (row, target))
        require(all(abs(row[token] - target[token]) <= tolerance for token in row), (row, target))


def check_mixed_verification(port: int, log: Path, sampled: Json, masked_stop: Json) -> Json:
    requests = [sampled, masked_stop, MASKED | {"prompt": sampled["prompt"]}]
    expected = [transcript(post(port, TEXT, body)) for body in requests]
    offset = log.stat().st_size
    frames = cohort(port, [(TEXT, body) for body in requests])
    require([transcript(row) for row in frames] == expected, "Mixed verifier changed a lane")
    trace = log.read_bytes()[offset:]
    steps = trace.split(b"\nbatch width=")
    require(
        any(
            (lanes := LANES.search(step)) is not None
            and int(lanes[1]) == len(requests)
            and sum(
                int(drafted) > 0 and int(verified) > 0
                for drafted, _, verified, _ in COUNTERS.findall(step)
            )
            == len(requests)
            for step in steps
        ),
        "Ordinary sampling, minimum-token masking and grammar did not share a verifier step",
    )
    return {"requests": requests, "wire": frames}


def check_minimum(args: argparse.Namespace) -> None:
    budget = 8
    control = None
    mixed = args.minimum_tp > 1 and not args.minimum_baseline
    for depth in (0, 4):
        output = args.evidence / f"minimum-k{depth}"
        flags = ("--prefix-cache-entries", "0", "--tp", str(args.minimum_tp))
        width = COHORT_WIDTH if mixed else 1
        with server(args, output, width, depth, flags=flags) as (port, log):
            base = MAIN | {
                "max_tokens": budget,
                "temperature": 1,
                "top_k": 20,
                "top_p": 0.95,
                "min_p": 0,
                "ignore_eos": True,
            }
            sampled = transcript(post(port, TEXT, base))["tokens"]
            greedy = transcript(post(port, TEXT, base | {"temperature": 0}))["tokens"]
            requests = {
                "minimum-equals-maximum": base
                | {"min_tokens": budget, "stop_token_ids": sampled[:1]},
                "minimum-crossing": base | {"min_tokens": 3, "stop_token_ids": sampled[:1]},
                "minimum-greedy": base
                | {"min_tokens": 3, "temperature": 0, "stop_token_ids": greedy[:1]},
            }
            wire: dict[str, list[Json] | Json] = {}
            observed = {}
            for name, request in requests.items():
                offset = log.stat().st_size
                frames = wire[name] = post(port, TEXT, request)
                row = observed[name] = transcript(frames)
                require(row["finish"] == "length" and len(row["tokens"]) == budget, row)
                (stopped,) = request["stop_token_ids"]
                require(stopped not in row["tokens"][: request["min_tokens"]], row)
                trace = log.read_bytes()[offset:]
                drafts = COUNTERS.findall(trace)
                drafted = any(int(row[0]) > 0 and int(row[2]) > 0 for row in drafts)
                require(
                    drafted == bool(depth and not args.minimum_baseline),
                    f"Unexpected minimum-output verification activity for {name}: {drafts}",
                )
            scored = requests["minimum-greedy"] | {"logprobs": 3}
            offset = log.stat().st_size
            scored_reply = wire["minimum-greedy-logprobs"] = post_json(port, TEXT, scored)
            rounds = COUNTERS.findall(log.read_bytes()[offset:])
            depth_seen = max((int(drafted) for drafted, *_ in rounds), default=0)
            require(depth_seen == (0 if args.minimum_baseline else depth), (depth, rounds))
            (choice,) = scored_reply["choices"]
            require(choice["token_ids"] == observed["minimum-greedy"]["tokens"], choice)
            logprobs = choice["logprobs"]
            require(len(logprobs["token_logprobs"]) == budget, choice)
            if mixed and depth:
                write_json(
                    output / "mixed.json",
                    check_mixed_verification(port, log, base, requests["minimum-equals-maximum"]),
                )
        write_json(output / "minimum.json", {"requests": requests, "wire": wire})
        if control is None:
            control = observed, logprobs
        else:
            check_against_control(observed, control[0], f"minimum K{depth}")
            check_minimum_logprobs(logprobs, control[1])


def run_cases(port: int, log: Path, width: int, depth: int) -> Json:
    main = post(port, TEXT, MAIN)
    wanted = transcript(main)
    stop = stop_case(wanted)
    cases = {
        "main": main,
        "json": [post_json(port, TEXT, MAIN)],
        "stop-at-length": post(port, TEXT, stop),
        "natural-eos": post(port, CHAT, EOS),
        "ignore-natural-eos": post(port, CHAT, EOS | {"ignore_eos": True, "max_tokens": 4}),
        "one-token": post(port, TEXT, MAIN | {"max_tokens": 1}),
        "argmax-filter": post(port, TEXT, MAIN | {"top_p": 1, "top_k": 1, "min_p": 1}),
        "greedy": post(port, TEXT, MAIN | {"temperature": 0}),
    }
    cases["long"] = post(port, TEXT, LONG)
    offset = log.stat().st_size
    cases["mask"] = post(port, TEXT, MASKED)
    mask_rounds = COUNTERS.findall(log.read_bytes()[offset:])
    require(
        any(int(row[0]) > 0 and int(row[2]) > 0 for row in mask_rounds) == bool(depth),
        "Unexpected constrained proposal and verification activity",
    )
    rows: Json = {name: transcript(frames) for name, frames in cases.items()}
    require(rows["main"] == rows["json"], "JSON and SSE differ")
    require(
        rows["main"]["finish"] == "length" and len(wanted["tokens"]) == MAIN["max_tokens"],
        rows["main"],
    )
    require(
        rows["stop-at-length"]["finish"] == "stop"
        and rows["stop-at-length"]["tokens"] == wanted["tokens"][: stop["max_tokens"]],
        rows["stop-at-length"],
    )
    require(
        rows["natural-eos"]["finish"] == "stop" and rows["natural-eos"]["tokens"] == [9405, 248046],
        rows["natural-eos"],
    )
    require(
        rows["ignore-natural-eos"]["finish"] == "length"
        and rows["ignore-natural-eos"]["tokens"][:2] == rows["natural-eos"]["tokens"],
        rows["ignore-natural-eos"],
    )
    require(rows["one-token"]["tokens"] == wanted["tokens"][:1], rows["one-token"])
    require(rows["argmax-filter"] == rows["greedy"], "Top-1 sampling changed greedy output")
    require(
        rows["mask"]["text"] in MASKED_CHOICES and rows["mask"]["finish"] == "stop", rows["mask"]
    )
    require(
        len(rows["long"]["prompt"]) >= LONG_PROMPT_MIN
        and len(rows["long"]["tokens"]) == LONG["max_tokens"],
        rows["long"],
    )
    if width == COHORT_WIDTH:
        mixed_frames, mixed_rows = check_cohort(port, rows, wanted)
        cases["mixed"] = mixed_frames
        rows["mixed"] = mixed_rows
    errors = [
        post_json(port, TEXT, MAIN | {"min_p": value}, HTTPStatus.BAD_REQUEST)
        for value in (-0.01, 1.01, "0.2")
    ]
    require(all("min_p" in error["error"]["message"] for error in errors), errors)
    return {
        "wire": cases,
        "transcripts": rows,
        "errors": errors,
        "stop_request": stop,
        "media": check_media(port, log, depth),
        "cancellation": check_cancellation(port, log, width, depth, wanted),
    }


def check_cohort(port: int, rows: Json, wanted: Json) -> tuple[list[list[Json]], list[Json]]:
    other = MAIN | {"seed": 2**63 - 1}
    mixed = [(TEXT, other), (CHAT, EOS), (TEXT, MAIN), (TEXT, MASKED)]
    frames = cohort(port, mixed)
    observed = [transcript(events) for events in frames]
    require(observed[2] == wanted, "Concurrent neighbors changed the same seed")
    require(observed[0]["tokens"] != wanted["tokens"], "Seed fixture did not diverge")
    require(
        observed[1] == rows["natural-eos"] and observed[3] == rows["mask"],
        "Concurrent neighbors changed EOS or mask behavior",
    )
    return frames, observed


def check_against_control(
    rows: Mapping[str, object], control: Mapping[str, object], context: str
) -> None:
    for name, row in rows.items():
        require(row == control[name], f"{context}: changed {name}")


def check_configuration(
    args: argparse.Namespace,
    width: int,
    mode: str,
    depths: Iterable[int],
    flags: Sequence[str] = (),
) -> dict[int, Json]:
    observed = {}
    media_control = None
    for depth in depths:
        output = args.evidence / f"w{width}-{mode}-k{depth}"
        cache_off = ("--prefix-cache-entries", "0", *flags)
        with server(args, output, width, depth, flags=cache_off) as (port, log):
            evidence = run_cases(port, log, width, depth)
        write_json(output / "wire.json", evidence)
        rows = evidence["transcripts"]
        media = evidence["media"]["transcript"]
        if depth:
            require(media == media_control, f"W{width} {mode} K{depth}: changed media")
        else:
            media_control = media
        if width == 1:
            rows = rows | {"media": media}
        if depth:
            check_against_control(rows, observed[0], f"W{width} {mode} K{depth}")
        observed[depth] = rows
        summary = {"depth": depth, "width": width, "mode": mode}
        trace = log.read_bytes()
        graph_steps = len(GRAPH.findall(trace))
        summary["graph_steps"] = graph_steps
        counts = tuple(
            sum(map(int, values)) for values in zip(*COUNTERS.findall(trace), strict=False)
        )
        summary["counters"] = dict(
            zip(("drafted", "accepted", "verified", "replayed"), counts, strict=False)
        )
        if depth:
            require(counts and counts[0] > counts[1] > 0 and counts[3] > 0, summary)
            lanes = max((int(lane) for lane, _ in LANES.findall(trace)), default=0)
            require(lanes >= min(width, 2), f"No expected verifier lanes at W{width} K{depth}")
            for step in trace.split(b"\nbatch width=")[1:]:
                match = LANES.search(step)
                if match and int(match[1]) > 1:
                    require(not GRAPH.search(step), "Multiple verifier lanes replayed a graph")
            summary["concurrent_verifiers"] = lanes
        if mode == "eager" or depth == 0:
            require(bool(graph_steps) == (mode != "eager"), summary)
        print(json.dumps(summary), flush=True)
    return observed


def check_startup(args: argparse.Namespace) -> None:
    cases = [
        (["--mtp-steps", "1"], NO_DEVICE),
        (["--max-active", "5", "--mtp-steps", "1"], NO_DEVICE),
        (["--max-active", "32", "--mtp-k", "4"], NO_DEVICE),
        (["--max-active", "32", "--prefix-cache-entries", "0"], NO_DEVICE),
        (["--max-active", "33", "--mtp-steps", "1"], "--max-active in [1, 32]"),
        (["--max-active", "32", "--mtp-steps", "5"], "--mtp-steps in [0, 4]"),
        (["--prefix-cache-entries", "2"], "Only --prefix-cache-entries 0 is supported"),
        (["--max-active", "1", "--mtp-steps", "1", "--eager"], NO_DEVICE),
        (["--max-active", "4", "--mtp-steps", "4", "--eager", "--batch-cuda-graphs"], NO_DEVICE),
        (["--max-active", "1", "--batch-cuda-graphs"], NO_DEVICE),
    ]
    records = []
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    for flags, diagnostic in cases:
        command = [
            str(args.server),
            "--checkpoint",
            str(args.evidence / "absent"),
            "--max-num-batched-tokens",
            str(TOKEN_BUDGET),
            *flags,
        ]
        result = run_executable(
            command, env=environment, capture_output=True, text=True, timeout=10, check=False
        )
        records.append(
            {
                "command": command,
                "status": result.returncode,
                "expected": diagnostic,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }
        )
        write_json(args.evidence / "startup.json", records)
        require(result.returncode != 0 and diagnostic in result.stderr, records[-1])


def finish_stream(stream: Stream) -> Json:
    stream.open()
    while stream.event() != "[DONE]":
        continue
    require(stream.response.read(1) == b"", "Bytes after [DONE]")
    return transcript(stream.events[:-1])


def checkpoint_prompt() -> list[int]:
    return load_prompt("prefill") * 4


def check_queue_and_reset(args: argparse.Namespace) -> None:
    output = args.evidence / "prefix-queue"
    flags = ("--batch-cuda-graphs", "--lmcache-socket", str(args.lmcache_socket))
    with server(args, output, 2, 0, flags=flags, token_budget=CACHE_BOUNDARY) as (port, _):
        controls = Controls(port, output)
        body = LONG | {"prompt": checkpoint_prompt(), "cache_salt": uuid4().hex}
        baseline = controls.idle("before-cold")[GDN_ENTRIES]
        wanted = transcript(post(port, TEXT, body))
        require(wanted["usage"]["prompt_tokens_details"] == {"cached_tokens": 0}, wanted)
        require(controls.idle("cold-resident")[GDN_ENTRIES] > baseline, "Cold prefix missing")
        with ExitStack() as streams:
            active = [
                streams.enter_context(sampled_stream(port, body | {"max_tokens": 4096}))
                for _ in range(2)
            ]
            for stream in active:
                stream.post()
                first_token(stream, wanted)
            controls.wait_for("active", 2, 0)
            queued, survivor = [streams.enter_context(sampled_stream(port, body)) for _ in range(2)]
            for stream in (queued, survivor):
                stream.post()
            controls.wait_for("busy", 2, 2)
            controls.reset("busy-reset", 409)
            queued.reset()
            controls.wait_for("queued-cancelled", 2, 1)
            for stream in active:
                stream.reset()
            replay = finish_stream(survivor)
            records = [stream.evidence() for stream in [*active, queued, survivor]]
        before = controls.idle("retired")
        controls.reset("idle-reset")
        after = controls.metrics("after-reset")
        replay_after_reset = transcript(post(port, TEXT, body))
        write_json(
            output / "wire.json",
            {
                "streams": records,
                "cold": wanted,
                "survivor": replay,
                "after_reset": replay_after_reset,
            },
        )
        require(before[GDN_ENTRIES] > 0 and after[GDN_ENTRIES] == 0, (before, after))
        for key in ("prompt", "tokens", "text", "finish"):
            require(replay[key] == wanted[key] == replay_after_reset[key], key)
        warm_cache = replay["usage"]["prompt_tokens_details"]["cached_tokens"]
        reset_cache = replay_after_reset["usage"]["prompt_tokens_details"]["cached_tokens"]
        require(warm_cache == CACHE_BOUNDARY and reset_cache == 0, (replay, replay_after_reset))


def check_eager_cache(args: argparse.Namespace) -> None:
    output = args.evidence / "eager-prefix"
    flags = ("--eager", "--lmcache-socket", str(args.lmcache_socket))
    prompt = checkpoint_prompt()
    body = LONG | {"prompt": [*prompt, 31], "cache_salt": uuid4().hex}
    prime = body | {"prompt": prompt, "max_tokens": 1}
    with server(args, output, 1, 4, flags=flags, token_budget=CACHE_BOUNDARY) as (port, log):
        controls = Controls(port, output)
        baseline = controls.idle("before-cold")[GDN_ENTRIES]
        cold_wire = post(port, TEXT, body | {"cache_salt": uuid4().hex})
        cold = transcript(cold_wire)
        offset = log.stat().st_size
        cold_entries = controls.idle("cold-resident")[GDN_ENTRIES]
        require(cold_entries > baseline, (baseline, cold_entries))
        prime_wire = post(port, TEXT, prime)
        prime_entries = controls.idle("prime-resident")[GDN_ENTRIES]
        require(prime_entries > cold_entries, (cold_entries, prime_entries))
        warm_begin = log.stat().st_size
        warm_wire = post(port, TEXT, body)
        warm = transcript(warm_wire)
        warm_end = log.stat().st_size
        media = check_media(port, log, 4)
    write_json(
        output / "wire.json",
        {"cold": cold_wire, "prime": prime_wire, "warm": warm_wire, "media": media},
    )
    for key in ("prompt", "tokens", "text", "finish"):
        require(warm[key] == cold[key], key)
    for row, hits in ((cold, 0), (warm, CACHE_BOUNDARY)):
        require(row["usage"]["prompt_tokens_details"] == {"cached_tokens": hits}, row)
    trace = log.read_bytes()
    require(not GRAPH.search(trace), "Eager cache request replayed a graph")
    for phase in (trace[:offset], trace[warm_begin:warm_end]):
        require(
            any(int(drafted) > 0 for drafted, *_ in COUNTERS.findall(phase)),
            "Cold or warm sampled request did not use MTP",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--eager-cache-only", action="store_true")
    parser.add_argument("--minimum-only", action="store_true")
    parser.add_argument("--minimum-tp", type=int, choices=(1, 2), default=1)
    parser.add_argument("--minimum-baseline", action="store_true")
    parser.add_argument("--lmcache-socket", type=Path)
    args = parser.parse_args()
    if args.eager_cache_only and not args.lmcache_socket:
        parser.error("--lmcache-socket is required for --eager-cache-only")
    args.evidence.mkdir(parents=True)
    if args.minimum_only:
        check_minimum(args)
        return
    check_startup(args)
    if args.eager_cache_only:
        check_eager_cache(args)
        return
    eager_flag = ("--eager",)
    singleton = check_configuration(args, 1, "default", range(5))
    eager = check_configuration(args, 1, "eager", (0, 4), eager_flag)
    for depth in eager:
        require(singleton[depth] == eager[depth], f"Explicit eager changed capacity-one K{depth}")
    depths = (0, 1, 4)
    graph = check_configuration(args, 4, "default", range(5))
    eager = check_configuration(args, 4, "eager", depths, eager_flag)
    for depth in depths:
        require(graph[depth] == eager[depth], f"Default graph/eager K{depth} differs")
    if args.lmcache_socket:
        check_queue_and_reset(args)
        check_eager_cache(args)


if __name__ == "__main__":
    main()
