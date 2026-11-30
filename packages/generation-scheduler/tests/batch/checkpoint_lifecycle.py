"""Exercise resident checkpoint anchors and real K4 session continuation on a reserved B200."""

from __future__ import annotations

import argparse
import json
import re
import socket
import struct
import sys
from contextlib import closing
from http import HTTPStatus
from http.client import HTTPConnection
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "model-qwen/tests"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "api-protocols/tests"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "sequence-cache/tests/prefix"))
from checkpoint_prompts import load_prompt
from live_controls import GDN_ENTRIES, Controls
from media import http_routes as http

if TYPE_CHECKING:
    from typing import Unpack


class TurnOptions(TypedDict, total=False):
    stream: bool
    stop: list[str]


FIRST_ANCHOR_DISTANCE = 1024
SESSION_CAPACITY = 24576
K4_PACKET = (4, 5)
MIN_ACCEPTED_ROWS = 3
MIN_STOP_LENGTH = 2
BRANCH_TOKEN = 31
GQA_ROWS = "sglang_cpp:prefix_gqa_resident_tokens_total"
DRAFT_ROWS = "sglang_cpp:prefix_cache_draft_cached_rows_total"
DECLINED = "sglang_cpp:prefix_prefill_checkpoints_declined_total"
PREFILL = re.compile(rb"(?m)^batch prefill_rows=([\d,]+) workspace_bytes=")
PACKET = re.compile(rb"(?m)^batch mtp slot=\d+ drafted=(\d+) accepted=(\d+) verified=(\d+)")


def settled(cache: Controls, label: str, expected: float | None = None) -> dict[str, float]:
    metrics = cache.idle(label)
    if expected is not None:
        assert metrics[GDN_ENTRIES] == expected, (label, expected, metrics)
    assert metrics[DECLINED] == 0, (label, metrics)
    return metrics


def reset(cache: Controls, label: str) -> None:
    settled(cache, f"{label}-before-reset")
    cache.reset(f"{label}-reset")
    settled(cache, f"{label}-after-reset", 0)


def generate(
    args: argparse.Namespace, port: int, label: str, body: dict[str, Any]
) -> dict[str, Any]:
    raw = http.capture(args, label, port, http.GENERATE, body)
    if not body.get("stream"):
        return raw
    *partial, last = http.stream_frames(raw)
    assert all(frame["meta_info"]["finish_reason"] is None for frame in partial)
    assert all(
        last["output_ids"][: len(frame["output_ids"])] == frame["output_ids"] for frame in partial
    )
    return last


def snapshot_steps(args: argparse.Namespace, log: Path, label: str, offset: int) -> bytes:
    trace = log.read_bytes()[offset:]
    (args.evidence / f"{label}.batch.log").write_bytes(trace)
    return trace


def open_session(args: argparse.Namespace, port: int, session: str) -> None:
    reply = http.capture(
        args,
        f"open-{session}",
        port,
        "/open_session",
        {"session_id": session, "capacity_of_str_len": SESSION_CAPACITY},
    )
    assert reply == session, reply


def turn(
    ids: list[int],
    session: str,
    rid: str,
    budget: int,
    parent: str | None = None,
    **options: Unpack[TurnOptions],
) -> dict[str, Any]:
    stream = options.pop("stream", False)
    body = http.native_text(ids, budget)
    body["sampling_params"].update(options)
    params = {"id": session}
    if parent is not None:
        params["rid"] = parent
    return body | {"rid": rid, "session_params": params, "stream": stream}


def check_session_branches(
    args: argparse.Namespace, cache: Controls, log: Path, prompt: list[int]
) -> None:
    port = cache.port
    reset(cache, "session")
    open_session(args, port, "session")
    before = settled(cache, "session-before")[GDN_ENTRIES]
    start = log.stat().st_size
    body = turn(prompt, "session", "session-parent", 128, stream=True)
    parent = generate(args, port, "session-parent", body)
    output, _, _ = http.native_result(parent, prompt, 128, 0)
    resident = settled(cache, "session-after-done", before + 1)
    trace = snapshot_steps(args, log, "session-parent", start)
    assert b"batch width=1 decode=1 request_bytes=0\n" in trace, trace
    assert any((int(draft), int(rows)) == K4_PACKET for draft, _, rows in PACKET.findall(trace))
    replay = generate(args, port, "session-raw-replay", http.native_text(prompt, 128))
    replay_ids, _, _ = http.native_result(replay, prompt, 128, len(prompt))
    assert replay_ids == output, (replay_ids, output)
    settled(cache, "session-after-replay", resident[GDN_ENTRIES])
    for branch, suffix in (("a", [13, 220, 32]), ("b", [11, 220, 33])):
        label = f"session-branch-{branch}"
        body = turn(suffix, "session", label, 8, "session-parent", stream=branch == "a")
        assembled = prompt + output + suffix
        before = settled(cache, f"before-cache-{branch}")
        start = log.stat().st_size
        resumed = generate(args, port, label, body)
        resumed_ids, _, _ = http.native_result(resumed, assembled, 8, len(prompt))
        after = settled(cache, f"after-cache-{branch}", before[GDN_ENTRIES] + 1)
        trace = snapshot_steps(args, log, label, start)
        rows = sum(sum(map(int, group.split(b","))) for group in PREFILL.findall(trace))
        assert rows == len(assembled) - len(prompt), trace
        committed = len(prompt) + len(output) - 1
        assert after[GQA_ROWS] - before[GQA_ROWS] == committed + (branch == "b"), (before, after)
        assert after[DRAFT_ROWS] - before[DRAFT_ROWS] == committed - 1, (before, after)
        cold = generate(
            args,
            port,
            f"{label}-cold",
            http.native_text(assembled) | {"cache_salt": f"cold-{branch}"},
        )
        http.native_result(cold, assembled, 8, 0)
        assert resumed_ids == cold["output_ids"], (resumed_ids, cold["output_ids"])


def prefill_anchors(rows: int) -> list[int]:
    end = http.gdn_checkpoint_rows(rows)
    distances = (1 << k for k in range(10, end.bit_length()))
    return [end, *(end - distance for distance in distances if distance < end)] if end else []


def sparse_prefill(args: argparse.Namespace, cache: Controls, base: list[int]) -> None:
    branch_token = 31
    port = cache.port
    for p, g in (
        (FIRST_ANCHOR_DISTANCE, 1),
        (FIRST_ANCHOR_DISTANCE + 1, 1),
        (3137, 8),
        (8193, 1),
        (16385, 1),
    ):
        label = f"anchors-{p}-{g}"
        reset(cache, label)
        open_session(args, port, label)
        before = settled(cache, f"{label}-before")[GDN_ENTRIES]
        prompt = base[:p]
        parent = generate(args, port, label, turn(prompt, label, label, g))
        output, _, _ = http.native_result(parent, prompt, g, 0)
        anchors = prefill_anchors(p)
        settled(cache, f"{label}-after", before + len(anchors))
        suffix = [branch_token if output[-1] != branch_token else 32]
        child = generate(
            args, port, f"{label}-child", turn(suffix, label, label + "-child", 1, label)
        )
        http.native_result(child, prompt + output + suffix, 1, anchors[0])
        for cutoff in anchors[1:]:
            off_branch = [*prompt[:cutoff], branch_token if prompt[cutoff] != branch_token else 32]
            branch = generate(
                args, port, f"{label}-boundary-{cutoff}", http.native_text(off_branch, 1)
            )
            http.native_result(branch, off_branch, 1, cutoff)


def abort_turn(
    args: argparse.Namespace, cache: Controls, log: Path, prompt: list[int], *, disconnect: bool
) -> None:
    port = cache.port
    key = "disconnect" if disconnect else "abort"
    open_session(args, port, key)
    before = settled(cache, f"{key}-before")[GDN_ENTRIES]
    job = turn(prompt, key, key, 1024, stream=True) | {"cache_salt": key}
    with closing(HTTPConnection("127.0.0.1", port, timeout=90)) as connection:
        connection.connect()
        transport = connection.sock
        transport.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        connection.request("POST", http.GENERATE, json.dumps(job), http.HEADERS)
        with connection.getresponse() as response:
            assert response.status == HTTPStatus.OK
            assert response.headers.get_content_type() == "text/event-stream"
            line = response.readline()
            while not line.startswith(b"data: "):
                assert line, "EOF before native output"
                line = response.readline()
            frame = json.loads(line[6:])
            assert frame["output_ids"], frame
            assert frame["meta_info"]["finish_reason"] is None, frame
            (args.evidence / f"{key}-first.sse").write_bytes(line)
            offset = log.stat().st_size
            if disconnect:
                transport.close()
            else:
                status, _, body = http.exchange(port, "/abort_request", {"rid": key})
                assert status == HTTPStatus.OK, (status, body)
                assert not body, (status, body)
                raw = line + response.read()
                (args.evidence / "abort-terminal.sse").write_bytes(raw)
                assert http.stream_frames(raw)[-1]["meta_info"]["finish_reason"]["type"] == "abort"
    http.wait_retired(log, offset)
    settled(cache, f"{key}-after", before + len(prefill_anchors(len(prompt))))
    child = turn([31], key, f"{key}-child", 1, key)
    error = http.capture(args, f"{key}-unusable-parent", port, http.GENERATE, child, status=400)
    assert "Invalid request session id" in error["error"]["message"], error
    probe = http.native_text(prompt + frame["output_ids"] + [31], 1) | {"cache_salt": key}
    reply = generate(args, port, f"{key}-unusable-checkpoint", probe)
    http.native_result(reply, probe["input_ids"], 1, http.gdn_checkpoint_rows(len(prompt)))


def stop_matches(prefixes: list[str]) -> dict[int, str]:
    matches = {}
    for count in (3, 4):
        text, previous = prefixes[count - 1], prefixes[count - 2]
        stop = text[-12:]
        assert len(stop) >= MIN_STOP_LENGTH, prefixes
        assert stop not in previous, prefixes
        assert text.startswith(previous), prefixes
        matches[count] = stop
    return matches


def mid_packet_stop(
    args: argparse.Namespace, cache: Controls, log: Path, prompt: list[int]
) -> None:
    port = cache.port
    reset(cache, "stop")
    offset = log.stat().st_size
    baseline = generate(args, port, "stop-baseline", http.native_text(prompt, 12))
    ids, _, _ = http.native_result(baseline, prompt, 12, 0)
    baseline_trace = snapshot_steps(args, log, "stop-baseline", offset)
    draft, accepted, rows = map(int, PACKET.findall(baseline_trace)[0])
    assert (draft, rows) == K4_PACKET, baseline_trace
    assert accepted >= MIN_ACCEPTED_ROWS, baseline_trace
    prefixes = http.capture(
        args,
        "stop-pieces",
        port,
        "/detokenize",
        {"tokens": [ids[:n] for n in range(1, 5)], "skip_special_tokens": False},
    )["text"]
    matches = stop_matches(prefixes)

    for count, other in ((4, 3), (3, 4)):
        session = f"stop-{count}"
        stop = matches[count]
        open_session(args, port, session)
        before = settled(cache, f"{session}-before")[GDN_ENTRIES]
        offset = log.stat().st_size
        parent = turn(
            prompt, session, f"{session}-parent", 12, stream=True, stop=[stop, matches[other]]
        ) | {"cache_salt": session}
        final = generate(args, port, f"{session}-mid-packet", parent)
        assert final["output_ids"] == ids[:count], final
        assert final["meta_info"]["finish_reason"] == {"type": "stop", "matched": stop}, final
        visible = prefixes[count - 1].split(stop, 1)[0]
        assert final["text"] == visible, final
        assert final["meta_info"]["completion_tokens"] == count, final
        before_child = settled(cache, f"{session}-after", before + 1)
        trace = snapshot_steps(args, log, f"{session}-mid-packet", offset)
        (packet,) = PACKET.findall(trace)
        assert tuple(map(int, packet)) == (4, count - 1, 5), trace

        suffix = [BRANCH_TOKEN if ids[count] != BRANCH_TOKEN else 32]
        child = turn(suffix, session, f"{session}-child", 8, f"{session}-parent", stream=True) | {
            "cache_salt": session
        }
        offset = log.stat().st_size
        reply = generate(args, port, f"{session}-continuation", child)
        assembled = prompt + ids[:count] + suffix
        resumed, _, _ = http.native_result(reply, assembled, 8, len(prompt))
        after_child = settled(cache, f"{session}-after-child", before + 2)
        trace = snapshot_steps(args, log, f"{session}-continuation", offset)
        rows = sum(sum(map(int, group.split(b","))) for group in PREFILL.findall(trace))
        assert rows == len(assembled) - len(prompt), trace
        committed = len(prompt) + count - 1
        assert after_child[GQA_ROWS] - before_child[GQA_ROWS] == committed, after_child
        assert after_child[DRAFT_ROWS] - before_child[DRAFT_ROWS] == committed - 1, after_child
        cold = generate(
            args,
            port,
            f"{session}-continuation-cold",
            http.native_text(assembled) | {"cache_salt": f"cold-{session}"},
        )
        cold_ids, _, _ = http.native_result(cold, assembled, 8, 0)
        assert resumed == cold_ids, (resumed, cold_ids)

        rejected = http.native_text(prompt + ids[:6] + [33], 1) | {"cache_salt": session}
        reply = generate(args, port, f"{session}-past-cutoff", rejected)
        http.native_result(reply, rejected["input_ids"], 1, len(prompt))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    args.evidence.mkdir()
    prompt = load_prompt("checkpoint")
    prefill_fixture = Path(__file__).resolve().parents[1] / "fixtures/prefill_prompt.json"
    prefill = json.loads(prefill_fixture.read_bytes())
    with http.serve(args, "checkpoint-lifecycle") as (port, log):
        http.server_policy(args, port, "default", enabled=True)
        cache = Controls(port, args.evidence)
        check_session_branches(args, cache, log, prompt)
        sparse_prefill(args, cache, prefill * 9)
        abort_turn(args, cache, log, prompt, disconnect=False)
        abort_turn(args, cache, log, prefill * 4 + [31], disconnect=True)
        mid_packet_stop(args, cache, log, prompt)
        settled(cache, "lifecycle-complete")
    print("Exact resident GDN anchors, cancellation, and K4 session continuation passed.")


if __name__ == "__main__":
    main()
