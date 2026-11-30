"""Verify exact GDN anchors, cancellation and reset while CPU backups pin slots."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from http import HTTPStatus
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter_ns, sleep
from typing import TYPE_CHECKING

from lmcache_relay import GDN, RANK_PUT, RESET, Relay
from pool_routes import (
    RUNNING,
    WAITING,
    Stream,
    daemon,
    delta,
    generate,
    get_devices,
    helpers,
    http,
    observe,
    rows,
    settle,
    terminate,
    tokens,
)

if TYPE_CHECKING:
    from lmcache_relay import Barrier
    from lmcache_route_helpers import Witness
    from pool_routes import Output

ENDPOINTS = (1088, 2112, 3136)
WARM = 128
OTHER_WARM = 192
PREFILL = re.compile(rb"^batch prefill_rows=([0-9,]+) workspace_bytes=", re.MULTILINE)
PUBLISHED = "lmcache_prefill_checkpoints_published_total"
PLANNED = "lmcache_prefill_checkpoints_planned_total"
DECLINED = "lmcache_prefill_checkpoints_declined_total"
FAILED = "prefix_backups_failed_total"
SLOTS = 2


def wait_for_rows(log: Path, offset: int, expected: int) -> None:
    deadline = monotonic() + 10
    while monotonic() < deadline:
        with log.open("rb") as stream:
            stream.seek(offset)
            groups = PREFILL.findall(stream.read())
        done = sum(int(count) for group in groups for count in group.split(b","))
        if done >= expected:
            assert done == expected, (done, expected)
            return
        sleep(0.02)
    raise AssertionError(("Prefill did not stop at the blocked anchor", expected, done))


def cancel_at_anchor(
    pending: Stream, log: Path, offset: int, warmed: dict[str, int]
) -> tuple[Stream, int, dict[str, int]]:
    witness = pending.witness
    blocked = ENDPOINTS[0] - 1
    wait_for_rows(log, offset, blocked)
    midpoint = observe(witness, "held-at-anchor")
    assert midpoint["lmcache_pending_stores"] == 1, midpoint
    assert pending.events.empty(), "Blocked request completed with its anchor unavailable"
    assert delta(warmed, midpoint, PLANNED) == len(ENDPOINTS), midpoint
    assert delta(warmed, midpoint, PUBLISHED) == 0, midpoint
    assert delta(warmed, midpoint, DECLINED) == 0, midpoint
    cancelled = pending.abort(require_empty=False)
    assert not cancelled["output_ids"], cancelled
    offset = log.stat().st_size
    retry = Stream(witness, "exact-after-cancel", rows(ENDPOINTS[-1]), 1, cache_salt="retry")
    wait_for_rows(log, offset, blocked)
    assert retry.events.empty(), "Retry completed before the backup was released"
    return retry, offset, midpoint


def run_case(
    witness: Witness, log: Path, slots: int, world: int, expected: Output
) -> dict[str, object]:
    prompt = rows(ENDPOINTS[-1])
    drop = slots == 1
    witness.reset()
    before = settle(witness, "before-warm")
    gate = witness.relay.arm(RANK_PUT, get_devices(world)[-1], endpoint=WARM, drop=drop)
    try:
        warm = generate(witness, "held-warm", rows(WARM), 0, cache_salt="held")
        if slots > 1:
            generate(witness, "other-warm", rows(OTHER_WARM), 0, cache_salt="other")
        held = gate.wait()
        assert held["status"] == 0, held
        assert not held.get("forwarded"), held
        warmed = observe(witness, "after-warm")
        assert delta(before, warmed, PUBLISHED) == slots, warmed
        offset = log.stat().st_size
        pending = Stream(witness, "exact-under-pressure", prompt, 1, cache_salt="long")
        blocked = ENDPOINTS[slots - 1] - 1
        if drop:
            pending, offset, midpoint = cancel_at_anchor(pending, log, offset, warmed)
            result = None
        else:
            hit = generate(witness, "held-slot-hit", rows(WARM), WARM, cache_salt="held")
            assert hit == warm, (hit, warm)
            result = pending.finish()
            midpoint = observe(witness, "finished-with-backup-held")
            assert midpoint["lmcache_pending_stores"] == 1, midpoint
            assert delta(warmed, midpoint, PUBLISHED) == len(ENDPOINTS), midpoint
            assert not gate.finished.is_set(), held
    finally:
        released = perf_counter_ns()
        gate.release.set()
    assert gate.finished.wait(5), held
    if result is None:
        result = pending.finish(terminal_after=released)
    actual = tokens(http.native_result(result, prompt, 1, 0))
    with log.open("rb") as stream:
        stream.seek(offset)
        chunks = [sum(map(int, group.split(b","))) for group in PREFILL.findall(stream.read())]
    prefill = [chunk for chunk in chunks if chunk]
    spacing = ENDPOINTS[1] - ENDPOINTS[0]
    expected_chunks = [blocked, *([spacing] * (len(ENDPOINTS) - slots)), 1]
    if not drop and prefill[:1] == [ENDPOINTS[0] - 1]:
        expected_chunks[:1] = [ENDPOINTS[0] - 1, blocked - ENDPOINTS[0] + 1]
    assert prefill == expected_chunks, chunks
    assert actual == expected, (actual, expected)
    after = settle(witness, "after-pressure")
    assert delta(warmed, after, PUBLISHED) == len(ENDPOINTS), after
    assert delta(warmed, after, DECLINED) == 0, after
    assert delta(warmed, after, FAILED) == int(drop), after
    return {
        "before": warmed,
        "held": midpoint,
        "after": after,
        "rows_at_wait": blocked,
        "prefill_chunks": prefill,
        "generated": actual[0],
        "failed_reply": drop,
        "cancelled_during_hold": drop,
    }


def kill_daemon(pid: int) -> None:
    os.kill(pid, signal.SIGKILL)
    helpers.wait_until(
        lambda: os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG),
        "Original daemon did not exit",
    )


def drain_reset(witness: Witness, gates: tuple[Barrier, Barrier], crashed: int | None) -> None:
    route = "/reset_prefix_cache"
    relay_offset = len(witness.relay.since())
    with ThreadPoolExecutor(max_workers=2) as executor:
        resets = {executor.submit(http.exchange, witness.port, route, {}) for _ in range(2)}
        try:
            rejected, outstanding = wait(resets, timeout=5, return_when=FIRST_COMPLETED)
            assert len(rejected) == len(outstanding) == 1, (rejected, outstanding)
            status, _, body = rejected.pop().result()
            assert status == HTTPStatus.CONFLICT, (status, body)
            assert witness.pending_stores() == len(gates)
            reset = outstanding.pop()
            assert not any(entry["opcode"] == RESET for entry in witness.relay.since(relay_offset))
            if crashed is not None:
                kill_daemon(crashed)
            else:
                gates[1].release.set()
                assert gates[1].finished.wait(5)
                helpers.wait_until(
                    lambda: witness.pending_stores() == 1, "First STORE did not drain"
                )
                assert not reset.done()
                assert not gates[0].finished.is_set()
                assert not any(
                    entry["opcode"] == RESET for entry in witness.relay.since(relay_offset)
                )
        finally:
            for gate in gates:
                gate.release.set()
        status, _, body = reset.result(timeout=10)
    assert all(gate.finished.wait(5) for gate in gates)
    reset_frames = [
        entry for entry in witness.relay.since(relay_offset) if entry["opcode"] == RESET
    ]
    if crashed is not None:
        assert status == HTTPStatus.SERVICE_UNAVAILABLE, (status, body)
        assert b"LMCache namespace reset was not acknowledged" in body, body
        assert not reset_frames, reset_frames
    else:
        assert status == HTTPStatus.OK, (status, body)
        assert json.loads(body) == {"success": True}, body
        assert len(reset_frames) == 1, reset_frames
        assert reset_frames[0]["status"] == 0, reset_frames


def reset_case(witness: Witness, log: Path, world: int, daemon_pid: int, *, crash: bool) -> None:
    side = get_devices(world)[-1]
    endpoints = WARM, OTHER_WARM
    gates = (
        witness.relay.arm(RANK_PUT, side, endpoint=endpoints[0], drop=crash),
        witness.relay.arm(RANK_PUT, side, endpoint=endpoints[1], drop=crash),
    )
    try:
        before = settle(witness, "before")
        expected = generate(witness, "hold-first", rows(endpoints[0]), 0, cache_salt="first")
        generate(witness, "hold-second", rows(endpoints[1]), 0, cache_salt="second")
        offset = log.stat().st_size
        pending = Stream(witness, "waiting-for-slot", rows(ENDPOINTS[-1]), 1, cache_salt="wait")
        for endpoint, gate in zip(endpoints, gates, strict=True):
            entry = gate.wait()
            assert entry["daemon_pid"] == daemon_pid, entry
            assert entry["status"] == 0, entry
            assert [(record["family"], record["endpoint"]) for record in entry["records"]] == [
                (GDN, endpoint)
            ], entry
            assert not entry.get("forwarded"), entry
        wait_for_rows(log, offset, ENDPOINTS[0] - 1)
        assert pending.events.empty()
        cancelled = pending.abort(require_empty=False)
        assert not cancelled["output_ids"], cancelled

        def idle() -> bool:
            values = observe(witness, "both-held")
            return not (
                values[RUNNING.removeprefix("sglang_cpp:")]
                or values[WAITING.removeprefix("sglang_cpp:")]
            )

        helpers.wait_until(idle, "Cancelled request did not leave the queue")
        drain_reset(witness, gates, daemon_pid if crash else None)
    finally:
        for gate in gates:
            gate.release.set()
    after = settle(witness, "reset")
    assert delta(before, after, "prefix_backups_started_total") == len(gates), after
    assert delta(before, after, "prefix_backups_completed_total") == (0 if crash else len(gates)), (
        after
    )
    assert delta(before, after, "prefix_backups_failed_total") == (len(gates) if crash else 0), (
        after
    )
    actual = generate(witness, "after-reset", rows(endpoints[0]), 0, cache_salt="first")
    assert actual == expected, (actual, expected)


def lifecycle(args: argparse.Namespace, evidence: Path) -> None:
    for crash in (False, True):
        args.evidence = evidence / ("daemon-killed" if crash else "live-daemon")
        args.evidence.mkdir(parents=True)
        with TemporaryDirectory(prefix="sglang-reset.", dir="/tmp") as directory:
            relay_path = Path(directory) / "relay.sock"
            with (
                daemon(args, Path(directory), memory_gib=4) as (socket, pid),
                Relay(relay_path, socket) as relay,
                http.server_process(
                    args, "lifecycle", *helpers.server_options(args.tp, relay_path, 64, SLOTS)
                ) as (port, log, process),
            ):
                witness = helpers.Witness(port, args.evidence, socket, relay)
                reset_case(witness, log, args.tp, pid, crash=crash)
                terminate(process)
                (args.evidence / "relay.json").write_text(
                    json.dumps(relay.since(), default=bytes.hex) + "\n"
                )
                (args.evidence / "relay-errors.json").write_text(json.dumps(relay.errors) + "\n")
                if crash:
                    assert relay.errors
                    assert all("Connection refused" in error for error in relay.errors), (
                        relay.errors
                    )
                else:
                    assert not relay.errors, relay.errors
    print("Two held GDN STOREs drained on reset and daemon death")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "checkpoint", "evidence"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--tp", type=int, choices=(1, 2), required=True)
    parser.add_argument("--lifecycle-only", action="store_true")
    args = parser.parse_args()
    evidence = args.evidence
    evidence.mkdir(parents=True)
    if args.lifecycle_only:
        lifecycle(args, evidence)
        return
    with TemporaryDirectory(prefix="sglang-anchors.", dir="/tmp") as directory:
        relay_path = Path(directory) / "relay.sock"
        with (
            daemon(args, Path(directory), memory_gib=4) as (socket, _),
            Relay(relay_path, socket) as relay,
        ):
            options = helpers.server_options(args.tp, relay_path, 64, 2)
            off = (*options, "--prefix-cache-entries", "0")
            with http.server_process(args, "cache-off", *off) as (port, _, process):
                witness = helpers.Witness(port, evidence, socket, relay)
                expected = generate(witness, "cache-off-exact", rows(ENDPOINTS[-1]), 0)
                terminate(process)
            report = {}
            for slots in (1, 2):
                args.evidence = evidence / f"slots-{slots}"
                args.evidence.mkdir()
                options = helpers.server_options(args.tp, relay_path, 64, slots)
                with http.server_process(args, "pressure", *options) as (port, log, process):
                    witness = helpers.Witness(port, args.evidence, socket, relay)
                    report[slots] = run_case(witness, log, slots, args.tp, expected)
                    terminate(process)
            assert not relay.errors, relay.errors
            (evidence / "run.json").write_text(json.dumps(report, indent=2) + "\n")
            (evidence / "relay.json").write_text(
                json.dumps(relay.since(), default=bytes.hex) + "\n"
            )


if __name__ == "__main__":
    main()
