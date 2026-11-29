"""Trace only the max-active=1 native worker's SSE sendto calls on Linux."""

from __future__ import annotations

import json
import re
import sys
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from shutil import which
from time import monotonic_ns, time_ns
from typing import TYPE_CHECKING

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "api-protocols/tests"))
from media import http_routes as http

if TYPE_CHECKING:
    from argparse import Namespace
    from collections.abc import Generator

MAX_REALTIME_OFFSET_CHANGE_NS = 1_000_000


@contextmanager
def traced_worker(args: Namespace, relay_path: Path) -> Generator[tuple[int, Path], None, None]:
    strace = which("strace")
    if strace is None:
        raise FileNotFoundError("strace")

    prefix = args.evidence.resolve() / "single-slot.sendto"
    detached_sendto_trace = (
        str(Path(strace).resolve()),
        "-D",
        "-ff",
        "--seccomp-bpf",
        "-qq",
        "-s",
        "4096",
        "-e",
        "trace=sendto",
        "--absolute-timestamps=unix,ns",
        "--syscall-times=ns",
        "-o",
        str(prefix),
    )
    before = time_ns() - monotonic_ns()
    with http.server_process(
        args,
        "single-slot",
        "--lmcache-socket",
        str(relay_path),
        "--max-active",
        "1",
        command_prefix=detached_sendto_trace,
    ) as (port, _, _):
        yield port, prefix
    if abs(time_ns() - monotonic_ns() - before) >= MAX_REALTIME_OFFSET_CHANGE_NS:
        raise AssertionError("Realtime clock offset changed")


def terminal_times(prefix: Path, label: str) -> tuple[int, int]:
    calls = []
    request_id = json.dumps('"id":"' + label + '"')[1:-1]
    terminal = r"\"finish_reason\":{"
    for path in prefix.parent.glob(prefix.name + ".*"):
        for line in path.read_text().splitlines():
            if request_id not in line or terminal not in line or "data: " not in line:
                continue
            sent = re.fullmatch(
                r'(\d+\.\d+) sendto\(\d+, ".*", (\d+), MSG_NOSIGNAL, '
                r"NULL, 0\) += (\d+) <(\d+\.\d+)>",
                line,
            )
            if not (sent and sent[2] == sent[3]):
                raise AssertionError((label, line))
            start = int(Decimal(sent[1]) * 10**9)
            duration = int(Decimal(sent[4]) * 10**9)
            calls.append((start, start + duration))
    (call,) = calls
    return call


def require_deferred_send(label: str, start: int, opened: int) -> None:
    if not (start > opened):
        raise AssertionError((label, "terminal send preceded STORE barrier release", start, opened))
