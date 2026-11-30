"""HTTP and wire witnesses for LMCache route fixtures."""

from __future__ import annotations

import json
import logging
import queue
import struct
import sys
import traceback
from contextlib import closing
from http import HTTPStatus
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from time import monotonic, perf_counter_ns, sleep
from types import SimpleNamespace
from typing import TYPE_CHECKING, TypeVar, cast

from live_controls import PENDING_STORES, PREFIX_HITS, RUNNING, WAITING, parse_metrics
from lmcache_relay import ERASE, LOOKUP, RANK_PUT, RESET, control, key_body, require

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "api-protocols/tests"))
from media import http_routes as http

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from lmcache_relay import Relay

Key = tuple[int, bytes]
NativeResult = tuple[list[int], str, dict[str, object]]
_T = TypeVar("_T")
NAMESPACE = "sglang"
LOGGER = logging.getLogger(__name__)
CACHE_PAGES = 16
CHECKPOINT_SLOTS = 8
PAGE_ROWS = 128
MAX_ACTIVE = 2
MTP_STEPS = 4
PREFIX_STORES = "sglang_cpp:prefix_cache_stores_total"
LMCACHE_METRICS = tuple(
    "sglang_cpp:lmcache_" + name + "_total"
    for name in (
        "io_errors",
        "gqa_restored_tokens",
        "gqa_read_only_tokens",
        "gdn_restored_tokens",
        "draft_restored_rows",
        "lookup_misses",
        "gqa_computed_tokens",
        "gqa_written_tokens",
        "gdn_computed_tokens",
    )
)


def server_options(world: int, relay_path: Path, pages: int, slots: int) -> tuple[str, ...]:
    return (
        "--tp",
        str(world),
        "--max-active",
        str(MAX_ACTIVE),
        "--mtp-steps",
        str(MTP_STEPS),
        "--max-num-batched-tokens",
        "4096",
        "--prefix-gqa-pages",
        str(pages),
        "--prefix-gdn-slots",
        str(slots),
        "--lmcache-socket",
        str(relay_path),
    )


class Witness:
    def __init__(self, port: int, evidence: Path, daemon: Path, relay: Relay) -> None:
        self.port = port
        self.evidence = evidence
        self.daemon = daemon
        self.relay = relay

    def action(self, opcode: int, payload: bytes = b"") -> tuple[int, bytes]:
        return control(self.daemon, NAMESPACE, opcode, payload)

    def get(self, route: str) -> bytes:
        status, _, raw = http.exchange(self.port, route)
        if not (status == HTTPStatus.OK):
            raise AssertionError((route, status, raw))
        return raw

    def pending_stores(self) -> int:
        return parse_metrics(self.get("/metrics").decode(), (PENDING_STORES,))[PENDING_STORES]

    def drain(self) -> None:
        wait_until(lambda: self.pending_stores() == 0, "LMCache stores did not settle")

    def snapshot(self, label: str) -> dict[str, int]:
        self.drain()
        raw = self.get("/metrics")
        (self.evidence / f"{label}.prom").write_bytes(raw)
        names = (RUNNING, WAITING, PREFIX_HITS, *LMCACHE_METRICS, PREFIX_STORES)
        summary = parse_metrics(raw.decode(), names)
        return {
            name.removeprefix("sglang_cpp:lmcache_").removesuffix("_total"): summary[name]
            for name in LMCACHE_METRICS
        }

    def reset(self) -> None:
        self.drain()
        count = len(self.relay.since())
        status, _, body = http.exchange(self.port, "/reset_prefix_cache", {})
        if not (status == HTTPStatus.OK):
            raise AssertionError((status, body))
        if not (json.loads(body) == {"success": True}):
            raise AssertionError((status, body))
        resets = [entry for entry in self.relay.since(count) if entry["opcode"] == RESET]
        if not (len(resets) == 1):
            raise AssertionError(resets)
        if not (resets[0]["status"] == 0):
            raise AssertionError(resets)

    def generate(
        self, label: str, prompt: list[int], *, count: int = 1, **options: object
    ) -> dict[str, object]:
        body = http.native_text(prompt, count) | options
        return http.capture(
            SimpleNamespace(evidence=self.evidence), label, self.port, http.GENERATE, body
        )

    def changes(
        self,
        label: str,
        prompt: list[int],
        cached: int,
        expected: dict[str, int],
        *,
        count: int = 1,
        **options: object,
    ) -> tuple[NativeResult, dict[str, int]]:
        before = self.snapshot(f"{label}-before")
        result = self.generate(label, prompt, count=count, **options)
        outputs = http.native_result(result, prompt, count, cached)
        after = self.snapshot(f"{label}-after")
        delta = {name: after[name] - before[name] for name in before}
        if not (all(amount >= 0 for amount in delta.values())):
            raise AssertionError(delta)
        for name, amount in expected.items():
            if not (delta[name] == amount):
                raise AssertionError((label, name, amount, delta))
        return outputs, delta

    def lookup(self, keys: Sequence[Key], expected: Sequence[int]) -> None:
        payload = struct.pack("!I", len(keys)) + b"".join(map(key_body, keys))
        if not (self.action(LOOKUP, payload) == (0, bytes(expected))):
            raise AssertionError((keys, expected))

    def erase(self, keys: Sequence[Key] | set[Key]) -> None:
        for key in keys:
            if not (self.action(ERASE, key_body(key)) == (0, b"")):
                raise AssertionError(key)
        self.lookup(list(keys), [0] * len(keys))


def backup_under_pressure(
    witness: Witness, label: str, pressure_prompt: list[int]
) -> list[dict[str, object]]:
    """Replace resident state and page entries through ordinary, disjoint requests."""
    names = (PENDING_STORES, RUNNING, WAITING)

    def idle() -> bool:
        values = parse_metrics(witness.get("/metrics").decode(), names)
        return not any(values.values())

    wait_until(idle, f"{label}: initial pressure drain did not settle")
    offset = len(witness.relay.since())
    pressure_rows = CACHE_PAGES // 2 * PAGE_ROWS - 1
    require(len(pressure_prompt) >= pressure_rows)
    checkpoint_rows = http.GDN_CHECKPOINT_TOKENS
    for family, rows, count in (
        ("checkpoint", checkpoint_rows, CHECKPOINT_SLOTS),
        ("page", pressure_rows, 3),
    ):
        requested = pressure_prompt[:rows]
        for index in range(count):
            name = f"{label}-{family}-pressure-{index}"
            result = witness.generate(name, requested, cache_salt=name)
            http.native_result(result, requested, 1, 0)
            wait_until(idle, f"{name}: {family} pressure did not settle")
    events = [entry for entry in witness.relay.since(offset) if entry["opcode"] == RANK_PUT]
    if not (events):
        raise AssertionError(label)
    if not (all(entry["status"] == 0 and entry["forwarded"] for entry in events)):
        raise AssertionError(events)
    return events


def forwarded_transfers(entries: list[dict[str, object]], opcode: int) -> list[dict[str, object]]:
    return [
        entry
        for entry in entries
        if entry["opcode"] == opcode and entry.get("status") == 0 and entry.get("forwarded")
    ]


def transfer_records(
    entries: list[dict[str, object]], opcode: int, family: int
) -> Iterator[tuple[str, Key, dict[str, object]]]:
    for entry in forwarded_transfers(entries, opcode):
        for key, record in zip(entry["keys"], entry["records"], strict=True):
            if key[0] == family:
                yield entry["device"], key, record


def tokens(result: NativeResult) -> tuple[list[int], str]:
    ids, text, _ = result
    return ids, text


class Stream:
    def __init__(
        self, witness: Witness, label: str, prompt: list[int], count: int, **sampling: object
    ) -> None:
        evidence_label = cast("str | None", sampling.pop("evidence_label", None))
        cache_salt = sampling.pop("cache_salt", None)
        self.witness = witness
        self.label = label
        self.evidence_label = evidence_label or label
        self.body = http.native_text(prompt, count) | {"rid": label, "stream": True}
        if cache_salt is not None:
            self.body["cache_salt"] = cache_salt
        self.body["sampling_params"].update(sampling)
        self.events = queue.Queue()
        self.thread = Thread(target=self.read)
        self.thread.start()

    def read(self) -> None:
        try:
            self.capture()
        except Exception as error:
            LOGGER.debug("Could not read %s stream", self.label, exc_info=error)
            self.events.put(error)

    def capture(self) -> None:
        path = self.witness.evidence / f"{self.evidence_label}.sse"
        with (
            path.open("wb") as raw,
            closing(HTTPConnection("127.0.0.1", self.witness.port, timeout=90)) as session,
        ):
            session.request("POST", http.GENERATE, json.dumps(self.body), http.HEADERS)
            with session.getresponse() as response:
                if not (response.status == HTTPStatus.OK):
                    raise AssertionError((response.status, response.read()))
                require(response.headers.get_content_type() == "text/event-stream")
                for line in iter(response.readline, b""):
                    raw.write(line)
                    if line.startswith(b"data: "):
                        body = line[6:].strip()
                        value = "[DONE]" if body == b"[DONE]" else json.loads(body)
                        self.events.put((perf_counter_ns(), value))
        self.events.put(None)

    def event(self, timeout: float = 10) -> tuple[int, str | dict[str, object]]:
        record = self.events.get(timeout=timeout)
        if isinstance(record, Exception):
            raise record
        if not (record is not None):
            raise AssertionError((self.label, "unexpected EOF"))
        return record

    def progress(self, after: int = 0) -> tuple[int, int]:
        deadline = monotonic() + 5
        while (remaining := deadline - monotonic()) > 0:
            instant, frame = self.event(remaining)
            if frame == "[DONE]":
                raise AssertionError((self.label, "completed before demonstrating progress"))
            if "meta_info" not in frame:
                raise AssertionError(frame)
            if instant > after and frame["output_ids"] and not frame["meta_info"]["finish_reason"]:
                return instant, len(frame["output_ids"])
        raise TimeoutError(f"No stream progress from {self.label}")

    def abort(self, *, require_empty: bool = True) -> dict[str, object]:
        status, _, raw = http.exchange(self.witness.port, "/abort_request", {"rid": self.label})
        if not (status == HTTPStatus.OK):
            raise AssertionError((status, raw))
        if require_empty and raw:
            raise AssertionError((status, raw))
        result = self.finish()
        if not (result["meta_info"]["finish_reason"]["type"] == "abort"):
            raise AssertionError(result)
        return result

    def finish(self, terminal_after: int = 0) -> dict[str, object]:
        deadline = monotonic() + 90
        while True:
            instant, frame = self.event(max(0.001, deadline - monotonic()))
            if (
                frame == "[DONE]" or frame["meta_info"]["finish_reason"]
            ) and instant <= terminal_after:
                raise AssertionError((self.label, "terminal before the held lease was released"))
            if frame == "[DONE]":
                break
        self.thread.join(5)
        require(not self.thread.is_alive())
        require(self.events.get(timeout=1) is None)
        raw = (self.witness.evidence / f"{self.evidence_label}.sse").read_bytes()
        frames = http.stream_frames(raw)
        last = frames[-1]
        require(
            all(
                last["output_ids"][: len(frame["output_ids"])] == frame["output_ids"]
                and frame["meta_info"]["finish_reason"] is None
                for frame in frames[:-1]
            )
        )
        return last


def wait_until(predicate: Callable[[], _T], message: str) -> _T:
    deadline = monotonic() + 5
    while monotonic() < deadline:
        result = predicate()
        if result:
            return result
        sleep(0.01)
    raise AssertionError(message)


def capture_case(
    report: dict[str, object],
    failures: dict[str, str],
    name: str,
    check: Callable[..., object],
    *args: object,
) -> None:
    try:
        report[name] = check(*args)
    except Exception:
        failures[name] = traceback.format_exc()
        LOGGER.exception("Route check failed: %s", name)
