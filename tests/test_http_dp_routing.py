from __future__ import annotations

import http.client
import json
import re
import socket
import struct
import time
from contextlib import ExitStack, closing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import pytest
from live_http import HTTP_OK
from test_http_api_contract import HTTP_BAD_REQUEST, HTTP_CONFLICT, live_client

if TYPE_CHECKING:
    from live_http import ApiClient

RANKS = range(4)
METRIC = re.compile(
    r"^sglang_cpp:dep_(routed_total|admitted_total|cancelled_active_total|active|waiting)"
    r'\{dp_rank="(\d+)"\} (\d+)$',
    re.MULTILINE,
)
NATIVE = {"text": "The capital of Spain is", "sampling_params": {"max_new_tokens": 1}}
STREAM_TOKENS = 4096
DRAIN_SECONDS = 10
Counters = dict[str, list[int]]


@dataclass(frozen=True)
class Gateway:
    client: ApiClient
    backends: tuple[ApiClient, ...]
    model: str

    def chat(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": "List the integers from 0 in order."}],
            "max_completion_tokens": 1,
            "ignore_eos": True,
        }


@pytest.fixture(scope="module")
def gateway() -> Gateway:
    client = live_client()
    info = client.native_info()
    if info["dp_size"] == 1:
        pytest.skip("Requires a multi-rank gateway")
    assert info["dp_size"] == len(RANKS)
    backends = tuple(client.backend(rank, info["dp_size"]) for rank in RANKS)
    return Gateway(client, backends, info["served_model_name"])


def _snapshot(client: ApiClient) -> Counters:
    response = client.request("GET", "/metrics")
    assert response.status == HTTP_OK, response.body
    metrics: dict[str, dict[int, int]] = {}
    for key, rank, value in METRIC.findall(response.body):
        metrics.setdefault(key, {})[int(rank)] = int(value)
    return {key: [values[rank] for rank in RANKS] for key, values in metrics.items()}


def _expect_empty_prefill(body: str) -> None:
    metric = "sglang_cpp:dep_pending_prefill_rows"
    expected = [f'{metric}{{dp_rank="{rank}"}} 0' for rank in RANKS]
    lines = body.splitlines()
    assert f"# TYPE {metric} gauge" in lines
    assert sorted(line for line in lines if not line.startswith("#")) == expected


def _expect_decode_only(gateway: Gateway) -> None:
    for client in (gateway.client, *gateway.backends):
        response = client.request("GET", "/metrics/dep_prefill")
        assert response.status == HTTP_OK, response.body
        _expect_empty_prefill(response.body)


def test_idle_prefill_connections_release_admission(gateway: Gateway) -> None:
    with ExitStack() as scope:
        connections = []
        for backend in gateway.backends:
            address = backend.base_url.removeprefix("http://")
            conn = scope.enter_context(closing(http.client.HTTPConnection(address, timeout=5)))
            conn.connect()
            connections.append((conn, conn.sock))
        for _ in range(3):
            for conn, peer in connections:
                conn.request("GET", "/metrics/dep_prefill")
                with conn.getresponse() as response:
                    assert response.status == HTTP_OK
                    assert not response.will_close
                    _expect_empty_prefill(response.read().decode())
                assert conn.sock is peer
            time.sleep(0.1)
        deadline = time.monotonic() + DRAIN_SECONDS
        while gateway.client.ok_json("GET", "/_runtime")["active_requests"]:
            assert time.monotonic() < deadline
            time.sleep(0.05)
        for conn, peer in connections:
            conn.request("GET", "/ready")
            with conn.getresponse() as response:
                assert response.status == HTTP_OK
                assert json.loads(response.read())["ready"] is True
                assert response.will_close
            assert peer.fileno() == -1


def _delta(before: Counters, after: Counters, metric: str) -> list[int]:
    return [after[metric][rank] - before[metric][rank] for rank in RANKS]


def _expect_routed(before: Counters, after: Counters, rank: int, count: int = 1) -> None:
    expected = [count if idx == rank else 0 for idx in RANKS]
    for key in ("routed_total", "admitted_total"):
        assert _delta(before, after, key) == expected, key


def _expect_cancelled(client: ApiClient, before: Counters, ranks: set[int]) -> None:
    deadline = time.monotonic() + DRAIN_SECONDS
    while True:
        after = _snapshot(client)
        if not any(after["active"]) and not any(after["waiting"]):
            break
        assert time.monotonic() < deadline, after
        time.sleep(0.05)
    assert _delta(before, after, "cancelled_active_total") == [int(r in ranks) for r in RANKS]


def test_rank_ports_preserve_expanded_batch_order(gateway: Gateway) -> None:
    before = _snapshot(gateway.client)
    rid = str(uuid4())
    prompts = [[101, 102], [103, 104, 105]]
    for rank, backend in enumerate(gateway.backends):
        other = gateway.backends[(rank + 1) % len(RANKS)]
        response = backend.request(
            "POST",
            "/generate",
            payload={
                "input_ids": prompts,
                "sampling_params": {"max_new_tokens": 1, "n": 2},
                "rid": rid,
            },
            headers={"Host": other.base_url.removeprefix("http://"), "X-data-parallel-rank": "0"},
        )
        assert response.status == HTTP_OK, response.body
        items = response.json_value()
        assert isinstance(items, list)
        expected = [len(prompt) for prompt in prompts for _ in range(2)]
        assert [item["meta_info"]["prompt_tokens"] for item in items] == expected
        for idx, item in enumerate(items):
            assert item["index"] == idx
            assert item["meta_info"]["id"] == f"{rid}_{idx}"
            assert len(item["output_ids"]) == 1
        after = _snapshot(other)
        _expect_routed(before, after, rank, len(expected))
        before = after


def test_pins_are_assertions_on_the_listener(gateway: Gateway) -> None:
    rank = RANKS[-1]
    client = gateway.backends[rank]
    requests = {
        "/generate": NATIVE,
        "/v1/chat/completions": gateway.chat(),
        "/v1/completions": {"model": gateway.model, "prompt": "Hello", "max_tokens": 1},
    }
    before = _snapshot(gateway.client)
    for path, body in requests.items():
        for pin in (0, -1, len(RANKS), "3"):
            resp = client.request("POST", path, payload={**body, "data_parallel_rank": pin})
            assert resp.status == HTTP_BAD_REQUEST, resp.body
            assert "data_parallel_rank" in resp.body
        client.ok_json("POST", path, {**body, "data_parallel_rank": rank})
    _expect_routed(before, _snapshot(gateway.client), rank, len(requests))


def test_native_session_history_across_listeners(gateway: Gateway) -> None:
    opener, parent, child, closer = gateway.backends
    opened = opener.request("POST", "/open_session", payload={"capacity_of_str_len": 1024})
    assert opened.status == HTTP_OK, opened.body
    sid = opened.json_value()
    assert isinstance(sid, str)
    payload = {
        "input_ids": [101, 102],
        "session_params": {"id": sid},
        "sampling_params": {"max_new_tokens": 1},
    }
    try:
        before = _snapshot(gateway.client)
        first = parent.ok_json("POST", "/generate", payload)
        middle = _snapshot(gateway.client)
        _expect_routed(before, middle, 1)
        second = child.ok_json(
            "POST",
            "/generate",
            {
                **payload,
                "input_ids": [103],
                "session_params": {"id": sid, "rid": first["meta_info"]["id"]},
            },
        )
        _expect_routed(middle, _snapshot(gateway.client), 2)
        assert (
            second["meta_info"]["prompt_tokens"]
            == len(payload["input_ids"]) + len(first["output_ids"]) + 1
        )
    finally:
        closed = closer.request("POST", "/close_session", payload={"session_id": sid})
        assert closed.status == HTTP_OK, closed.body
    rejected = parent.request("POST", "/generate", payload=payload)
    assert rejected.status == HTTP_BAD_REQUEST, rejected.body
    assert "session id" in rejected.body


def test_cross_port_abort_and_busy_cache_control(gateway: Gateway) -> None:
    source, control = gateway.backends[:2]
    before = _snapshot(gateway.client)
    rid = str(uuid4())
    payload = {
        "rid": rid,
        "text": "Count continuously from 1.",
        "stream": True,
        "sampling_params": {"max_new_tokens": STREAM_TOKENS, "ignore_eos": True},
    }
    with source.open_sse("POST", "/generate", payload) as events:
        frame = json.loads(next(events).data)
        assert frame["meta_info"]["id"] == rid
        assert frame["meta_info"]["finish_reason"] is None
        busy = control.request("POST", "/reset_prefix_cache", payload={})
        assert busy.status == HTTP_CONFLICT, busy.body
        duplicate = control.request(
            "POST",
            "/generate",
            payload={**NATIVE, "text": ["One", "Two"], "rid": [str(uuid4()), rid]},
        )
        assert duplicate.status == HTTP_BAD_REQUEST, duplicate.body
        assert "rid" in duplicate.json()["error"]
        aborted = control.request("POST", "/abort_request", payload={"rid": rid})
        assert aborted.status == HTTP_OK, aborted.body
        rest = [event.data for event in events]
        assert rest[-1] == "[DONE]"
        assert rest.count("[DONE]") == 1
        assert json.loads(rest[-2])["meta_info"]["finish_reason"]["type"] == "abort"
    _expect_cancelled(gateway.client, before, {0})
    assert gateway.client.ok_json("POST", "/reset_prefix_cache", {})["reset"] is True


def test_backend_reset_cancels_active_stream(gateway: Gateway) -> None:
    backend = gateway.backends[0]
    before = _snapshot(gateway.client)
    address = backend.base_url.removeprefix("http://")
    payload = {
        **NATIVE,
        "stream": True,
        "sampling_params": {"max_new_tokens": STREAM_TOKENS, "ignore_eos": True},
    }
    with closing(http.client.HTTPConnection(address, timeout=backend.timeout)) as conn:
        conn.request("POST", "/generate", json.dumps(payload), {"Content-Type": "application/json"})
        assert conn.sock is not None
        conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        with conn.getresponse() as response:
            assert response.status == HTTP_OK
            assert response.headers.get_content_type() == "text/event-stream"
            line = next(line for line in response if line.startswith(b"data: "))
            frame = json.loads(line.removeprefix(b"data: "))
            assert frame["output_ids"]
            assert frame["meta_info"]["finish_reason"] is None
            active = _snapshot(gateway.client)
            _expect_routed(before, active, 0)
            assert active["active"][0] == 1
    _expect_cancelled(gateway.client, before, {0})


def test_gateway_inflight_placement_affinity_and_disconnect(gateway: Gateway) -> None:
    client = gateway.client
    before = _snapshot(client)
    stream = {
        **gateway.chat(),
        "max_completion_tokens": STREAM_TOKENS,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    with ExitStack() as scope:
        for _ in RANKS:
            session = client.conversation()
            start = _snapshot(client)
            events = scope.enter_context(session.open_sse("POST", "/v1/chat/completions", stream))
            assert json.loads(next(events).data)["choices"]
            active = _snapshot(client)
            rank = _delta(start, active, "routed_total").index(1)
            _expect_routed(start, active, rank)
            assert start["active"][rank] == 0
            assert active["active"][rank] == 1
            other = (rank + 1) % len(RANKS)
            destination = gateway.backends[other].base_url.removeprefix("http://")
            reply = session.ok_json(
                "POST",
                "/v1/chat/completions",
                gateway.chat(),
                headers={
                    "X-Gateway-Destination-Endpoint": destination,
                    "X-Envoy-Original-Dst-Host": destination,
                    "X-Llm-D-Pin-Host-Port": destination,
                    "X-Data-Parallel-Rank": str(other),
                },
            )
            assert reply["usage"]["completion_tokens"] == 1
            _expect_routed(active, _snapshot(client), rank)
        _expect_decode_only(gateway)
        assert _snapshot(client)["active"] == [1] * len(RANKS)
    _expect_cancelled(client, before, set(RANKS))
