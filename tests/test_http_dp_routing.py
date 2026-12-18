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

SUPPORTED_DP_SIZES = (4, 8)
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

    @property
    def ranks(self) -> range:
        return range(len(self.backends))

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
    dp_size = int(info["dp_size"])
    assert dp_size in SUPPORTED_DP_SIZES
    backends = tuple(client.backend(rank, dp_size) for rank in range(dp_size))
    return Gateway(client, backends, info["served_model_name"])


def _snapshot(client: ApiClient, ranks: range) -> Counters:
    response = client.request("GET", "/metrics")
    assert response.status == HTTP_OK, response.body
    metrics: dict[str, dict[int, int]] = {}
    for key, rank, value in METRIC.findall(response.body):
        metrics.setdefault(key, {})[int(rank)] = int(value)
    return {key: [values[rank] for rank in ranks] for key, values in metrics.items()}


def _expect_empty_prefill(body: str, ranks: range) -> None:
    metric = "sglang_cpp:dep_pending_prefill_rows"
    expected = [f'{metric}{{dp_rank="{rank}"}} 0' for rank in ranks]
    lines = body.splitlines()
    assert f"# TYPE {metric} gauge" in lines
    assert sorted(line for line in lines if not line.startswith("#")) == expected


def _expect_decode_only(gateway: Gateway) -> None:
    for client in (gateway.client, *gateway.backends):
        response = client.request("GET", "/metrics/dep_prefill")
        assert response.status == HTTP_OK, response.body
        _expect_empty_prefill(response.body, gateway.ranks)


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
                    _expect_empty_prefill(response.read().decode(), gateway.ranks)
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


def _delta(before: Counters, after: Counters, metric: str, ranks: range) -> list[int]:
    return [after[metric][rank] - before[metric][rank] for rank in ranks]


def _expect_routed(
    before: Counters, after: Counters, rank: int, ranks: range, count: int = 1
) -> None:
    expected = [count if idx == rank else 0 for idx in ranks]
    for key in ("routed_total", "admitted_total"):
        assert _delta(before, after, key, ranks) == expected, key


def _expect_cancelled(
    client: ApiClient, before: Counters, expected_ranks: set[int], ranks: range
) -> None:
    deadline = time.monotonic() + DRAIN_SECONDS
    while True:
        after = _snapshot(client, ranks)
        if not any(after["active"]) and not any(after["waiting"]):
            break
        assert time.monotonic() < deadline, after
        time.sleep(0.05)
    assert _delta(before, after, "cancelled_active_total", ranks) == [
        int(r in expected_ranks) for r in ranks
    ]


def test_rank_ports_preserve_expanded_batch_order(gateway: Gateway) -> None:
    ranks = gateway.ranks
    before = _snapshot(gateway.client, ranks)
    rid = str(uuid4())
    prompts = [[101, 102], [103, 104, 105]]
    for rank, backend in enumerate(gateway.backends):
        other = gateway.backends[(rank + 1) % len(ranks)]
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
        after = _snapshot(other, ranks)
        _expect_routed(before, after, rank, ranks, len(expected))
        before = after


def test_pins_are_assertions_on_the_listener(gateway: Gateway) -> None:
    ranks = gateway.ranks
    rank = ranks[-1]
    client = gateway.backends[rank]
    requests = {
        "/generate": NATIVE,
        "/v1/chat/completions": gateway.chat(),
        "/v1/completions": {"model": gateway.model, "prompt": "Hello", "max_tokens": 1},
    }
    before = _snapshot(gateway.client, ranks)
    for path, body in requests.items():
        for pin in (0, -1, len(ranks), str(rank)):
            resp = client.request("POST", path, payload={**body, "data_parallel_rank": pin})
            assert resp.status == HTTP_BAD_REQUEST, resp.body
            assert "data_parallel_rank" in resp.body
        client.ok_json("POST", path, {**body, "data_parallel_rank": rank})
    _expect_routed(before, _snapshot(gateway.client, ranks), rank, ranks, len(requests))


def test_native_session_history_across_listeners(gateway: Gateway) -> None:
    ranks = gateway.ranks
    opener, parent, child = gateway.backends[:3]
    closer = gateway.backends[-1]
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
        before = _snapshot(gateway.client, ranks)
        first = parent.ok_json("POST", "/generate", payload)
        middle = _snapshot(gateway.client, ranks)
        _expect_routed(before, middle, 1, ranks)
        second = child.ok_json(
            "POST",
            "/generate",
            {
                **payload,
                "input_ids": [103],
                "session_params": {"id": sid, "rid": first["meta_info"]["id"]},
            },
        )
        _expect_routed(middle, _snapshot(gateway.client, ranks), 2, ranks)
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
    ranks = gateway.ranks
    source, control = gateway.backends[:2]
    before = _snapshot(gateway.client, ranks)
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
    _expect_cancelled(gateway.client, before, {0}, ranks)
    assert gateway.client.ok_json("POST", "/reset_prefix_cache", {})["reset"] is True


def test_backend_reset_cancels_active_stream(gateway: Gateway) -> None:
    ranks = gateway.ranks
    backend = gateway.backends[0]
    before = _snapshot(gateway.client, ranks)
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
            active = _snapshot(gateway.client, ranks)
            _expect_routed(before, active, 0, ranks)
            assert active["active"][0] == 1
    _expect_cancelled(gateway.client, before, {0}, ranks)


def test_gateway_inflight_placement_affinity_and_disconnect(gateway: Gateway) -> None:
    ranks = gateway.ranks
    client = gateway.client
    before = _snapshot(client, ranks)
    stream = {
        **gateway.chat(),
        "max_completion_tokens": STREAM_TOKENS,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    with ExitStack() as scope:
        for _ in ranks:
            session = client.conversation()
            start = _snapshot(client, ranks)
            events = scope.enter_context(session.open_sse("POST", "/v1/chat/completions", stream))
            assert json.loads(next(events).data)["choices"]
            active = _snapshot(client, ranks)
            rank = _delta(start, active, "routed_total", ranks).index(1)
            _expect_routed(start, active, rank, ranks)
            assert start["active"][rank] == 0
            assert active["active"][rank] == 1
            other = (rank + 1) % len(ranks)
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
            _expect_routed(active, _snapshot(client, ranks), rank, ranks)
        _expect_decode_only(gateway)
        assert _snapshot(client, ranks)["active"] == [1] * len(ranks)
    _expect_cancelled(client, before, set(ranks), ranks)
