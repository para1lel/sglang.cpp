from __future__ import annotations

import json
import re
import socket
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import pytest
from live_http import HTTP_OK
from test_http_api_contract import HTTP_BAD_REQUEST, HTTP_NOT_FOUND, live_client

if TYPE_CHECKING:
    from typing import BinaryIO

MARKER = b"X-Sglang-Ext-Proc: trailers\r\n"
TRAILER = b"X-Sglang-Stream-Status: complete\r\n"
ADDRESS = b"Host: localhost\r\n"
PREFILL = b"GET /metrics/dep_prefill HTTP/1.1\r\n" + ADDRESS
SSE = "text/event-stream"
NDJSON = "application/x-ndjson"
PROMPT = "The capital of France is"
MESSAGES = [{"role": "user", "content": "Reply with the number 4."}]
NATIVE = {"text": PROMPT, "sampling_params": {"temperature": 0, "max_new_tokens": 3}}


@dataclass(frozen=True)
class Backend:
    address: tuple[str, int]
    timeout: float
    model: str
    ranks: int

    def connect(self) -> socket.socket:
        return socket.create_connection(self.address, timeout=self.timeout)


@pytest.fixture(scope="module")
def backend() -> Backend:
    client = live_client()
    info = client.native_info()
    if info.get("frontend") != "cpp":
        pytest.skip("Native HTTP transport only")
    ranks = info["dp_size"]
    url = urlsplit(client.backend(0, ranks).base_url)
    assert url.scheme == "http"
    assert url.hostname
    return Backend((url.hostname, url.port or 80), client.timeout, info["served_model_name"], ranks)


@pytest.fixture(params=[False, True], ids=["direct", "marked"])
def marker(request: pytest.FixtureRequest) -> bytes:
    return MARKER if request.param else b""


def _chunks(peer: BinaryIO, *, marked: bool) -> bytes:
    body = bytearray()
    while True:
        line = peer.readline()
        assert re.fullmatch(rb"[0-9a-fA-F]+\r\n", line), line
        size = int(line, 16)
        if not size:
            break
        chunk = peer.read(size)
        assert len(chunk) == size
        assert peer.read(2) == b"\r\n"
        body.extend(chunk)
    if marked:
        assert peer.readline() == TRAILER
    assert peer.readline() == b"\r\n"
    return bytes(body)


def _headers(peer: BinaryIO, status: int) -> dict[str, str]:
    line = peer.readline()
    assert line.startswith(f"HTTP/1.1 {status} ".encode()), line
    fields = {}
    while (line := peer.readline()) != b"\r\n":
        assert line.endswith(b"\r\n"), line
        key, sep, value = line.decode("ascii").partition(":")
        assert sep
        key = key.lower()
        assert key not in fields
        fields[key] = value.strip()
    assert "x-sglang-stream-status" not in fields
    return fields


def _read(peer: BinaryIO, status: int, *, marked: bool, kind: str = "") -> bytes:
    fields = _headers(peer, status)
    stream = kind in {SSE, NDJSON}
    if stream:
        assert fields["content-type"].split(";")[0] == kind
    if marked or stream:
        assert fields["transfer-encoding"] == "chunked"
        assert "content-length" not in fields
        if marked:
            assert fields["trailer"] == "X-Sglang-Stream-Status"
        else:
            assert "trailer" not in fields
        return _chunks(peer, marked=marked)
    assert "transfer-encoding" not in fields
    assert "trailer" not in fields
    if kind == "HEAD":
        return b""
    size = int(fields["content-length"])
    body = peer.read(size)
    assert len(body) == size
    return body


def _exchange(
    backend: Backend,
    request: bytes,
    *,
    marked: bool,
    kind: str = "",
    status: int = HTTP_OK,
) -> bytes:
    with backend.connect() as sock, sock.makefile("rb") as peer:
        sock.sendall(request)
        body = _read(peer, status, marked=marked, kind=kind)
        assert peer.read(1) == b""
        return body


def _post(path: str, marker: bytes, payload: dict[str, Any]) -> bytes:
    body = json.dumps(payload).encode()
    return (
        f"POST {path} HTTP/1.1\r\n".encode()
        + ADDRESS
        + marker
        + b"Content-Type: application/json\r\n"
        + f"Content-Length: {len(body)}\r\n\r\n".encode()
        + body
    )


def test_regular_error_empty_and_head(backend: Backend, marker: bytes) -> None:
    marked = bool(marker)
    reply = _exchange(backend, _post("/generate", marker, NATIVE), marked=marked)
    generation = json.loads(reply)
    assert generation["meta_info"]["completion_tokens"] > 0
    assert generation["text"]
    request = _post("/abort_request", marker, {})
    assert _exchange(backend, request, marked=marked) == b""
    request = b"POST /generate HTTP/1.1\r\n" + ADDRESS + marker + b"\r\n"
    error = _exchange(backend, request, marked=marked, status=411)
    assert json.loads(error)
    request = b"HEAD /generate HTTP/1.1\r\n" + ADDRESS + marker + b"\r\n"
    _exchange(backend, request, marked=False, kind="HEAD", status=405)


@pytest.mark.parametrize(
    "invalid",
    [
        b"Host: other\r\n",
        b"Content-Length: 0\r\nContent-Length: 0\r\n",
        b"Transfer-Encoding: chunked\r\n",
        b"Expect: 100-continue\r\n",
        pytest.param(
            b"Transfer-Encoding: chunked\r\nContent-Length: 2\r\n", id="chunked-with-length"
        ),
        pytest.param(b"Expect: 100-continue\r\nContent-Length: 2\r\n", id="expect-with-length"),
    ],
)
def test_parsed_header_errors(backend: Backend, marker: bytes, invalid: bytes) -> None:
    request = b"POST /generate HTTP/1.1\r\n" + ADDRESS + invalid + marker + b"\r\n"
    error = _exchange(backend, request, marked=bool(marker), status=HTTP_BAD_REQUEST)
    assert json.loads(error)


@pytest.mark.parametrize(
    "headers",
    [b"X-Sglang-Ext-Proc: other\r\n", b"X-Sglang-Ext-Proc: trailers, other\r\n", MARKER * 2],
)
def test_only_an_exact_marker_enables_trailers(backend: Backend, headers: bytes) -> None:
    request = b"GET /v1/models HTTP/1.1\r\n" + ADDRESS + headers + b"\r\n"
    assert json.loads(_exchange(backend, request, marked=False))["data"]


def _events(body: bytes) -> list[str]:
    assert body.endswith(b"\n\n")
    events = []
    for block in body.decode().split("\n\n")[:-1]:
        if block.startswith(":"):
            continue
        lines = block.split("\n")
        data = [line.removeprefix("data: ") for line in lines if line.startswith("data: ")]
        assert len(data) == 1
        if lines[0].startswith("event: "):
            assert lines[0].removeprefix("event: ") == json.loads(data[0])["type"]
        events.append(data[0])
    return events


def test_complete_request_half_close(backend: Backend, marker: bytes) -> None:
    budget = 3
    params = {"max_new_tokens": budget, "temperature": 0, "ignore_eos": True}
    for stream in (False, True):
        payload = {"text": PROMPT, "sampling_params": params, "stream": stream}
        request = _post("/generate", marker, payload)
        with backend.connect() as sock, sock.makefile("rb") as peer:
            if stream:
                sock.sendall(request)
            else:
                sock.sendall(request[:-1])
                ready = b"GET /ready HTTP/1.1\r\n" + ADDRESS + b"\r\n"
                assert json.loads(_exchange(backend, ready, marked=False))["ready"] is True
                sock.sendall(request[-1:])
            sock.shutdown(socket.SHUT_WR)
            body = _read(peer, HTTP_OK, marked=bool(marker), kind=SSE if stream else "")
            assert peer.read(1) == b""
        if stream:
            events = _events(body)
            assert events[-1] == "[DONE]"
            frames = [json.loads(event) for event in events[:-1]]
            assert all(frame["meta_info"]["finish_reason"] is None for frame in frames[:-1])
            result = frames[-1]
        else:
            result = json.loads(body)
        assert result["meta_info"]["finish_reason"]["type"] == "length"
        assert result["meta_info"]["completion_tokens"] == budget
        assert len(result["output_ids"]) == budget


@pytest.mark.parametrize("path", ["/generate", "/v1/completions", "/v1/chat/completions"])
def test_done_stream(backend: Backend, marker: bytes, path: str) -> None:
    payload: dict[str, Any] = {"model": backend.model, "max_tokens": 3, "temperature": 0}
    if path == "/generate":
        payload = NATIVE
    elif path == "/v1/completions":
        payload["prompt"] = PROMPT
    else:
        payload["messages"] = MESSAGES
    request = _post(path, marker, {**payload, "stream": True})
    events = _events(_exchange(backend, request, marked=bool(marker), kind=SSE))
    assert events[-1] == "[DONE]"
    frames = [json.loads(event) for event in events[:-1]]
    assert frames
    if path == "/generate":
        reasons = [frame["meta_info"]["finish_reason"] for frame in frames]
        assert reasons[-1]["type"] in {"stop", "length"}
    else:
        reasons = [frame["choices"][0]["finish_reason"] for frame in frames if frame["choices"]]
        assert reasons[-1] in {"stop", "length"}
    assert all(reason is None for reason in reasons[:-1])


def _assert_message_blocks(frames: list[dict[str, Any]]) -> None:
    assert frames[-2]["type"] == "message_delta"
    assert frames[-2]["delta"]["stop_reason"] in {"max_tokens", "end_turn"}
    assert frames[-2]["usage"]["output_tokens"] > 0
    index = 0
    opened = False
    for frame in frames[1:-2]:
        assert frame["index"] == index
        if frame["type"] == "content_block_start":
            assert not opened
            opened = True
        elif frame["type"] == "content_block_delta":
            assert opened
        else:
            assert frame["type"] == "content_block_stop"
            assert opened
            opened = False
            index += 1
    assert not opened


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/responses"])
def test_typed_stream(backend: Backend, marker: bytes, path: str) -> None:
    if path == "/v1/messages":
        payload = {"messages": MESSAGES, "max_tokens": 4}
        start, terminal = "message_start", {"message_stop"}
    else:
        payload = {"input": PROMPT, "max_output_tokens": 6, "store": False}
        start, terminal = "response.created", {"response.completed", "response.incomplete"}
    request = _post(path, marker, {**payload, "model": backend.model, "stream": True})
    events = _events(_exchange(backend, request, marked=bool(marker), kind=SSE))
    frames = [json.loads(event) for event in events]
    types = [frame["type"] for frame in frames]
    assert types[0] == start
    assert types.count(start) == 1
    assert types[-1] in terminal
    assert terminal.isdisjoint(types[:-1])
    if path == "/v1/messages":
        _assert_message_blocks(frames)
    else:
        assert [frame["sequence_number"] for frame in frames] == list(range(len(frames)))
        assert types[1] == "response.in_progress"
        assert "response.failed" not in types
        assert frames[-1]["response"]["status"] == types[-1].removeprefix("response.")


@pytest.mark.parametrize("path", ["/api/chat", "/api/generate"])
def test_ndjson_stream(backend: Backend, marker: bytes, path: str) -> None:
    data = {"messages": MESSAGES} if path == "/api/chat" else {"prompt": PROMPT}
    options = {"num_predict": 1, "temperature": 0}
    payload = {**data, "model": backend.model, "stream": True, "options": options}
    request = _post(path, marker, payload)
    body = _exchange(backend, request, marked=bool(marker), kind=NDJSON)
    assert body.endswith(b"\n")
    records = [json.loads(line) for line in body.splitlines()]
    assert records[-1]["done"] is True
    assert all(record["done"] is False for record in records[:-1])
    if path == "/api/generate":
        assert "".join(record["response"] for record in records)
    else:
        assert all(record["message"]["role"] == "assistant" for record in records)


def test_metrics_pipeline_and_close(backend: Backend) -> None:
    if backend.ranks == 1:
        pytest.skip("Requires DEP prefill metrics")
    keep = b"Connection: \r\nConnection: , keep-alive, ,\r\n"
    close = b"Connection: , cLoSe,\r\nConnection: ,keep-alive,,\r\n"
    with backend.connect() as sock, sock.makefile("rb") as peer:
        sock.sendall(PREFILL + b"\r")
        sock.sendall(b"\n" + PREFILL + keep + b"\r\n" + PREFILL + close + b"\r\n")
        for _ in range(3):
            body = _read(peer, HTTP_OK, marked=False)
            assert b"sglang_cpp:dep_pending_prefill_rows" in body
        assert peer.read(1) == b""
    request = PREFILL + MARKER + b"\r\n"
    assert b"sglang_cpp:dep_pending_prefill_rows" in _exchange(backend, request, marked=True)
    request = PREFILL + b"Content-Length: 1\r\n\r\na"
    assert _exchange(backend, request, marked=False, status=HTTP_NOT_FOUND)


@pytest.mark.parametrize(
    "invalid",
    [
        b"Host: :8080\r\n",
        b"Host: localhost\r\nConnection: keep-alive, bad item\r\n",
        b"Host: localhost\r\nContent-Length: 0\r\nContent-Length: 0\r\n",
        b"Host: localhost\r\nTransfer-Encoding: chunked\r\n",
        b"Host: localhost\r\nExpect: 100-continue\r\n",
    ],
)
def test_reused_metrics_reject_bad_headers(backend: Backend, invalid: bytes) -> None:
    if backend.ranks == 1:
        pytest.skip("Requires DEP prefill metrics")
    with backend.connect() as sock, sock.makefile("rb") as peer:
        sock.sendall(PREFILL + b"\r\n")
        assert b"sglang_cpp:dep_pending_prefill_rows" in _read(peer, HTTP_OK, marked=False)
        sock.sendall(b"GET /metrics/dep_prefill HTTP/1.1\r\n" + invalid + b"\r\n")
        assert json.loads(_read(peer, HTTP_BAD_REQUEST, marked=False))
        assert peer.read(1) == b""
