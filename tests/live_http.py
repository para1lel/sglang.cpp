from __future__ import annotations

import http.client
import json
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit
from uuid import uuid4

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

HTTP_OK = 200
MAX_PORT = 65535


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: dict[str, str]
    body: str

    def json(self) -> dict[str, Any]:
        parsed = json.loads(self.body)
        if not isinstance(parsed, dict):
            raise TypeError(f"Expected a JSON object, got {self.body[:512]}")
        return parsed

    def json_value(self) -> object:
        return json.loads(self.body)


@dataclass(frozen=True)
class SseEvent:
    event: str | None
    data: str


def _read_sse_events(resp: http.client.HTTPResponse) -> Iterator[SseEvent]:
    event_name: str | None = None
    data_lines: list[str] = []
    while raw_line := resp.readline():
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if not line:
            if data_lines:
                yield SseEvent(event_name, "\n".join(data_lines))
                event_name = None
                data_lines = []
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))
    if data_lines:
        yield SseEvent(event_name, "\n".join(data_lines))


class ApiClient:
    def __init__(self, base_url: str, timeout: float, *, correlation_id: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._url = urlsplit(self.base_url)
        if self._url.scheme not in {"http", "https"} or not self._url.hostname:
            raise ValueError(f"Unsupported URL: {base_url!r}")
        self._headers = {"X-Correlation-ID": correlation_id} if correlation_id else {}

    def conversation(self) -> ApiClient:
        return ApiClient(self.base_url, self.timeout, correlation_id=str(uuid4()))

    def native_info(self) -> dict[str, Any]:
        resp = self.request("GET", "/server_info")
        if resp.status != HTTP_OK:
            raise RuntimeError(f"GET /server_info -> HTTP {resp.status}: {resp.body[:512]}")
        info = resp.json()
        if info["dp_size"] > 1 and resp.headers.get("server") != "envoy":
            raise ValueError(f"Expected a unified DEP gateway at {self.base_url}")
        return info

    def backend(self, rank: int, dp_size: int) -> ApiClient:
        if not 0 <= rank < dp_size:
            raise ValueError(f"Invalid rank {rank} for dp_size={dp_size}")
        if dp_size == 1:
            return self
        port = self._url.port
        if not port or port + dp_size > MAX_PORT or self.base_url != f"http://127.0.0.1:{port}":
            raise ValueError(f"Expected loopback DEP gateway URL, got {self.base_url}")
        return ApiClient(f"http://127.0.0.1:{port + 1 + rank}", self.timeout)

    @contextmanager
    def _open(
        self, method: str, path: str, body: bytes | None, headers: dict[str, str] | None
    ) -> Generator[http.client.HTTPResponse, None, None]:
        cls = (
            http.client.HTTPSConnection
            if self._url.scheme == "https"
            else http.client.HTTPConnection
        )
        conn = cls(self._url.hostname, self._url.port, timeout=self.timeout)
        request_headers = {**self._headers, **(headers or {})}
        if body is not None:
            request_headers["Content-Type"] = "application/json"
        try:
            conn.request(method, self._url.path + path, body=body, headers=request_headers)
            with conn.getresponse() as resp:
                yield resp
        finally:
            conn.close()

    def request(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        raw_body: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> HttpResponse:
        body: bytes | None = None
        if raw_body is not None:
            body = raw_body.encode("utf-8")
        elif payload is not None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        with self._open(method, path, body, headers) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return HttpResponse(resp.status, {k.lower(): v for k, v in resp.getheaders()}, raw)

    def ok_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        resp = self.request(method, path, payload=payload, headers=headers)
        if resp.status != HTTP_OK:
            raise RuntimeError(f"{method} {path} -> HTTP {resp.status}: {resp.body[:512]}")
        return resp.json()

    @contextmanager
    def open_sse(
        self, method: str, path: str, payload: dict[str, Any]
    ) -> Generator[Iterator[SseEvent], None, None]:
        body = json.dumps(payload).encode("utf-8")
        with self._open(method, path, body, {"Accept": "text/event-stream"}) as resp:
            assert resp.status == HTTP_OK, resp.read().decode("utf-8", errors="replace")
            assert resp.headers.get_content_type() == "text/event-stream"
            yield _read_sse_events(resp)

    def stream_sse(self, method: str, path: str, payload: dict[str, Any]) -> list[SseEvent]:
        with self.open_sse(method, path, payload) as events:
            return list(events)
