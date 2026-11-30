"""HTTP requests, server fixtures, and CLI setup shared by CPU text tests."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import dataclass
from email.parser import BytesHeaderParser
from http import HTTPStatus
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from typing import TYPE_CHECKING, Literal, overload
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "text"))
from test_native_chat import request
from test_native_text import MODEL, event

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Iterator
    from contextlib import AbstractContextManager

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / ".agents/checks"))
from tool_process import start_executable

CHAT = "/v1/chat/completions"
TEXT = "/v1/completions"
OPTIONS_PREFIX = "cpu sampling {"

JsonObject = dict[str, object]
RequestBody = str | bytes | None
WireResponse = tuple[int, http.client.HTTPMessage, bytes]
ServerProcess = subprocess.Popen[str] | subprocess.Popen[bytes]


def body(route: str, **options: object) -> JsonObject:
    prompt = (
        {"prompt": "Test"}
        if route == TEXT
        else {
            "messages": [{"role": "user", "content": "Test"}],
        }
    )
    return {"model": MODEL, "return_token_ids": True, **prompt, **options}


@contextmanager
def control_response(
    port: int,
    method: str,
    path: str,
    payload: RequestBody = None,
    headers: dict[str, str] | None = None,
) -> Generator[http.client.HTTPResponse]:
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as connection:
        connection.request(method, path, payload, headers or {})
        with connection.getresponse() as response:
            yield response


def wire(
    port: int,
    method: str,
    path: str,
    payload: RequestBody = None,
    headers: dict[str, str] | None = None,
) -> WireResponse:
    with control_response(port, method, path, payload, headers) as response:
        return response.status, response.headers, response.read()


def raw_control(
    port: int,
    method: str,
    path: str,
    payload: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> WireResponse:
    """Read the actual wire body, including any unexpected bytes on HEAD."""
    fields = {"Host": f"127.0.0.1:{port}", "Connection": "close", **(headers or {})}
    if payload is not None:
        fields["Content-Length"] = str(len(payload))
    head = [f"{method} {path} HTTP/1.1", *(f"{key}: {value}" for key, value in fields.items())]
    request = "\r\n".join(head).encode("ascii") + b"\r\n\r\n" + (payload or b"")
    with socket.create_connection(("127.0.0.1", port), timeout=5) as client:
        client.sendall(request)
        with client.makefile("rb") as stream:
            response, boundary, data = stream.read().partition(b"\r\n\r\n")
    assert boundary, response
    status_line, header_block = response.split(b"\r\n", 1)
    received = BytesHeaderParser(http.client.HTTPMessage).parsebytes(header_block)
    return int(status_line.split()[1]), received, data


def wait_queue(
    test: unittest.TestCase, port: int, running: int, waiting: int, *, timeout: float = 3
) -> None:
    expected = {
        f'vllm:num_requests_running{{engine="0"}} {running}',
        f'vllm:num_requests_waiting{{engine="0"}} {waiting}',
    }
    deadline = time.monotonic() + timeout
    while True:
        status, _, data = wire(port, "GET", "/metrics")
        test.assertEqual(status, HTTPStatus.OK, data)
        if expected.issubset(data.decode().splitlines()):
            return
        test.assertLess(time.monotonic(), deadline, (expected, data))
        time.sleep(0.01)


def sse_frames(response: http.client.HTTPResponse) -> Iterator[JsonObject | str]:
    return iter(lambda: event(response), "[DONE]")


def checked_body(
    test: unittest.TestCase,
    response: http.client.HTTPResponse,
    frames: Iterable[JsonObject | str] | None = None,
) -> object:
    test.assertEqual(
        response.headers.get_content_type(),
        "application/json" if frames is None else "text/event-stream",
    )
    if frames is None:
        return json.load(response)
    packets = list(frames)
    test.assertEqual(response.read(), b"")
    return packets


@contextmanager
def post_response(
    port: int,
    route: str,
    payload: object,
) -> Generator[http.client.HTTPResponse]:
    connection, response = request(port, route, payload)
    with closing(connection), response:
        yield response


def send(port: int, route: str, payload: object) -> tuple[int, object]:
    with post_response(port, route, payload) as response:
        if response.headers.get_content_type() == "text/event-stream":
            events = list(sse_frames(response))
            assert response.read() == b""
            return response.status, events
        return response.status, json.load(response)


def check_native_error(test: unittest.TestCase, port: int, payload: object, message: str) -> None:
    status, result = send(port, "/generate", payload)
    test.assertEqual(status, HTTPStatus.BAD_REQUEST, result)
    test.assertIn(message, result["error"]["message"])


def receipts(log: Path) -> list[JsonObject]:
    return [
        json.loads(line.removeprefix("cpu sampling "))
        for line in log.read_text(encoding="utf-8").splitlines()
        if line.startswith(OPTIONS_PREFIX)
    ]


@overload
def server(
    binary: Path,
    checkpoint: Path,
    log: Path,
    *flags: str,
    sampling: bool = True,
    with_process: Literal[False] = False,
) -> AbstractContextManager[int]: ...


@overload
def server(
    binary: Path,
    checkpoint: Path,
    log: Path,
    *flags: str,
    sampling: bool = True,
    with_process: Literal[True],
) -> AbstractContextManager[tuple[int, ServerProcess]]: ...


@contextmanager
def server(
    binary: Path,
    checkpoint: Path,
    log: Path,
    *flags: str,
    sampling: bool = True,
    with_process: bool = False,
) -> Generator[int | tuple[int, ServerProcess]]:
    with closing(socket.socket()) as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    command = [str(binary), "--checkpoint", str(checkpoint), "--port", str(port), *flags]
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    if sampling:
        environment["SGLANG_TEST_SAMPLING_RECEIPTS"] = "1"
    else:
        environment.pop("SGLANG_TEST_SAMPLING_RECEIPTS", None)
    with TemporaryDirectory(prefix="sglang-cpu-") as runtime, log.open("wb") as output:
        environment["XDG_RUNTIME_DIR"] = runtime
        process = start_executable(command, env=environment, stdout=output, stderr=output)
        try:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    details = log.read_text(encoding="utf-8")
                    raise AssertionError(f"server exited {process.returncode}: {details}")
                try:
                    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=1)) as conn:
                        conn.request("GET", "/health")
                        with conn.getresponse() as reply:
                            if reply.status == HTTPStatus.OK:
                                reply.read()
                                break
                except OSError:
                    time.sleep(0.02)
            else:
                details = log.read_text(encoding="utf-8")
                raise AssertionError(f"server did not become ready: {details}")
            yield (port, process) if with_process else port
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def check_metrics(test: unittest.TestCase, port: int) -> bytes:
    status, headers, data = wire(port, "GET", "/metrics")
    test.assertEqual(status, HTTPStatus.OK, ("GET", "/metrics", data))
    test.assertEqual(headers.get_content_type(), "text/plain")
    test.assertEqual(headers["Content-Length"], str(len(data)))
    return data


def check_cache_launch(test: CpuTextContract, lmcache_socket: tuple[str, str]) -> None:
    graph = ("--batch-cuda-graphs",)
    eager = ("--eager",)
    no_prefix = ("--prefix-cache-entries", "0")
    cases = (
        ("default", (), True, True, False),
        ("legacy", graph, True, True, False),
        ("eager", eager, False, True, False),
        ("legacy-then-eager", (*graph, *eager), False, True, False),
        ("eager-then-legacy", (*eager, *graph), False, True, False),
        ("lmcache-socket", lmcache_socket, True, True, True),
        ("eager-lmcache-socket", (*eager, *lmcache_socket), False, True, True),
        ("no-prefix", no_prefix, True, False, False),
        ("eager-no-prefix", (*eager, *no_prefix), False, False, False),
        ("socket-then-no-prefix", (*lmcache_socket, *no_prefix), True, False, False),
        ("no-prefix-then-socket", (*no_prefix, *lmcache_socket), True, False, False),
    )
    for name, flags, graphs, resident, lmcache_enabled in cases:
        with test.subTest(name=name):
            log = test.output / f"graphs-launch-{name}.log"
            with server(test.binary, test.checkpoint, log, *flags) as port:
                status, _, payload = wire(port, "GET", "/server_info")
                test.assertEqual(status, HTTPStatus.OK, payload)
                info = json.loads(payload)
                test.assertIs(info["batch_cuda_graphs"], graphs)
                test.assertIs(info["eager"], not graphs)
                test.assertIs(info["resident_prefix_cache"], resident)
                test.assertIs(info["lmcache_enabled"], lmcache_enabled)
                test.assertIs(info["lmcache_available"], expr2=False)
                test.assertEqual(info["prefix_cache_entries"], 0)
                test.assertIs(info["enable_multimodal"], expr2=True)
                expected_receipt = f"cpu batch cuda_graphs={int(graphs)}"
                test.assertIn(expected_receipt, log.read_text().splitlines())


def check_completion_burst(
    test: CpuTextContract,
    flags: tuple[str, ...],
    *,
    active: int,
    row_budget: int,
    assert_overload: bool,
) -> None:
    width = 16
    barrier = Barrier(width)
    payload = body(TEXT, prompt=[32], max_tokens=1, temperature=0, seed=-41, ignore_eos=True)
    log = test.output / f"burst-{active}.log"
    with TemporaryDirectory(dir=test.output) as directory:
        gate = Path(directory) / "step"
        with (
            patch.dict(os.environ, SGLANG_TEST_BATCH_STEP_GATE=str(gate)),
            server(test.binary, test.checkpoint, log, *flags) as port,
        ):
            status, headers, data = wire(port, "GET", "/health")
            test.assertEqual(status, HTTPStatus.OK, ("GET", "/health", data))
            test.assertEqual(headers.get_content_type(), "application/json")
            test.assertEqual(headers["Content-Length"], str(len(data)))
            test.assertEqual(
                json.loads(data),
                {
                    "max_active": active,
                    "max_num_batched_tokens": row_budget,
                },
            )

            def launch() -> tuple[int, object]:
                barrier.wait(timeout=5)
                return send(port, TEXT, payload)

            expected = {
                f'vllm:num_requests_running{{engine="0"}} {active}',
                f'vllm:num_requests_waiting{{engine="0"}} {width - active}',
            }
            with ThreadPoolExecutor(max_workers=width) as clients:
                requests = [clients.submit(launch) for _ in range(width)]
                try:
                    deadline = time.monotonic() + 3
                    while True:
                        metrics = check_metrics(test, port)
                        if expected <= set(metrics.decode().splitlines()):
                            break
                        finished = [client.result() for client in requests if client.done()]
                        test.assertEqual(finished, [], "A burst client completed before release")
                        test.assertLess(time.monotonic(), deadline, metrics)
                        time.sleep(0.01)
                    if assert_overload:
                        status, error = send(port, TEXT, payload)
                        test.assertEqual(status, HTTPStatus.SERVICE_UNAVAILABLE)
                        test.assertEqual(
                            error["error"]["message"], "Native completion queue is full"
                        )
                finally:
                    gate.with_suffix(".0").touch()
                for client in requests:
                    status, result = client.result()
                    test.assertEqual(status, HTTPStatus.OK, result)
                    test.assertEqual(result["usage"]["completion_tokens"], 1)
            test.assertEqual(len(receipts(log)), width)


class CpuTextContract(unittest.TestCase):
    binary: Path
    checkpoint: Path
    output: Path
    log_name: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.log = cls.output / cls.log_name
        cls.port = cls.enterClassContext(server(cls.binary, cls.checkpoint, cls.log))


@dataclass(frozen=True)
class SuiteOptions:
    server_option: bool = False
    select_tests: bool = False
    verbosity: int = 2


def run_cpu_suite(
    test_case: type[unittest.TestCase],
    script: str,
    description: str | None,
    *,
    options: SuiteOptions = SuiteOptions(),
) -> None:
    parser = argparse.ArgumentParser(description=description)
    binary = "server" if options.server_option else "binary"
    parser.add_argument(f"--{binary}", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments, tests = (
        parser.parse_known_args() if options.select_tests else (parser.parse_args(), [])
    )
    test_case.binary = getattr(arguments, binary).resolve(strict=options.server_option)
    test_case.checkpoint = arguments.checkpoint.resolve(strict=options.server_option)
    test_case.output = arguments.output.resolve()
    test_case.output.mkdir(parents=True, exist_ok=True)
    unittest.main(argv=[script, *tests], verbosity=options.verbosity)
