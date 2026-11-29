"""Exercise versioned DSOs and live HTTP drain on a CPU-only server."""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from http import HTTPStatus
from http.client import HTTPConnection, HTTPException, HTTPResponse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from typing import Any, TypeVar

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / ".agents/checks"))
from tool_process import run_executable, start_executable

HERE = Path(__file__).resolve().parent
HTTP = "fixture-http"
PROVIDER = "fixture-provider"
FIRST = "1.0.0"
SECOND = "1.2.0"
FAILED = "1.2.1"
DEFERRED = "1.2.2"
WRAPPED = "wrapped-provider"
BASE = ("http-transport", "service-control", "telemetry")
READERS = 3
WARM_SECONDS = 2
Manifest = dict[str, dict[str, str]]
Snapshot = dict[str, Any]
T = TypeVar("T")


def eventually(predicate: Callable[[], T], description: str) -> T:
    deadline = monotonic() + 5
    last = None
    while monotonic() < deadline:
        try:
            last = predicate()
        except (OSError, HTTPException) as error:
            last = error
        else:
            if last:
                return last
        sleep(0.02)
    raise AssertionError(f"Timed out waiting for {description}: {last}")


def build_plugin(
    fixture: tuple[str, str, bool],
    include_dir: Path,
    path: Path,
    intermediate: Path,
) -> None:
    source, version, fail = fixture
    flags = [
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fPIC",
        "-fvisibility=hidden",
        f'-DFIXTURE_VERSION="{version}"',
        f"-DFIXTURE_FAIL_START={int(fail)}",
        f"-DFIXTURE_FAIL_CLEANUP={int(version == DEFERRED)}",
        "-I",
        str(include_dir),
        "-I",
        str(HERE.parent / "include"),
        "-I",
        str(HERE.parents[1] / "service-control" / "include"),
    ]
    if source == "provider":
        entry = intermediate / "provider.o"
        run_executable(
            [
                os.environ.get("CC", "cc"),
                "-std=c17",
                *flags,
                "-c",
                str(HERE / "plugin_provider.c"),
                "-o",
                str(entry),
            ],
            check=True,
        )
    else:
        entry = HERE / "plugin_consumer.cpp"
    run_executable(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++23",
            *flags,
            "-shared",
            "-pthread",
            f"-Wl,-soname,{path.name}",
            "-Wl,--no-undefined",
            str(entry),
            str(HERE / "plugin_fixture.cpp"),
            "-o",
            str(path),
        ],
        check=True,
    )


def build_plugins(include_dir: Path, work: Path) -> Manifest:
    names = {
        HTTP: ("consumer", FIRST, False),
        FIRST: ("provider", FIRST, False),
        SECOND: ("provider", SECOND, False),
        FAILED: ("provider", FAILED, True),
        DEFERRED: ("provider", DEFERRED, True),
    }
    plugins = {}
    with TemporaryDirectory(dir=work) as intermediate:
        for key, (source, version, fail) in names.items():
            name = HTTP if source == "consumer" else PROVIDER
            path = work / f"lib{name}.so.{version}"
            build_plugin((source, version, fail), include_dir, path, Path(intermediate))
            plugins[key] = {"path": path.name, "name": name, "version": version}
    wrapper = work / "libfixture-wrapper.so.1.0.0"
    run_executable(
        [
            os.environ.get("CXX", "c++"),
            "-shared",
            "-Wl,--no-as-needed,-rpath,$ORIGIN",
            str(work / plugins[FIRST]["path"]),
            "-o",
            str(wrapper),
        ],
        check=True,
    )
    plugins[WRAPPED] = plugins[FIRST] | {"path": wrapper.name}
    return plugins


def base_plugins(manifest_path: Path) -> Manifest:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["coordinator"] == "service-control", manifest
    entries = {plugin["name"]: plugin for plugin in manifest["plugins"]}
    return {
        name: entries[name]
        | {"path": str((manifest_path.parent / entries[name]["path"]).resolve(strict=True))}
        for name in BASE
    }


class Server:
    def __init__(self, work: Path, plugins: Manifest) -> None:
        self.work = work
        self.plugins = plugins
        self.manifest = work / "manifest.json"
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            self.port = listener.getsockname()[1]

    def select(self, *plugins: str) -> None:
        candidate = self.manifest.with_suffix(".next")
        candidate.write_text(
            json.dumps(
                {
                    "coordinator": "service-control",
                    "plugins": [self.plugins[key] for key in (*BASE, *plugins)],
                }
            )
        )
        candidate.replace(self.manifest)

    def expected_versions(self, *plugins: str) -> dict[str, str]:
        return {
            self.plugins[key]["name"]: self.plugins[key]["version"] for key in (*BASE, *plugins)
        }

    @contextmanager
    def connection(self, path: str) -> Generator[HTTPResponse, None, None]:
        conn = HTTPConnection("127.0.0.1", self.port, timeout=8)
        try:
            conn.request("GET", path)
            with conn.getresponse() as response:
                yield response
        finally:
            conn.close()

    def get(self, path: str) -> tuple[int, str]:
        with self.connection(path) as response:
            return response.status, response.read().decode()

    def snapshot(self) -> Snapshot:
        status, body = self.get("/_runtime")
        assert status == HTTPStatus.OK, (status, body)
        return json.loads(body)

    def readiness(self, expected: HTTPStatus) -> bool:
        status, body = self.get("/ready")
        return status == expected and json.loads(body)["ready"] == (expected == HTTPStatus.OK)

    def events(self) -> list[str]:
        path = self.work / "events"
        return path.read_text().splitlines() if path.exists() else []

    def release(self, name: str) -> None:
        (self.work / name).touch()

    def update(self, proc: subprocess.Popen[bytes], *plugins: str) -> None:
        self.select(*plugins)
        proc.send_signal(signal.SIGHUP)

    def reject(self, proc: subprocess.Popen[bytes], message: str, *plugins: str) -> None:
        path = self.work / "server.log"
        offset = path.stat().st_size
        self.update(proc, *plugins)
        eventually(lambda: logged_error(path, offset, message), message)

    @contextmanager
    def run(self, executable: Path) -> Generator[subprocess.Popen[bytes], None, None]:
        self.select(HTTP, FIRST)
        environment = os.environ | {
            "SGLANG_FIXTURE_DIR": str(self.work),
            "CUDA_VISIBLE_DEVICES": "",
        }
        log_path = self.work / "server.log"
        with log_path.open("w") as log:
            proc = start_executable(
                [
                    str(executable),
                    "--plugin-manifest",
                    str(self.manifest),
                    "--port",
                    str(self.port),
                    f"--service-warm-seconds={WARM_SECONDS}",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
            )
            try:
                yield proc
            except Exception:
                print(f"Server log:\n{log_path.read_text()}", file=sys.stderr)
                print(f"Lifecycle events:\n{self.events()}", file=sys.stderr)
                raise
            finally:
                self.release("release-unary")
                self.release("release-stream")
                self.release("release-producer")
                proc.terminate()
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            assert proc.returncode == 0, log_path.read_text()


def package_versions(composition: Snapshot) -> dict[str, str]:
    return {plugin["name"]: plugin["version"] for plugin in composition["plugins"]}


def active(server: Server, version: str) -> Snapshot | None:
    snapshot = server.snapshot()
    expected = server.expected_versions(HTTP, version)
    if snapshot["state"] == "active" and package_versions(snapshot) == expected:
        return snapshot
    return None


def assert_draining(server: Server, requests: int) -> None:
    snapshot = server.snapshot()
    assert snapshot["state"] == "draining", snapshot
    assert snapshot["active_requests"] == requests, snapshot
    assert server.readiness(HTTPStatus.SERVICE_UNAVAILABLE)
    assert server.get("/fixture")[0] == HTTPStatus.SERVICE_UNAVAILABLE
    assert f"{FIRST} http-stop" not in server.events(), server.events()


def open_request(server: Server, stack: ExitStack, headers: bytes) -> socket.socket:
    client = stack.enter_context(socket.create_connection(("127.0.0.1", server.port), timeout=2))
    client.sendall(headers)
    return client


def read_response(client: socket.socket) -> tuple[int, str]:
    with HTTPResponse(client) as response:
        response.begin()
        return response.status, response.read().decode()


def drain_partial_bodies(server: Server, proc: subprocess.Popen[bytes]) -> None:
    headers = b"POST /fixture/partial HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{"
    with ExitStack() as clients:
        partials = [open_request(server, clients, headers) for _ in range(READERS)]
        eventually(
            lambda: server.events().count(f"{FIRST} body-admitted") == READERS,
            "saturated admitted body readers",
        )
        server.update(proc, HTTP, SECOND)
        sleep(0.35)
        ready = open_request(server, clients, b"GET /ready HTTP/1.1\r\nHost: localhost\r\n\r\n")
        status, body = read_response(ready)
        assert status == HTTPStatus.SERVICE_UNAVAILABLE, body
        assert not json.loads(body)["ready"], body
        assert_draining(server, READERS + 2)
        for partial in partials:
            partial.sendall(b"}")
            assert read_response(partial) == (HTTPStatus.OK, FIRST)


def exercise_drain(server: Server, proc: subprocess.Popen[bytes]) -> None:
    with ThreadPoolExecutor(max_workers=1) as requests:
        hold = requests.submit(server.get, "/fixture/hold")
        try:
            eventually(lambda: f"{FIRST} unary-held" in server.events(), "unary admission")
            with server.connection("/fixture/stream") as stream:
                assert stream.status == HTTPStatus.OK, stream.status
                assert stream.getheader("Content-Type") == "text/event-stream"
                assert stream.readline() == b"data: 1.0.0 start\n"
                assert stream.readline() == b"\n"
                drain_partial_bodies(server, proc)
                eventually(lambda: server.snapshot()["state"] == "draining", "draining state")
                assert_draining(server, 2)
                server.release("release-unary")
                assert hold.result(timeout=5) == (HTTPStatus.OK, FIRST)
                eventually(lambda: server.snapshot()["active_requests"] == 1, "only stream remains")
                assert_draining(server, 1)
                server.release("release-stream")
                assert stream.read() == b"data: 1.0.0 end\n\n"
                assert_producer_fence(server)
        finally:
            server.release("release-unary")
            server.release("release-stream")
            server.release("release-producer")


def assert_producer_fence(server: Server) -> None:
    for step in ("receipt-released", "producer-fence"):
        event = f"{FIRST} {step}"
        eventually(lambda marker=event: marker in server.events(), step)
    assert_draining(server, 0)
    events = server.events()
    assert f"{FIRST} producer-returned" not in events, events
    assert f"{FIRST} http-stop" not in events, events
    assert f"{SECOND} start" not in events, events
    server.release("release-producer")


def assert_metrics(server: Server, first_epoch: int, second_epoch: int) -> None:
    epochs = {entry["epoch"]: entry for entry in server.snapshot()["epochs"]}
    for generation, version, requests, errors, window in (
        (first_epoch, FIRST, 3 + READERS, 0, "steady"),
        (second_epoch, SECOND, 2, 1, "warm"),
    ):
        observed = epochs[generation]
        assert package_versions(observed) == server.expected_versions(HTTP, version), observed
        assert observed["requests"] == requests, observed
        assert observed["errors"] == errors, observed
        assert observed["active_requests"] == 0, observed
        assert observed[window]["requests"] == requests, observed
        assert observed[window]["errors"] == errors, observed
        assert observed[window]["active_requests"] == 0, observed
        for field in ("duration_seconds", "requests_per_second", "mean_latency_ms"):
            assert observed[field] > 0, observed
            assert observed[window][field] > 0, observed
    rejected = epochs[first_epoch]["update"]["rejected_requests"]
    assert rejected == epochs[first_epoch]["rejected_requests"], epochs[first_epoch]
    assert rejected > 0, epochs[first_epoch]


def assert_order(events: list[str], expected: list[tuple[str, str]]) -> None:
    cursor = 0
    for version, steps in expected:
        for step in steps.split():
            cursor = events.index(f"{version} {step}", cursor) + 1


def exercise_update(server: Server, proc: subprocess.Popen[bytes]) -> int:
    current = eventually(lambda: active(server, FIRST), "initial activation")
    assert server.readiness(HTTPStatus.OK)
    server.release("not-ready")
    assert server.readiness(HTTPStatus.SERVICE_UNAVAILABLE)
    (server.work / "not-ready").unlink()
    assert server.readiness(HTTPStatus.OK)
    sleep(WARM_SECONDS)
    assert server.get("/fixture") == (HTTPStatus.OK, FIRST)
    exercise_drain(server, proc)
    updated = eventually(lambda: active(server, SECOND), "replacement activation")
    events = server.events()
    done = [events.index(f"{FIRST} {event}-done") for event in ("stream", "unary")]
    assert max(done) < events.index(f"{FIRST} http-stop"), events
    assert current["epoch"] != updated["epoch"], updated
    assert server.readiness(HTTPStatus.OK)
    assert server.get("/fixture") == (HTTPStatus.OK, SECOND)
    assert server.get("/fixture/error") == (HTTPStatus.INTERNAL_SERVER_ERROR, SECOND)
    eventually(lambda: server.snapshot()["active_requests"] == 0, "completed error response")
    assert_metrics(server, current["epoch"], updated["epoch"])
    assert_order(
        server.events(),
        [
            (
                FIRST,
                (
                    "start http-start receipt-released producer-returned http-stop http-cleanup "
                    "stop cleanup-inner cleanup-outer"
                ),
            ),
            (SECOND, "start http-start"),
        ],
    )
    print("PASS unary, SSE, saturated partial bodies and producer stack drain, versioned traffic")
    return updated["epoch"]


def exercise_failures(server: Server, proc: subprocess.Popen[bytes], epoch: int) -> int:
    events = server.events()
    server.reject(proc, "fixture.identity", HTTP)
    snapshot = active(server, SECOND)
    assert snapshot
    assert snapshot["epoch"] == epoch, snapshot
    assert server.events() == events, server.events()
    server.reject(proc, "does not define sglang_plugin_v1", HTTP, WRAPPED)
    snapshot = active(server, SECOND)
    assert snapshot
    assert snapshot["epoch"] == epoch, snapshot
    assert server.events() == events, server.events()
    server.reject(proc, "fixture activation failed", HTTP, FAILED)
    restored = eventually(lambda: active(server, SECOND), "rollback activation")
    assert restored["epoch"] != epoch, restored
    assert server.readiness(HTTPStatus.OK)
    assert server.get("/fixture") == (HTTPStatus.OK, SECOND)
    events = server.events()
    assert_order(
        events,
        [
            (SECOND, "start http-start http-stop http-cleanup stop cleanup-inner cleanup-outer"),
            (FAILED, "start cleanup-inner cleanup-outer"),
            (SECOND, "start http-start"),
        ],
    )
    assert f"{FAILED} http-start" not in events, events
    print("PASS dependency order, preflight and entry rejection, LIFO cleanup, activation rollback")
    return restored["epoch"]


def exercise_deferred_cleanup(server: Server, proc: subprocess.Popen[bytes], epoch: int) -> int:
    event_start = len(server.events())
    server.release("fail-cleanup")
    server.reject(proc, "fixture cleanup deferred", HTTP, DEFERRED)
    deferred = server.snapshot()
    assert deferred["state"] == "offline", deferred
    assert deferred["active_requests"] == 0, deferred
    assert deferred["epoch"] == epoch, deferred
    assert server.readiness(HTTPStatus.SERVICE_UNAVAILABLE)
    assert server.get("/fixture")[0] == HTTPStatus.SERVICE_UNAVAILABLE
    assert server.events()[event_start:][-2:] == [
        f"{DEFERRED} start",
        f"{DEFERRED} cleanup-failed",
    ], server.events()

    server.reject(proc, "fixture activation failed", HTTP, DEFERRED)
    restored = eventually(lambda: active(server, SECOND), "active provider after cleanup retry")
    assert restored["epoch"] != epoch, restored
    assert server.readiness(HTTPStatus.OK)
    assert server.get("/fixture") == (HTTPStatus.OK, SECOND)
    events = server.events()[event_start:]
    assert_order(
        events,
        [
            (SECOND, "http-stop http-cleanup stop cleanup-inner cleanup-outer"),
            (DEFERRED, "start cleanup-failed cleanup-inner cleanup-outer"),
            (SECOND, "start http-start http-stop http-cleanup stop cleanup-inner cleanup-outer"),
            (DEFERRED, "start cleanup-inner cleanup-outer"),
            (SECOND, "start http-start"),
        ],
    )
    assert events.count(f"{DEFERRED} cleanup-failed") == 1, events
    candidates_started = events.count(f"{DEFERRED} start")
    assert events.count(f"{DEFERRED} cleanup-inner") == candidates_started, events
    assert events.count(f"{DEFERRED} cleanup-outer") == candidates_started, events
    print("PASS deferred candidate cleanup retried before rollback and failed candidate retry")
    return restored["epoch"]


def exercise_interrupted_stop(server: Server, proc: subprocess.Popen[bytes], epoch: int) -> int:
    event_start = len(server.events())
    server.release("fail-stop")
    server.reject(proc, "fixture stop deferred", HTTP, FAILED)
    stopped = server.snapshot()
    assert stopped["state"] == "offline", stopped
    assert stopped["active_requests"] == 0, stopped
    assert stopped["epoch"] == epoch, stopped
    assert server.readiness(HTTPStatus.SERVICE_UNAVAILABLE)
    assert server.events()[event_start:] == [
        f"{SECOND} http-stop",
        f"{SECOND} http-cleanup",
        f"{SECOND} stop-failed",
    ], server.events()

    server.reject(proc, "fixture activation failed", HTTP, FAILED)
    restored = eventually(lambda: active(server, SECOND), "active provider after stop retry")
    assert restored["epoch"] != epoch, restored
    assert server.readiness(HTTPStatus.OK)
    assert server.get("/fixture") == (HTTPStatus.OK, SECOND)
    events = server.events()[event_start:]
    assert_order(
        events,
        [
            (SECOND, "http-stop http-cleanup stop-failed stop cleanup-inner cleanup-outer"),
            (SECOND, "start http-start http-stop http-cleanup stop cleanup-inner cleanup-outer"),
            (FAILED, "start cleanup-inner cleanup-outer"),
            (SECOND, "start http-start"),
        ],
    )
    expected_dependents_stopped = 2
    assert events.count(f"{SECOND} http-cleanup") == expected_dependents_stopped, events
    assert events.count(f"{SECOND} stop-failed") == 1, events
    print("PASS installed stop retried without replaying completed dependent cleanup")
    return restored["epoch"]


def logged_error(path: Path, offset: int, message: str) -> bool:
    with path.open("rb") as log:
        log.seek(offset)
        return any(
            line.startswith(b"Plugin update failed:") and message.encode() in line for line in log
        )


def exercise_removal(server: Server, proc: subprocess.Popen[bytes], epoch: int) -> None:
    server.update(proc)
    eventually(
        lambda: (
            package_versions(server.snapshot()) == server.expected_versions()
            and server.readiness(HTTPStatus.SERVICE_UNAVAILABLE)
        ),
        "disabled service after removal",
    )
    assert server.get("/fixture")[0] == HTTPStatus.SERVICE_UNAVAILABLE
    assert server.events()[-5:] == [
        f"{SECOND} http-stop",
        f"{SECOND} http-cleanup",
        f"{SECOND} stop",
        f"{SECOND} cleanup-inner",
        f"{SECOND} cleanup-outer",
    ], server.events()
    server.update(proc, HTTP, FIRST)
    reinstalled = eventually(lambda: active(server, FIRST), "reinstall activation")
    assert reinstalled["epoch"] != epoch, reinstalled
    assert server.readiness(HTTPStatus.OK)
    assert server.get("/fixture") == (HTTPStatus.OK, FIRST)
    print("PASS service removal and reinstall")


def exercise_shutdown(server: Server, proc: subprocess.Popen[bytes]) -> None:
    (server.work / "release-unary").unlink()
    with ExitStack() as clients:
        request = b"GET /fixture/hold HTTP/1.1\r\nHost: localhost\r\n\r\n"
        unary = open_request(server, clients, request)
        header = open_request(server, clients, b"GET /fixture HTTP/1.1\r\nHost: local")
        body = open_request(
            server,
            clients,
            b"POST /fixture/partial HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{",
        )
        incomplete = (header, body)
        eventually(
            lambda: server.snapshot()["active_requests"] == len(incomplete) + 1,
            "admitted shutdown requests",
        )
        proc.terminate()
        for client in incomplete:
            assert client.recv(1) == b""
        assert proc.poll() is None, "shutdown ended before the dispatched response"
        server.release("release-unary")
        assert read_response(unary) == (HTTPStatus.OK, FIRST)
        assert proc.wait(timeout=2) == 0


def run(args: argparse.Namespace, work: Path) -> None:
    plugins = base_plugins(args.base_manifest) | build_plugins(args.include_dir, work)
    server = Server(work, plugins)
    with server.run(args.server) as proc:
        updated_epoch = exercise_update(server, proc)
        restored_epoch = exercise_failures(server, proc, updated_epoch)
        restored_epoch = exercise_deferred_cleanup(server, proc, restored_epoch)
        restored_epoch = exercise_interrupted_stop(server, proc, restored_epoch)
        exercise_removal(server, proc, restored_epoch)
        (work / "runtime.json").write_text(json.dumps(server.snapshot(), indent=2) + "\n")
        exercise_shutdown(server, proc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--include-dir", type=Path, required=True)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    args.server = args.server.resolve(strict=True)
    if args.evidence:
        args.evidence.mkdir()
        run(args, args.evidence.resolve())
    else:
        with TemporaryDirectory(prefix="sglang-plugin-") as work:
            run(args, Path(work))


if __name__ == "__main__":
    main()
