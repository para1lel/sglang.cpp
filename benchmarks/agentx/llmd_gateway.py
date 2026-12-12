from __future__ import annotations

import fcntl
import hashlib
import json
import os
import select
import shlex
import signal
import socket
import ssl
import sys
import tempfile
import time
from contextlib import ExitStack, closing, suppress
from ctypes import CDLL, get_errno
from dataclasses import dataclass, field
from http import HTTPStatus
from http.client import HTTPConnection
from pathlib import Path
from typing import TYPE_CHECKING

from llmd_config import write_configs

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import FrameType

LOOPBACK = "127.0.0.1"
RANKS = 4
EPP_OFFSET = RANKS + 1
HEALTH_OFFSET = EPP_OFFSET + 1
METRICS_OFFSET = HEALTH_OFFSET + 1
MAX_PORT = 65535 - METRICS_OFFSET
EPP = "llm-d-epp-1.1.0-loopback"
ENVOY = "envoy-1.40.2"
DRAIN_SECONDS = 30
LIBC = CDLL(None, use_errno=True)


def gateway_environment(runtime: Path) -> dict[str, str]:
    return {"PATH": "/usr/sbin:/usr/bin:/bin", "HOME": str(runtime), "CUDA_VISIBLE_DEVICES": ""}


def run_tool(runtime: Path, command: list[str]) -> None:
    pid = os.posix_spawn(command[0], command, gateway_environment(runtime))
    status = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    if status:
        raise RuntimeError(f"Gateway tool exited with status {status}: {shlex.join(command)}")


def issue_certificates(runtime_dir: Path) -> None:
    ca = runtime_dir / "ca.crt"
    key = runtime_dir / "ca.key"
    base = [
        "/usr/bin/openssl",
        "req",
        "-x509",
        "-newkey",
        "ec",
        "-pkeyopt",
        "ec_paramgen_curve:prime256v1",
        "-noenc",
        "-days",
        "1",
        "-config",
        os.devnull,
    ]
    run_tool(
        runtime_dir,
        [
            *base,
            "-subj",
            "/CN=llm-d",
            "-keyout",
            str(key),
            "-out",
            str(ca),
            "-addext",
            "basicConstraints=critical,CA:TRUE,pathlen:0",
            "-addext",
            "keyUsage=critical,keyCertSign",
            "-addext",
            "subjectKeyIdentifier=hash",
        ],
    )
    try:
        for name, stem, usage in (("epp", "tls", "serverAuth"), ("envoy", "client", "clientAuth")):
            run_tool(
                runtime_dir,
                [
                    *base,
                    "-CA",
                    str(ca),
                    "-CAkey",
                    str(key),
                    "-subj",
                    f"/CN={name}",
                    "-keyout",
                    str(runtime_dir / f"{stem}.key"),
                    "-out",
                    str(runtime_dir / f"{stem}.crt"),
                    "-addext",
                    "basicConstraints=critical,CA:FALSE",
                    "-addext",
                    "keyUsage=critical,digitalSignature",
                    "-addext",
                    "authorityKeyIdentifier=keyid:always",
                    "-addext",
                    f"extendedKeyUsage={usage}",
                    "-addext",
                    f"subjectAltName=DNS:{name}",
                ],
            )
    finally:
        key.unlink()


def epp_command(host: Path, runtime: Path, port: int) -> list[str]:
    return [
        str(host / "bin" / EPP),
        f"--config-file={runtime}/epp.yaml",
        "--pool-name=file-discovery",
        "--pool-namespace=default",
        "--allow-experimental-plugins=true",
        f"--grpc-port={port + EPP_OFFSET}",
        f"--grpc-health-port={port + HEALTH_OFFSET}",
        f"--metrics-port={port + METRICS_OFFSET}",
        "--secure-serving=true",
        f"--cert-path={runtime}",
        f"--client-ca-file={runtime}/ca.crt",
        "--enable-cert-reload=false",
        "--max-request-body-size=64MiB",
        "--request-body-memory-limit=512MiB",
        "--plugin-state-staleness-threshold=2h",
        "--enable-endpoints-api=true",
        "--enable-grpc-stream-metrics=true",
        "--enable-pprof=false",
        "--tracing=false",
        "--v=0",
    ]


def envoy_command(host: Path, runtime: Path) -> list[str]:
    return [
        str(host / "bin" / ENVOY),
        "-c",
        str(runtime / "envoy.yaml"),
        "--disable-hot-restart",
        "--concurrency",
        "2",
        "--drain-strategy",
        "immediate",
        "--drain-time-s",
        str(DRAIN_SECONDS),
    ]


def private_logs(host: Path) -> Path:
    requested = os.environ.get("AGENTX_GATEWAY_LOG_DIR")
    if requested:
        logs = Path(requested).absolute()
        logs.mkdir(mode=0o700)
        return logs
    cache = host / "cache"
    cache.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="llmd-", dir=cache))


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def check_ports(port: int) -> None:
    if not 1 <= port <= MAX_PORT:
        raise ValueError(f"Expected a gateway port in 1..{MAX_PORT}")
    for number in range(port, port + METRICS_OFFSET + 1):
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((LOOPBACK, number))
            except OSError as error:
                raise OSError(f"Cannot bind {LOOPBACK}:{number}: {error}") from error


def owns_listeners(pid: int, ports: set[int]) -> bool:
    process = Path(f"/proc/{pid}")
    listening: dict[int, str] = {}
    with (process / "net/tcp").open(encoding="ascii") as rows:
        next(rows)
        for row in rows:
            fields = row.split()
            if fields[3] != "0A":
                continue
            address, hex_port = fields[1].split(":")
            number = int(hex_port, 16)
            if number not in ports:
                continue
            if number in listening or address != "0100007F":
                raise RuntimeError(f"Conflicting listener on port {number}")
            listening[number] = f"socket:[{fields[9]}]"
    if not listening:
        return False
    sockets = set()
    for fd in (process / "fd").iterdir():
        with suppress(FileNotFoundError):
            sockets.add(str(fd.readlink()))
    if not sockets.issuperset(listening.values()):
        raise RuntimeError(f"PID {pid} does not own listeners {listening}")
    return listening.keys() == ports


def verify_picker(runtime: Path, port: int) -> None:
    context = ssl.create_default_context(cafile=runtime / "ca.crt")
    context.load_cert_chain(runtime / "client.crt", runtime / "client.key")
    context.set_alpn_protocols(["h2"])
    with (
        socket.create_connection((LOOPBACK, port), timeout=5) as connection,
        context.wrap_socket(connection, server_hostname="epp") as tls,
    ):
        if tls.selected_alpn_protocol() != "h2":
            raise RuntimeError("EPP did not negotiate HTTP/2")


def epp_snapshot(port: int, path: str) -> bytes:
    with closing(HTTPConnection(LOOPBACK, port + METRICS_OFFSET, timeout=5)) as connection:
        connection.request("GET", path)
        with connection.getresponse() as response:
            if response.status != HTTPStatus.OK:
                raise RuntimeError(f"EPP {path} returned {response.status}")
            return response.read()


def check_inventory(logs: Path, port: int) -> None:
    payload = epp_snapshot(port, "/v1/endpoints")
    (logs / "epp.endpoints.json").write_bytes(payload)
    endpoints = json.loads(payload)["endpoints"]
    actual = sorted((item["rank"], item["address"], int(item["port"])) for item in endpoints)
    expected = [(rank, LOOPBACK, port + 1 + rank) for rank in range(RANKS)]
    if actual != expected:
        raise RuntimeError(f"Unexpected EPP inventory: {actual}")


def ready(port: int) -> bool:
    with closing(HTTPConnection(LOOPBACK, port, timeout=5)) as connection:
        connection.request("GET", "/ready")
        with connection.getresponse() as response:
            return response.status == HTTPStatus.OK and json.load(response).get("ready") is True


def _admin_request(runtime: Path, path: str, method: str) -> tuple[int, bytes]:
    with closing(HTTPConnection(LOOPBACK)) as connection, socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(5)
        sock.connect(str(runtime / "admin.sock"))
        connection.sock = sock
        connection.request(method, path)
        with connection.getresponse() as response:
            return response.status, response.read()


def admin(runtime: Path, path: str, method: str = "GET") -> bytes:
    status, body = _admin_request(runtime, path, method)
    if status != HTTPStatus.OK:
        raise RuntimeError(f"Envoy {path} returned {status}")
    return body


def _envoy_ready(runtime: Path) -> bool:
    try:
        status, _ = _admin_request(runtime, "/ready", "GET")
    except (FileNotFoundError, ConnectionRefusedError):
        return False
    if status == HTTPStatus.SERVICE_UNAVAILABLE:
        return False
    if status != HTTPStatus.OK:
        raise RuntimeError(f"Envoy /ready returned {status}")
    return True


def stop_child(name: str, pid: int) -> None:
    deadline = time.monotonic() + (60 if name == "native" else 10)
    with suppress(ProcessLookupError):
        os.kill(pid, signal.SIGTERM)
    while not os.waitid(os.P_PID, pid, os.WNOHANG | os.WNOWAIT | os.WEXITED):
        if time.monotonic() >= deadline:
            print(f"Forcing shutdown of {name} group {pid}", file=sys.stderr)
            break
        time.sleep(0.1)
    with suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGKILL)
    status = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    print(f"{name}_exit={status}")


@dataclass
class Gateway:
    port: int
    host: Path
    runtime: Path
    logs: Path
    stack: ExitStack
    poller: select.poll = field(default_factory=select.poll)
    watched: dict[int, tuple[str, int]] = field(default_factory=dict)
    stopping: int = 0
    reload_pending: bool = False

    def handle_signal(self, signum: int, _frame: FrameType | None) -> None:
        if signum == signal.SIGHUP:
            self.reload_pending = True
        else:
            self.stopping = signum

    def monitor(self, timeout_ms: int = 0) -> None:
        events = self.poller.poll(timeout_ms)
        if events:
            name, pid = self.watched[events[0][0]]
            raise RuntimeError(f"{name} ({pid}) exited unexpectedly, see {self.logs}")

    def wait_for(self, label: str, condition: Callable[[], bool], timeout: int = 60) -> None:
        deadline = time.monotonic() + timeout
        while not self.stopping:
            self.monitor()
            if condition():
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for {label}, see {self.logs}")
            self.monitor(500)
        raise SystemExit(128 + self.stopping)

    def watch(self, name: str, pid: int) -> None:
        fd = LIBC.pidfd_open(pid, 0)
        if fd < 0:
            error = get_errno()
            raise OSError(error, os.strerror(error))
        self.stack.callback(os.close, fd)
        self.poller.register(fd, select.POLLIN)
        self.watched[fd] = (name, pid)
        print(f"{name}_pid={pid}")

    def start(self, name: str, command: list[str], log: str | None = None) -> int:
        self.monitor()
        if self.stopping:
            raise SystemExit(128 + self.stopping)
        actions = []
        environment = os.environ
        if log is not None:
            print(f"{name}_command={shlex.join(command)}")
            environment = gateway_environment(self.runtime)
            flags = os.O_CREAT | os.O_WRONLY | os.O_EXCL
            actions = [
                (os.POSIX_SPAWN_OPEN, 1, str(self.logs / log), flags, 0o600),
                (os.POSIX_SPAWN_DUP2, 1, 2),
            ]
        death_signal = "TERM" if name == "native" else "KILL"
        wrapper = ["/usr/bin/setsid", "/usr/bin/setpriv", "--pdeathsig", death_signal, "--"]
        pid = os.posix_spawn(
            wrapper[0],
            [*wrapper, *command],
            environment,
            file_actions=actions,
            setsigdef=(signal.SIGPIPE, signal.SIGINT, signal.SIGTERM, signal.SIGHUP),
        )
        self.stack.callback(stop_child, name, pid)
        self.watch(name, pid)
        return pid

    def start_picker(self) -> None:
        command = epp_command(self.host, self.runtime, self.port)
        pid = self.start("epp", command, "epp.log")
        ports = set(range(self.port + EPP_OFFSET, self.port + METRICS_OFFSET + 1))
        self.wait_for("EPP listeners", lambda: owns_listeners(pid, ports))
        check_inventory(self.logs, self.port)
        verify_picker(self.runtime, self.port + EPP_OFFSET)

    def snapshot(self, phase: str) -> None:
        self.monitor()
        (self.logs / f"epp.{phase}.prom").write_bytes(epp_snapshot(self.port, "/metrics"))
        stats = admin(self.runtime, "/stats?format=json")
        (self.logs / f"envoy.{phase}.json").write_bytes(stats)

    def drain(self) -> None:
        admin(self.runtime, "/drain_listeners", "POST")
        deadline = time.monotonic() + DRAIN_SECONDS
        while time.monotonic() < deadline:
            stats = admin(self.runtime, "/stats?filter=http.gateway.downstream_rq_active")
            if stats.strip() == b"http.gateway.downstream_rq_active: 0":
                return
            self.monitor(100)
        raise TimeoutError(f"Envoy drain timed out: {stats!r}")

    def serve(self, command: list[str]) -> int:
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(signum, self.handle_signal)
        print(f"gateway_runtime={self.runtime}\ngateway_logs={self.logs}")
        print(f"gateway_port={self.port}\nbackend_port={self.port + 1}")
        print(f"epp_port={self.port + EPP_OFFSET}")
        print(f"epp_health_port={self.port + HEALTH_OFFSET}")
        print(f"epp_metrics_port={self.port + METRICS_OFFSET}")
        native = self.start("native", command)
        for entry in Path("/proc/self/fd").iterdir():
            if int(entry.name) > sys.stderr.fileno() and entry.is_symlink():
                fcntl.fcntl(int(entry.name), fcntl.F_SETFD, fcntl.FD_CLOEXEC)
        ports = set(range(self.port + 1, self.port + EPP_OFFSET))
        self.wait_for("native listeners", lambda: owns_listeners(native, ports), timeout=1800)
        self.wait_for("native readiness", lambda: all(ready(port) for port in sorted(ports)))
        issue_certificates(self.runtime)
        write_configs(self.runtime, self.port, self.logs)
        for path in sorted(self.runtime.glob("*.yaml")):
            print(f"{path.stem}_config_sha256={sha256(path)}")
        self.start_picker()
        argv = envoy_command(self.host, self.runtime)
        envoy = self.start("envoy", argv, "envoy.log")
        self.wait_for("Envoy listener", lambda: owns_listeners(envoy, {self.port}))
        self.wait_for("Envoy admin readiness", lambda: _envoy_ready(self.runtime))
        for name in ("tls.key", "client.key"):
            (self.runtime / name).unlink()
        self.wait_for("gateway readiness", lambda: ready(self.port))
        self.snapshot("ready")
        for name, pid in self.watched.values():
            print(f"{name}_sha256={sha256(Path(f'/proc/{pid}/exe'))}")
        self.monitor()
        if self.stopping:
            raise SystemExit(128 + self.stopping)
        print(f"gateway_ready=1\nserver_ready=http://{LOOPBACK}:{self.port}")
        while not self.stopping:
            if self.reload_pending:
                self.reload_pending = False
                os.kill(native, signal.SIGHUP)
            self.monitor(500)
        self.drain()
        self.snapshot("final")
        return 128 + self.stopping


def main() -> int:
    port, host = int(sys.argv[1]), Path(sys.argv[2])
    check_ports(port)
    os.umask(0o077)
    with ExitStack() as stack:
        runtime = tempfile.TemporaryDirectory(prefix="llmd-", dir=os.getenv("XDG_RUNTIME_DIR"))
        gateway = Gateway(port, host, Path(stack.enter_context(runtime)), private_logs(host), stack)
        return gateway.serve(sys.argv[3:])


if __name__ == "__main__":
    sys.exit(main())
