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
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from typing import TYPE_CHECKING

from llmd_config import write_configs

if TYPE_CHECKING:
    from collections.abc import Callable, Container, Iterator
    from types import FrameType, TracebackType

LOOPBACK = "127.0.0.1"
RANKS = 4
DEP8_RANKS = 8
SUPPORTED_RANKS = (4, DEP8_RANKS)
EPP_OFFSET = RANKS + 1
HEALTH_OFFSET = EPP_OFFSET + 1
METRICS_OFFSET = HEALTH_OFFSET + 1
MAX_PORT = 65535 - METRICS_OFFSET
EPP = "llm-d-epp-1.1.0-loopback-trailers"
ENVOY = "envoy-1.40.2"
PROXY_CPUS = 2
DEP8_PROXY_CPUS = 4
CPU_ROOT = Path("/sys/devices/system/cpu")
DRAIN_SECONDS = 30
LIBC = CDLL(None, use_errno=True)


def proxy_cpus_for(ranks: int = RANKS) -> int:
    return DEP8_PROXY_CPUS if ranks >= DEP8_RANKS else PROXY_CPUS


def port_offsets(ranks: int = RANKS) -> tuple[int, int, int]:
    epp = ranks + 1
    return epp, epp + 1, epp + 2


def max_port_for(ranks: int = RANKS) -> int:
    _, _, metrics = port_offsets(ranks)
    return 65535 - metrics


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


def epp_command(host: Path, runtime: Path, port: int, ranks: int = RANKS) -> list[str]:
    epp_off, health_off, metrics_off = port_offsets(ranks)
    body_limit = "2GiB" if ranks >= DEP8_RANKS else "512MiB"
    return [
        str(host / "bin" / EPP),
        f"--config-file={runtime}/epp.yaml",
        "--pool-name=file-discovery",
        "--pool-namespace=default",
        "--allow-experimental-plugins=true",
        f"--grpc-port={port + epp_off}",
        f"--grpc-health-port={port + health_off}",
        f"--metrics-port={port + metrics_off}",
        "--secure-serving=true",
        f"--cert-path={runtime}",
        f"--client-ca-file={runtime}/ca.crt",
        "--enable-cert-reload=false",
        "--drain-timeout=1s",
        "--max-request-body-size=64MiB",
        f"--request-body-memory-limit={body_limit}",
        "--plugin-state-staleness-threshold=2h",
        "--enable-endpoints-api=true",
        "--enable-grpc-stream-metrics=true",
        "--enable-pprof=false",
        "--tracing=false",
        "--v=0",
    ]


def envoy_command(host: Path, runtime: Path, ranks: int = RANKS) -> list[str]:
    return [
        str(host / "bin" / ENVOY),
        "-c",
        str(runtime / "envoy.yaml"),
        "--disable-hot-restart",
        "--concurrency",
        str(proxy_cpus_for(ranks)),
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


def _physical_cores(allowed: set[int]) -> list[set[int]]:
    highest = max(allowed)
    cores: list[set[int]] = []
    owners: dict[int, set[int]] = {}
    for cpu in sorted(allowed):
        path = CPU_ROOT / f"cpu{cpu}/topology/thread_siblings_list"
        siblings: set[int] = set()
        for item in path.read_text(encoding="ascii").split(","):
            first, separator, last = item.strip().partition("-")
            if not first.isdecimal() or (separator and not last.isdecimal()):
                raise ValueError(f"Invalid CPU list in {path}")
            start, end = int(first), int(last or first)
            if end < start:
                raise ValueError(f"Invalid CPU range in {path}")
            siblings.update(range(start, min(highest, end) + 1))
        siblings &= allowed
        if cpu not in siblings:
            raise ValueError(f"Missing CPU {cpu} in {path}")
        for sibling in siblings:
            if owners.setdefault(sibling, siblings) != siblings:
                raise ValueError(f"Inconsistent CPU topology in {path}")
        if cpu == min(siblings):
            cores.append(siblings)
    return cores


def _role_cpus(ranks: int = RANKS) -> dict[str, str]:
    allowed = os.sched_getaffinity(0)
    per_proxy = proxy_cpus_for(ranks)
    reserved = 2 * per_proxy
    try:
        cores = _physical_cores(allowed)
    except (OSError, ValueError):
        print("cpu_sharing=topology_unavailable")
    else:
        if len(cores) >= ranks + reserved:
            envoy = set().union(*cores[-reserved:-per_proxy])
            epp = set().union(*cores[-per_proxy:])
            return {
                "native": ",".join(map(str, sorted(allowed - envoy - epp))),
                "envoy": ",".join(map(str, sorted(envoy))),
                "epp": ",".join(map(str, sorted(epp))),
            }
        print("cpu_sharing=insufficient_cores")
    return dict.fromkeys(("native", "envoy", "epp"), ",".join(map(str, sorted(allowed))))


def _listeners(ports: Container[int]) -> Iterator[tuple[int, str, str]]:
    for family in ("tcp", "tcp6"):
        with Path(f"/proc/net/{family}").open(encoding="ascii") as rows:
            next(rows)
            for row in rows:
                fields = row.split()
                if fields[3] == "0A":
                    address, hex_port = fields[1].split(":")
                    number = int(hex_port, 16)
                    if number in ports:
                        yield number, address, fields[9]


def check_ports(port: int, ranks: int = RANKS) -> None:
    if ranks not in SUPPORTED_RANKS:
        raise ValueError(f"Expected DP ranks in {SUPPORTED_RANKS}, got {ranks}")
    limit = max_port_for(ranks)
    if not 1 <= port <= limit:
        raise ValueError(f"Expected a gateway port in 1..{limit}")
    _, _, metrics_off = port_offsets(ranks)
    ports = range(port, port + metrics_off + 1)
    for number, _, _ in _listeners(ports):
        raise OSError(f"Conflicting listener on port {number}")
    with ExitStack() as probes:
        for number in ports:
            probe = probes.enter_context(socket.socket())
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((LOOPBACK, number))
                probe.listen()
            except OSError as error:
                raise OSError(f"Cannot listen on {LOOPBACK}:{number}: {error}") from error


def _verify_sockets(pid: int, sockets: set[str]) -> None:
    for fd in Path(f"/proc/{pid}/fd").iterdir():
        with suppress(FileNotFoundError):
            sockets.discard(str(fd.readlink()))
        if not sockets:
            return
    raise RuntimeError(f"PID {pid} does not own listening sockets {sockets}")


def _owns_ports(owners: dict[int, int]) -> bool:
    listening = set()
    sockets: dict[int, set[str]] = {}
    for number, address, inode in _listeners(owners):
        if number in listening or address != "0100007F":
            raise RuntimeError(f"Conflicting listener on port {number}")
        listening.add(number)
        sockets.setdefault(owners[number], set()).add(f"socket:[{inode}]")
    for pid, expected in sockets.items():
        _verify_sockets(pid, expected)
    return listening == owners.keys()


def owns_listeners(pid: int, ports: set[int]) -> bool:
    return _owns_ports(dict.fromkeys(ports, pid))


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


def epp_snapshot(port: int, path: str, ranks: int = RANKS) -> bytes:
    _, _, metrics_off = port_offsets(ranks)
    with closing(HTTPConnection(LOOPBACK, port + metrics_off, timeout=5)) as connection:
        connection.request("GET", path)
        with connection.getresponse() as response:
            if response.status != HTTPStatus.OK:
                raise RuntimeError(f"EPP {path} returned {response.status}")
            return response.read()


def check_inventory(logs: Path, port: int, ranks: int = RANKS) -> None:
    payload = epp_snapshot(port, "/v1/endpoints", ranks=ranks)
    (logs / "epp.endpoints.json").write_bytes(payload)
    endpoints = json.loads(payload)["endpoints"]
    actual = sorted((item["rank"], item["address"], int(item["port"])) for item in endpoints)
    expected = [(rank, LOOPBACK, port + 1 + rank) for rank in range(ranks)]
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
    ranks: int = RANKS
    cpus: dict[str, str] = field(init=False)
    poller: select.poll = field(default_factory=select.poll)
    watched: dict[int, tuple[str, int]] = field(default_factory=dict)
    stopping: int = 0
    reload_pending: bool = False

    def __post_init__(self) -> None:
        if self.ranks not in SUPPORTED_RANKS:
            raise ValueError(f"Unsupported DP ranks {self.ranks}; expected {SUPPORTED_RANKS}")
        self.cpus = _role_cpus(self.ranks)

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
        cpus = self.cpus[name]
        print(f"{name}_cpus={cpus}")
        task = ["/usr/bin/taskset", "--cpu-list", cpus, *command]
        actions = []
        environment = os.environ
        if log is None:
            print(f"server={shlex.join(task)}")
        else:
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
            [*wrapper, *task],
            environment,
            file_actions=actions,
            setsigdef=(signal.SIGPIPE, signal.SIGINT, signal.SIGTERM, signal.SIGHUP),
        )
        self.stack.callback(stop_child, name, pid)
        self.watch(name, pid)
        return pid

    def start_picker(self) -> dict[int, int]:
        epp_off, _, metrics_off = port_offsets(self.ranks)
        command = epp_command(self.host, self.runtime, self.port, ranks=self.ranks)
        pid = self.start("epp", command, "epp.log")
        owners = dict.fromkeys(range(self.port + epp_off, self.port + metrics_off + 1), pid)
        self.wait_for("EPP listeners", lambda: _owns_ports(owners))
        check_inventory(self.logs, self.port, ranks=self.ranks)
        verify_picker(self.runtime, self.port + epp_off)
        return owners

    def snapshot(self, phase: str) -> None:
        failures: list[str] = []

        def save(name: str, fetch: Callable[[], bytes]) -> None:
            try:
                (self.logs / name).write_bytes(fetch())
            except (HTTPException, OSError, RuntimeError, ValueError) as error:
                failures.append(f"{name}: {error}")

        save(f"epp.{phase}.prom", lambda: epp_snapshot(self.port, "/metrics", ranks=self.ranks))
        save(f"envoy.{phase}.json", lambda: admin(self.runtime, "/stats?format=json"))
        if failures:
            raise RuntimeError("Gateway snapshot failed: " + "; ".join(failures))

    def _final_snapshot(
        self,
        _exc_type: type[BaseException] | None,
        error: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        try:
            self.snapshot("final")
        except RuntimeError as snapshot_error:
            if error is None:
                raise
            print(snapshot_error, file=sys.stderr)

    def drain(self) -> None:
        admin(self.runtime, "/drain_listeners", "POST")
        deadline = time.monotonic() + DRAIN_SECONDS
        while True:
            stats = admin(self.runtime, "/stats?filter=http.gateway.downstream_rq_active")
            if stats.strip() == b"http.gateway.downstream_rq_active: 0":
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Envoy drain timed out: {stats!r}")
            self.monitor(100)

    def serve(self, command: list[str]) -> int:
        epp_off, health_off, metrics_off = port_offsets(self.ranks)
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(signum, self.handle_signal)
        print(f"gateway_pid={os.getpid()}")
        print(f"gateway_runtime={self.runtime}\ngateway_logs={self.logs}")
        print(f"gateway_port={self.port}\nbackend_port={self.port + 1}")
        print(f"epp_port={self.port + epp_off}")
        print(f"epp_health_port={self.port + health_off}")
        print(f"epp_metrics_port={self.port + metrics_off}")
        native = self.start("native", command)
        for entry in Path("/proc/self/fd").iterdir():
            if int(entry.name) > sys.stderr.fileno() and entry.is_symlink():
                fcntl.fcntl(int(entry.name), fcntl.F_SETFD, fcntl.FD_CLOEXEC)
        ports = set(range(self.port + 1, self.port + epp_off))
        self.wait_for("native listeners", lambda: owns_listeners(native, ports), timeout=1800)
        self.wait_for("native readiness", lambda: all(ready(port) for port in sorted(ports)))
        issue_certificates(self.runtime)
        write_configs(self.runtime, self.port, self.logs, ranks=self.ranks)
        for path in sorted(self.runtime.glob("*.yaml")):
            print(f"{path.stem}_config_sha256={sha256(path)}")
        owners = self.start_picker()
        owners.update(dict.fromkeys(ports, native))
        argv = envoy_command(self.host, self.runtime, ranks=self.ranks)
        owners[self.port] = self.start("envoy", argv, "envoy.log")
        self.wait_for("gateway listeners", lambda: _owns_ports(owners))
        self.wait_for("Envoy admin readiness", lambda: _envoy_ready(self.runtime))
        self.stack.push(self._final_snapshot)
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
        return 128 + self.stopping


def _infer_ranks(command: list[str]) -> int:
    for idx, arg in enumerate(command):
        if arg == "--dp" and idx + 1 < len(command) and command[idx + 1].isdecimal():
            return int(command[idx + 1])
        if arg.startswith("--dp=") and arg[5:].isdecimal():
            return int(arg[5:])
    return RANKS


def parse_cli(argv: list[str]) -> tuple[int, int, Path, list[str]]:
    ranks: int | None = None
    index = 0
    if index < len(argv) and argv[index] == "--ranks":
        ranks = int(argv[index + 1])
        index += 2
    elif index < len(argv) and argv[index].startswith("--ranks="):
        ranks = int(argv[index].split("=", 1)[1])
        index += 1
    port = int(argv[index])
    host = Path(argv[index + 1])
    command = argv[index + 2 :]
    return ranks if ranks is not None else _infer_ranks(command), port, host, command


def main() -> int:
    ranks, port, host, command = parse_cli(sys.argv[1:])
    check_ports(port, ranks=ranks)
    os.umask(0o077)
    with ExitStack() as stack:
        runtime = tempfile.TemporaryDirectory(prefix="llmd-", dir=os.getenv("XDG_RUNTIME_DIR"))
        gateway = Gateway(
            port, host, Path(stack.enter_context(runtime)), private_logs(host), stack, ranks=ranks
        )
        return gateway.serve(command)


if __name__ == "__main__":
    sys.exit(main())
