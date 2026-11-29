"""Observe and control the real LMCache Unix transport for live prefix tests."""

from __future__ import annotations

import dataclasses
import os
import select
import socket
import socketserver
import struct
import threading
from contextlib import ExitStack, contextmanager
from ctypes import addressof, create_string_buffer, string_at
from hashlib import sha256
from importlib import import_module
from io import BytesIO
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic, perf_counter_ns, sleep, time_ns
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping, Sequence
    from types import TracebackType

    from cuda.bindings.runtime import cudaError_t
    from lmcache.v1.distributed.api import ObjectKey
    from lmcache.v1.memory_management import MemoryObj
    from sglang_gpu_transfer import DeviceCopies, GdnRecord, NativeRecord, Transfer
    from sglang_lmcache import SocketServer

HEADER = struct.Struct("!4sIQ")
MAGIC = b"SLC3"
READY, LOOKUP, RESET, ERASE, LEASE = 1, 2, 5, 6, 8
PREFIX_DETAIL, RANK_GET, RANK_PUT = range(9, 12)
TRANSFERS = (RANK_GET, RANK_PUT)
WIRE_VERSION = b"0.5.8+native-v5"
ADMISSION = struct.Struct("!16s16sI")
RECEIPT = struct.Struct("!QQQI")
GQA, GDN, DRAFT = range(1, 4)
TIMEOUT = 30
BLOCK_TOKENS = 256
PAGE_TOKENS = 128
PAGE_MAP_FLAG = 0x80000000
MAX_CONTROL_REPLY_BYTES = 4096
LEASE_ADMITTED = 4


def require(condition: object) -> None:
    if not condition:
        raise AssertionError


def receive(sock: socket.socket, size: int) -> bytes:
    payload = bytearray(size)
    pending = memoryview(payload)
    while pending:
        count = sock.recv_into(pending)
        if not count:
            raise EOFError("Incomplete LMCache frame")
        pending = pending[count:]
    return bytes(payload)


def header(sock: socket.socket) -> tuple[bytes, int, int]:
    raw = receive(sock, HEADER.size)
    magic, code, size = HEADER.unpack(raw)
    if magic != MAGIC:
        raise ValueError("Unexpected LMCache frame magic")
    return raw, code, size


def _reply(sock: socket.socket) -> tuple[bytes, int, bytes]:
    raw, status, size = header(sock)
    return raw, status, receive(sock, size)


def field(value: bytes) -> bytes:
    return struct.pack("!H", len(value)) + value


def key_body(key: tuple[int, bytes]) -> bytes:
    family, identity = key
    return bytes((family,)) + field(identity)


def send(sock: socket.socket, namespace: str, opcode: int, payload: bytes) -> tuple[int, int]:
    body = field(namespace.encode("utf-8")) + payload
    sock.sendall(HEADER.pack(MAGIC, opcode, len(body)) + body)
    _, status, size = header(sock)
    return status, size


@contextmanager
def serve_daemon(server: SocketServer) -> Generator[None, None, None]:
    worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
    worker.start()
    with ExitStack() as stack:
        stack.callback(worker.join)
        stack.callback(server.close)
        yield


@contextmanager
def open_daemon(path: Path | str) -> Generator[socket.socket, None, None]:
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(TIMEOUT)
        sock.connect(str(path))
        yield sock


def admit(sock: socket.socket, namespace: str, opcode: int, payload: bytes) -> bytes:
    require(send(sock, namespace, opcode, payload) == (LEASE_ADMITTED, ADMISSION.size))
    return receive(sock, ADMISSION.size)


def control(
    path: Path | str, namespace: str, opcode: int, payload: bytes = b""
) -> tuple[int, bytes]:
    with open_daemon(path) as sock:
        status, size = send(sock, namespace, opcode, payload)
        if size > MAX_CONTROL_REPLY_BYTES:
            raise ValueError("Unexpected LMCache control reply size")
        return status, receive(sock, size)


def _receive_gdn(path: Path, namespace: str, payload: bytes, size: int) -> None:
    with open_daemon(path) as sock:
        admission = admit(sock, namespace, RANK_GET, payload)
        _, _, pid = ADMISSION.unpack(admission)
        pidfd = os.pidfd_open(pid)
        try:
            sock.sendall(b"\x01")
            _, status, length = header(sock)
            require((status, length) == (0, RECEIPT.size))
            require(RECEIPT.unpack(receive(sock, length)) == (0, size, 0, 0))
        finally:
            sock.close()
            try:
                while not select.select([pidfd], [], [], 0.1)[0]:
                    try:
                        if control(path, namespace, LEASE, admission[:32]) == (0, b""):
                            break
                    except (OSError, EOFError):
                        continue
            finally:
                os.close(pidfd)


def restore_gdn(
    path: Path,
    namespace: str,
    device: tuple[int, str],
    key: tuple[int, bytes],
    record: dict[str, int | list[int]],
) -> str:
    torch = import_module("torch")
    cuda = import_module("cuda.bindings.runtime")
    ordinal, uuid = device

    def checked(result: tuple) -> list:
        status, *values = result
        if int(status):
            raise RuntimeError(f"CUDA GDN-only test transfer failed: {status}")
        return values

    size = record["bytes"]
    received = []
    with torch.cuda.device(ordinal), ExitStack() as cleanup:
        (address,) = checked(cuda.cudaMalloc(size))
        cleanup.callback(lambda: checked(cuda.cudaFree(address)))
        (memory,) = checked(cuda.cudaIpcGetMemHandle(address))
        allocation = struct.pack("!I64sQ", 1, string_at(memory.getPtr(), 64), size)
        gdn = struct.pack("!I64s", record["endpoint"], key[1])
        offset = 0
        for width in record["widths"]:
            gdn += struct.pack("!IQQ", 0, offset, width)
            offset += width
        require(offset == size)
        host = create_string_buffer(size)
        stream = torch.cuda.current_stream()
        for fill in (0x2B, 0xAB):
            checked(cuda.cudaMemsetAsync(address, fill, size, stream.cuda_stream))
            event = torch.cuda.Event(interprocess=True)
            event.record(stream)
            payload = bytes.fromhex(uuid) + event.ipc_handle() + allocation + bytes(16) + gdn
            _receive_gdn(path, namespace, payload, size)
            checked(
                cuda.cudaMemcpy(
                    addressof(host), address, size, cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost
                )
            )
            received.append(sha256(host).hexdigest())
        if not (received[0] == received[1]):
            raise AssertionError("GDN-only DMA did not fully overwrite its destination")
    return received[0]


def _prior_inventory(read: Callable[[int], bytes], records: list[dict[str, int]]) -> dict:
    count, draft_required = struct.unpack("!BB", read(2))
    anchors = [struct.unpack("!I64s", read(68)) for _ in range(count)]
    highest = anchors[-1][0] if anchors else 0
    complete = {
        (record["family"], record["end"] + (record["family"] == DRAFT))
        for record in records
        if record["tokens"] == BLOCK_TOKENS
    }
    prerequisites = [
        (family, end, read(64))
        for family, first in ((GQA, BLOCK_TOKENS), (DRAFT, BLOCK_TOKENS + 1))
        if family != DRAFT or draft_required
        for end in range(first, highest, BLOCK_TOKENS)
        if (family, end) not in complete
    ]
    return {
        "prior_gdn": {"draft_required": bool(draft_required), "anchors": anchors},
        "prior_prerequisites": prerequisites,
    }


def _prefix_inventory(body: bytes) -> dict:
    gqa, draft, count = struct.unpack("!III", body[:12])
    checkpoints = list(struct.iter_unpack("!IB", body[12:]))
    if len(checkpoints) != count:
        raise ValueError("Invalid prefix inventory response length")
    return {"gqa": gqa, "draft": draft, "checkpoints": checkpoints}


def _transfer_metadata(
    entry: dict, read: Callable[[int], bytes], number: Callable[[int], int]
) -> None:
    entry["device"] = read(16).hex()
    read(64)
    entry["allocations"] = number(4)
    read(72 * entry["allocations"])
    records = []
    for family, layers in ((GQA, 16), (DRAFT, 1)):
        begin, end = number(4), number(4)
        if begin == end == 0:
            continue
        kv_heads = number(4)
        pages = number(4)
        read(4 * 12)
        if pages & PAGE_MAP_FLAG:
            count = (end + PAGE_TOKENS - 1) // PAGE_TOKENS - begin // PAGE_TOKENS
            if count < 0:
                raise ValueError("Invalid mapped LMCache extent")
            entry.setdefault("page_maps", {})[family] = tuple(
                page for (page,) in struct.iter_unpack("!I", read(4 * count))
            )
        for start in range(begin, end, BLOCK_TOKENS):
            entry["keys"].append((family, read(64)))
            tokens = min(BLOCK_TOKENS, end - start)
            records.append(
                {
                    "bytes": tokens * layers * kv_heads * 528,
                    "tokens": tokens,
                    "family": family,
                    "begin": start,
                    "end": start + tokens,
                }
            )
    endpoint = number(4)
    if endpoint:
        entry["keys"].append((GDN, read(64)))
        widths = []
        for _ in range(4):
            read(12)
            widths.append(number(8))
        records.append(
            {
                "bytes": sum(widths),
                "tokens": 0,
                "family": GDN,
                "endpoint": endpoint,
                "widths": widths,
            }
        )
    entry["records"] = records
    if entry["opcode"] == RANK_PUT:
        entry.update(_prior_inventory(read, records))


def frame_metadata(opcode: int, payload: bytes) -> dict:
    view = BytesIO(payload)

    def read(size: int) -> bytes:
        part = view.read(size)
        if len(part) != size:
            raise ValueError("Incomplete LMCache request metadata")
        return part

    def number(size: int) -> int:
        return int.from_bytes(read(size), "big")

    entry = {"opcode": opcode, "namespace": read(number(2)).decode(), "keys": []}
    if opcode in TRANSFERS:
        _transfer_metadata(entry, read, number)
    elif opcode == READY:
        entry["devices"] = [read(16).hex() for _ in range((len(payload) - view.tell()) // 16)]
    elif opcode == PREFIX_DETAIL:
        count, draft = struct.unpack("!IB", read(5))
        digests = read(64 * count)
        entry["coverage_query"] = {
            "count": count,
            "draft": draft,
            "rank_key": digests[:64].decode("ascii"),
        }
    elif opcode == LEASE:
        entry["incarnation"], entry["lease"] = read(16).hex(), read(16).hex()
    elif opcode in (LOOKUP, ERASE):
        count = number(4) if opcode == LOOKUP else 1
        entry["keys"] = [(number(1), read(number(2))) for _ in range(count)]
    if view.read(1):
        raise ValueError("Trailing LMCache request metadata")
    return entry


@dataclasses.dataclass(frozen=True)
class BarrierSelection:
    skip: int = 0
    endpoint: int | None = None


@dataclasses.dataclass(eq=False, kw_only=True)
class Barrier:
    opcode: int
    phase: str
    drop: bool
    family: int | None
    device: str | None
    skip: int
    endpoint: int | None
    entered: threading.Event = dataclasses.field(default_factory=threading.Event, init=False)
    release: threading.Event = dataclasses.field(default_factory=threading.Event, init=False)
    finished: threading.Event = dataclasses.field(default_factory=threading.Event, init=False)
    entry: dict | None = dataclasses.field(default=None, init=False)

    def wait(self) -> dict | None:
        if not self.entered.wait(TIMEOUT):
            raise TimeoutError("Expected real LMCache reply did not reach the relay")
        return self.entry

    def matches(self, entry: dict, phase: str) -> bool:
        return (
            not self.release.is_set()
            and not self.entered.is_set()
            and entry["opcode"] == self.opcode
            and phase == self.phase
            and entry["status"] == (LEASE_ADMITTED if phase == "arm" else 0)
            and (self.device is None or entry.get("device") == self.device)
            and (
                self.endpoint is None
                or any(
                    record.get("endpoint") == self.endpoint for record in entry.get("records", ())
                )
            )
            and (self.family is None or any(family == self.family for family, _ in entry["keys"]))
        )


class Request(socketserver.BaseRequestHandler):
    def forward_arm(self, remote: socket.socket, entry: dict) -> tuple[bytes, int, bytes] | None:
        raw, status, body = _reply(remote)
        if status != LEASE_ADMITTED:
            return raw, status, body
        incarnation, token, pid = ADMISSION.unpack(body)
        peer, _, _ = struct.unpack(
            "3i", remote.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
        )
        if pid != peer:
            raise ValueError("Lease admission does not name the upstream daemon")
        self.request.sendall(raw + body)
        arm = receive(self.request, 1)
        if arm != b"\x01":
            raise ValueError("Invalid native lease arm")
        remote.sendall(arm)
        entry.update(
            incarnation=incarnation.hex(),
            lease=token.hex(),
            daemon_pid=pid,
            status=LEASE_ADMITTED,
            armed_ns=perf_counter_ns(),
        )
        if not self.deliver(entry, "arm"):
            return None
        return _reply(remote)

    def deliver(self, entry: dict, phase: str) -> bool:
        barrier = self.server.observe(entry, phase)
        if barrier is None:
            return True
        if not barrier.release.wait(TIMEOUT):
            raise TimeoutError("LMCache relay barrier was not released")
        if phase == "reply":
            entry["barrier_open_unix_ns"] = time_ns()
        if barrier.drop:
            entry["forwarded"] = False
        return not barrier.drop

    def handle(self) -> None:
        self.request.settimeout(TIMEOUT)
        entry = None
        phase = "client header"
        try:
            raw, opcode, size = header(self.request)
            phase = f"opcode {opcode} client payload ({size} bytes)"
            payload = receive(self.request, size)
            phase = f"opcode {opcode} metadata ({size} bytes)"
            entry = frame_metadata(opcode, payload)
            phase = f"opcode {opcode} daemon request"
            with open_daemon(self.server.upstream) as remote:
                remote.sendall(raw + payload)
                phase = f"opcode {opcode} daemon reply"
                if opcode in TRANSFERS:
                    result = self.forward_arm(remote, entry)
                    if result is None:
                        return
                    reply, status, body = result
                    if status == 0:
                        entry["receipt"] = RECEIPT.unpack(body)
                else:
                    reply, status, body = _reply(remote)
                    if opcode == PREFIX_DETAIL and status == 0:
                        entry["coverage"] = _prefix_inventory(body)
                entry.update(status=status, response_bytes=len(body), reply_ns=perf_counter_ns())
                phase = f"opcode {opcode} forwarding reply"
                if self.deliver(entry, "reply"):
                    self.request.sendall(reply + body)
                    entry["forwarded"] = True
        except (ConnectionError, EOFError, TimeoutError, ValueError, struct.error) as error:
            with self.server.guard:
                self.server.errors.append(f"{phase}: {error}")
        finally:
            self.server.completed(entry)


class Relay(socketserver.ThreadingUnixStreamServer):
    request_queue_size = 64

    def __init__(self, path: Path | str, upstream: Path | str) -> None:
        self.upstream = upstream
        self.guard = threading.Lock()
        self.entries: list[dict] = []
        self.errors: list[str] = []
        self.barriers: list[Barrier] = []
        super().__init__(str(path), Request)

    def __enter__(self) -> Relay:
        self.thread = threading.Thread(target=self.serve_forever)
        self.thread.start()
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        for barrier in self.barriers:
            barrier.release.set()
        self.shutdown()
        self.thread.join()
        self.server_close()

    def observe(self, entry: dict, phase: str) -> Barrier | None:
        with self.guard:
            if phase == "reply":
                self.entries.append(entry)
            for barrier in self.barriers:
                if not barrier.matches(entry, phase):
                    continue
                if barrier.skip:
                    barrier.skip -= 1
                    return None
                if phase == "arm":
                    self.entries.append(entry)
                barrier.entry = entry
                barrier.entered.set()
                return barrier
        return None

    def completed(self, entry: dict | None) -> None:
        with self.guard:
            for barrier in self.barriers:
                if entry is not None and barrier.entry is entry:
                    barrier.finished.set()

    def arm(
        self,
        opcode: int,
        target: int | str | None = None,
        *,
        phase: str = "reply",
        drop: bool = False,
        **selection: int | None,
    ) -> Barrier:
        with self.guard:
            self.barriers[:] = [
                barrier
                for barrier in self.barriers
                if not barrier.finished.is_set()
                and (barrier.entered.is_set() or not barrier.release.is_set())
            ]
            selected = BarrierSelection(**selection)
            if any(
                selected.endpoint is None
                or barrier.endpoint is None
                or selected.endpoint == barrier.endpoint
                for barrier in self.barriers
            ):
                raise ValueError("LMCache relay already has an outstanding barrier")
            barrier = Barrier(
                opcode=opcode,
                phase=phase,
                drop=drop,
                family=target if isinstance(target, int) else None,
                device=target if isinstance(target, str) else None,
                skip=selected.skip,
                endpoint=selected.endpoint,
            )
            self.barriers.append(barrier)
            return barrier

    def since(self, index: int = 0) -> list[dict]:
        with self.guard:
            return [dict(entry) for entry in self.entries[index:]]


def arm_device_fence(directory: Path) -> Path:
    attempt = Path(mkdtemp(prefix="get-", dir=directory))
    marker = attempt / "arm"
    marker.symlink_to(attempt.resolve())
    marker.replace(directory / "arm")
    return attempt


def install_device_fence(directory: Path | str) -> None:
    """Hold one real H2D operation before its stream fence and CUDA IPC unmap."""
    gpu = import_module("sglang_gpu_transfer")

    path = Path(directory)
    local = threading.local()
    run = gpu.DeviceCopies.run
    batch = gpu.runtime.cudaMemcpy3DBatchAsync
    serial = gpu.device_ops.execute_object_group_transfer
    claim = threading.Lock()

    def gated_run(
        copies: DeviceCopies,
        transfer: Transfer,
        records: Sequence[NativeRecord | GdnRecord],
        objects: Mapping[ObjectKey, MemoryObj],
        *,
        store: bool,
    ) -> None:
        local.retrieve = not store
        try:
            run(copies, transfer, records, objects, store=store)
        finally:
            local.retrieve = False

    def hold_retrieve() -> None:
        if not getattr(local, "retrieve", False):
            return
        with claim:
            armed = path / "arm"
            try:
                claimed = armed.replace(path / f"claimed-{os.getpid()}")
            except FileNotFoundError:
                return
            attempt = claimed.readlink()
            claimed.unlink()
        (attempt / "entered").touch()
        deadline = monotonic() + TIMEOUT
        while not (attempt / "release").exists() and monotonic() < deadline:
            sleep(0.01)
        if not (attempt / "release").exists():
            raise TimeoutError("Real LMCache stream fence was not released")

    def gated_batch(*args: object) -> tuple[cudaError_t, ...]:
        result = batch(*args)
        if int(result[0]) == 0:
            hold_retrieve()
        return result

    def gated_serial(*args: object) -> object:
        result = serial(*args)
        hold_retrieve()
        return result

    gpu.DeviceCopies.run = gated_run
    gpu.runtime.cudaMemcpy3DBatchAsync = gated_batch
    gpu.device_ops.execute_object_group_transfer = gated_serial


if __name__ == "__main__":
    import runpy

    install_device_fence(os.environ["SGLANG_TEST_FENCE_DIR"])
    runpy.run_module("lmcache.v1.multiprocess.server", run_name="__main__", alter_sys=True)
