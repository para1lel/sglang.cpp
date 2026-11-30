"""Exercise ranked BatchCache workers through the Unix daemon with controlled CPU receipts."""

from __future__ import annotations

import select
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from typing import TYPE_CHECKING

from lmcache_relay import GDN, RECEIPT, require, serve_daemon

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/lmcache"))
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / ".agents/checks"))
from sglang_lmcache import GdnEndpoints, SocketServer
from tool_process import start_executable

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable

    from lmcache.v1.distributed.api import ObjectKey
    from sglang_gpu_transfer import GdnRecord, Transfer
    from sglang_lmcache import Request

RANK_DEVICES = (bytes([1]) + bytes(15), bytes([2]) + bytes(15))
GDN_FIXTURE_BYTES = 4


class ControlledRecords:
    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.entered = (Event(), Event())
        self.release = Event()
        self.storage = self
        self.resets = 0
        self.gdn_endpoints = GdnEndpoints()
        self.digests: list[bytes] = []

    @contextmanager
    def read(self, keys: Iterable[ObjectKey]) -> Generator[dict[ObjectKey, GdnRecord], None, None]:
        self.digests.extend(key.chunk_hash for key in keys)
        yield {}

    def clear(self) -> None:
        self.resets += 1
        if self.mode == "reset-error":
            raise ValueError("injected shared reset error")

    def transfer(self, view: Transfer, *, store: bool) -> tuple[int, bytes]:
        rank = RANK_DEVICES.index(bytes(view.device))
        (checkpoint,) = view.records
        require(checkpoint.key.object_group_id == GDN)
        require(checkpoint.size == GDN_FIXTURE_BYTES)
        self.entered[rank].set()
        if rank == 1:
            if not self.release.wait(5):
                raise ValueError("test failed to release rank 1")
            if self.mode == "error":
                raise ValueError("injected rank 1 receipt error")
            if self.mode == "decline":
                return 3, b""
            if self.mode == "miss":
                return 1, b""
        copied = GDN_FIXTURE_BYTES if store or rank == 0 else 1
        return 0, RECEIPT.pack(0, copied, 0, 3 if store else 0)

    def store(self, _request: Request, view: Transfer) -> tuple[int, bytes]:
        return self.transfer(view, store=True)

    def retrieve(self, _request: Request, view: Transfer) -> tuple[int, bytes]:
        return self.transfer(view, store=False)


@contextmanager
def daemon(
    endpoint: Path, mode: str, devices: tuple[bytes, ...]
) -> Generator[ControlledRecords, None, None]:
    records = ControlledRecords(mode)
    copies = SimpleNamespace(devices=dict.fromkeys(devices), device_for=devices.index)
    server = SocketServer(str(endpoint), "service", records, copies)
    with serve_daemon(server):
        try:
            yield records
        finally:
            records.release.set()


def _release_transfer(
    child: subprocess.Popen[str], records: ControlledRecords, case: tuple[str, str]
) -> None:
    if not all(entered.wait(3) for entered in records.entered):
        raise AssertionError(case)
    child.stdin.write("held\n")
    child.stdin.flush()
    if not select.select([child.stdout], [], [], 3)[0]:
        raise AssertionError(case)
    if child.stdout.readline() != "release\n":
        raise AssertionError(case)
    records.release.set()


def _check_records(
    records: ControlledRecords, devices: tuple[bytes, ...], action: str, mode: str
) -> None:
    if action in ("register", "restore", "reset") and records.resets != 1:
        raise AssertionError((action, mode))
    if action == "lookup" and len(devices) == 1:
        if records.digests:
            raise AssertionError(records.digests)
    elif action in ("lookup", "readiness"):
        rows = 64 if action == "readiness" else 1
        count = rows * len(RANK_DEVICES)
        if len(records.digests) != count or len(set(records.digests)) != count:
            raise AssertionError(records.digests)


def exercise(
    binary: str, work: Path, action: str, mode: str, devices: tuple[bytes, ...] = RANK_DEVICES[::-1]
) -> None:
    endpoint = work / "service.sock"
    with ExitStack() as startup:
        records = startup.enter_context(daemon(endpoint, mode, devices))
        args = [binary, endpoint]
        if action != "lookup":
            args.extend([action, mode])
        with start_executable(
            args, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as child:
            try:
                if action in ("store", "restore"):
                    _release_transfer(child, records, (action, mode))
                if action == "readiness":
                    if not (select.select([child.stdout], [], [], 3)[0]):
                        raise AssertionError("readiness timeout")
                    require(child.stdout.readline() == "restart\n")
                    require(records.resets == 1)
                    if records.digests:
                        raise AssertionError(records.digests)
                    startup.close()
                    records = startup.enter_context(daemon(endpoint, mode, RANK_DEVICES[::-1]))
                    child.stdin.write("held\n")
                    child.stdin.flush()
                if not (child.wait(4) == 0):
                    raise AssertionError((action, mode))
            finally:
                records.release.set()
                if child.poll() is None:
                    child.kill()
        _check_records(records, devices, action, mode)


if __name__ == "__main__":
    cases = [("register", "cancel"), ("reset", "reset-error")]
    cases.extend(("store", mode) for mode in ("success", "decline", "error"))
    cases.extend(("restore", mode) for mode in ("success", "miss", "error", "stop"))
    with TemporaryDirectory(prefix="sglang-service-") as directory:
        exercise(sys.argv[2], Path(directory), "lookup", "cold")
        print("public service ranked key factory and cold generation: passed", flush=True)
        exercise(sys.argv[2], Path(directory), "lookup", "cold", RANK_DEVICES[:1])
        print("public service one-device daemon cold fallback: passed", flush=True)
        wrong_inventory = (RANK_DEVICES[0], RANK_DEVICES[1][::-1])
        exercise(sys.argv[1], Path(directory), "readiness", "ready", wrong_inventory)
        print("ranked cache wrong UUID, successful reset, and daemon recovery: passed", flush=True)
        for action, mode in cases:
            exercise(sys.argv[1], Path(directory), action, mode)
            print(f"{action} {mode}: passed", flush=True)
