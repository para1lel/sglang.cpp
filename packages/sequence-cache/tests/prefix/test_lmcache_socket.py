from __future__ import annotations

import errno
import multiprocessing
import os
import socket
import socketserver
import stat
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import pytest
from lmcache_relay import require

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/lmcache"))
import sglang_socket

if TYPE_CHECKING:
    from collections.abc import Iterator
    from multiprocessing.synchronize import Event

PRIVATE_DIRECTORY_MODE = 0o700
PRIVATE_FILE_MODE = 0o600


def start(path: Path) -> sglang_socket.OwnedUnixStreamServer:
    return sglang_socket.OwnedUnixStreamServer(str(path), socketserver.BaseRequestHandler)


def test_concurrent_restart_recovers_one_stale_socket(tmp_path: Path) -> None:
    path = tmp_path / "daemon.sock"
    with socket.socket(socket.AF_UNIX) as stale:
        stale.bind(str(path))
    barrier = threading.Barrier(2)

    def restart() -> sglang_socket.OwnedUnixStreamServer | None:
        barrier.wait(timeout=5)
        try:
            return start(path)
        except OSError as error:
            require(error.errno == errno.EADDRINUSE)
            return None

    with ThreadPoolExecutor(max_workers=2) as workers:
        attempts = [workers.submit(restart) for _ in range(2)]
        (owner,) = [server for attempt in attempts if (server := attempt.result())]
    try:
        require(stat.S_IMODE(path.stat().st_mode) == PRIVATE_FILE_MODE)
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(str(path))
            connection, _ = owner.socket.accept()
            connection.close()
    finally:
        owner.close_endpoint()
    require(not path.exists())


@pytest.mark.parametrize("listen", [False, True])
def test_preserves_live_socket_during_bind_and_listen(tmp_path: Path, *, listen: bool) -> None:
    path = tmp_path / "daemon.sock"
    with socket.socket(socket.AF_UNIX) as live:
        live.bind(str(path))
        if listen:
            live.listen()
        initial = path.stat()
        try:
            start(path)
        except OSError as failure:
            require(failure.errno == errno.EADDRINUSE)
        else:
            raise AssertionError("Server bound an already live socket")
        require(os.path.samestat(initial, path.stat()))


@pytest.mark.parametrize("symlink", [False, True])
def test_refuses_other_endpoint_types(tmp_path: Path, *, symlink: bool) -> None:
    path = tmp_path / "daemon.sock"
    if symlink:
        path.symlink_to(tmp_path / "missing")
    else:
        path.write_text("retain")
    initial = path.lstat()
    with pytest.raises(FileExistsError):
        start(path)
    require(os.path.samestat(initial, path.lstat()))


def test_close_leaves_replacement_listener(tmp_path: Path) -> None:
    path = tmp_path / "daemon.sock"
    original = start(path)
    path.unlink()
    successor = start(path)
    try:
        with pytest.raises(FileExistsError):
            original.close_endpoint()
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(str(path))
            connection, _ = successor.socket.accept()
            connection.close()
    finally:
        successor.close_endpoint()


def test_refuses_replacement_after_stale_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "daemon.sock"
    with socket.socket(socket.AF_UNIX) as old:
        old.bind(str(path))
    connect = socket.socket.connect

    def replace_during_probe(probe: socket.socket, address: str) -> None:
        try:
            return connect(probe, address)
        except ConnectionRefusedError:
            path.unlink()
            path.write_text("replacement")
            raise

    monkeypatch.setattr(socket.socket, "connect", replace_during_probe)
    with pytest.raises(FileExistsError):
        start(path)
    require(path.read_text() == "replacement")


def hold_endpoint_lock(path: Path, ready: Event, release: Event) -> None:
    with sglang_socket.locked_directory(path):
        ready.set()
        require(release.wait(10))


@pytest.fixture
def private_socket_dir() -> Iterator[Path]:
    with TemporaryDirectory(dir="/tmp") as directory:
        yield Path(directory)


def test_private_endpoint_lock_across_processes_and_aliases(
    private_socket_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = private_socket_dir
    alias = directory / "alias"
    alias.symlink_to(directory, target_is_directory=True)
    path = directory / "daemon.sock"
    server = start(path)
    private = directory / f".sglang-lmcache-locks-{os.geteuid()}"
    lock = private / "daemon.sock.lock"
    lock_info = lock.stat()
    private_info = private.stat()
    require(private_info.st_uid == lock_info.st_uid == os.geteuid())
    permission_bits = stat.S_IRWXU | stat.S_IRWXG | stat.S_IRWXO
    require(private_info.st_mode & permission_bits == PRIVATE_DIRECTORY_MODE)
    require(stat.S_ISREG(lock_info.st_mode))
    require(stat.S_IMODE(lock_info.st_mode) == PRIVATE_FILE_MODE)

    processes = multiprocessing.get_context("spawn")
    ready, release = processes.Event(), processes.Event()
    holder = processes.Process(target=hold_endpoint_lock, args=(alias / path.name, ready, release))
    holder.start()
    try:
        require(ready.wait(5))
        monkeypatch.setattr(sglang_socket, "LOCK_TIMEOUT_SECONDS", 0.05)
        with pytest.raises(TimeoutError) as startup:
            start(path)
        require(startup.value.errno == errno.ETIMEDOUT)
        start(directory / "other.sock").close_endpoint()
        with pytest.raises(TimeoutError) as shutdown:
            server.close_endpoint()
        require(shutdown.value.errno == errno.ETIMEDOUT)
        require(server.socket.fileno() == -1)
        require(path.is_socket())
    finally:
        release.set()
        holder.join(10)
        server.server_close()
    require(holder.exitcode == 0)
    start(path).close_endpoint()
    require(not path.exists())
    require(os.path.samestat(lock_info, lock.stat()))
