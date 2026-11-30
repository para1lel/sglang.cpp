"""Drive the native GET client through shutdown while withholding its receipt."""

from __future__ import annotations

import multiprocessing
import os
import signal
import socket
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from lmcache_relay import (
    ADMISSION,
    GDN,
    HEADER,
    LEASE,
    MAGIC,
    RANK_GET,
    frame_metadata,
    header,
    receive,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / ".agents/checks"))
from tool_process import start_executable

if TYPE_CHECKING:
    from multiprocessing.synchronize import Event

LEASE_ACTIVE, LEASE_STALE, LEASE_RELEASED = 4, 3, 0
MAX_REQUEST_BYTES = 4096


@dataclass(frozen=True)
class LeaseSignals:
    final_probe: Event
    release: Event
    finished: Event


def _read_shutdown_request(connection: socket.socket, opcode: int) -> dict:
    connection.settimeout(5)
    _, code, size = header(connection)
    if code != opcode or size > MAX_REQUEST_BYTES:
        raise AssertionError(f"Unexpected LMCache request {code=} {size=}")
    entry = frame_metadata(code, receive(connection, size))
    if entry["namespace"] != "shutdown":
        raise AssertionError("Request used the wrong daemon namespace")
    return entry


def accept_request(listener: socket.socket, opcode: int) -> tuple[socket.socket, dict]:
    connection, _ = listener.accept()
    try:
        entry = _read_shutdown_request(connection, opcode)
    except BaseException:
        connection.close()
        raise
    return connection, entry


def serve_lease(
    listener: socket.socket, stop_write: int, signals: LeaseSignals, *, kill_daemon: bool
) -> None:
    identity, token = os.urandom(16), os.urandom(16)
    get, entry = accept_request(listener, RANK_GET)
    with get:
        expected = {"bytes": 4, "tokens": 0, "family": GDN, "endpoint": 64, "widths": [1] * 4}
        if entry["records"] != [expected]:
            raise AssertionError(f"Expected one GDN destination, got {entry['records']}")
        admission = ADMISSION.pack(identity, token, os.getpid())
        get.sendall(HEADER.pack(MAGIC, 4, len(admission)) + admission)
        if receive(get, 1) != b"\x01":
            raise AssertionError("GET failed to arm")
        os.write(stop_write, b"\x01")
        for state in (LEASE_ACTIVE, LEASE_STALE, LEASE_RELEASED):
            status, entry = accept_request(listener, LEASE)
            with status:
                if (entry["incarnation"], entry["lease"]) != (identity.hex(), token.hex()):
                    raise AssertionError("Status probe did not identify the original lease")
                if state == LEASE_RELEASED:
                    signals.final_probe.set()
                    if not signals.release.wait(5) or kill_daemon:
                        raise AssertionError("Daemon failed to reach its expected terminal state")
                status.sendall(HEADER.pack(MAGIC, state, 0))
        if not signals.finished.wait(5):
            raise AssertionError("GET failed to return after confirmed lease release")


def check_shutdown(binary: str, listener: socket.socket, path: str, *, kill_daemon: bool) -> None:
    ctx = multiprocessing.get_context("fork")
    signals = LeaseSignals(ctx.Event(), ctx.Event(), ctx.Event())
    stop_read, stop_write = os.pipe()
    daemon = ctx.Process(
        target=serve_lease,
        args=(listener, stop_write, signals),
        kwargs={"kill_daemon": kill_daemon},
    )
    daemon.start()
    try:
        child = start_executable([binary, path, str(stop_read)], pass_fds=(stop_read,))
        try:
            if not signals.final_probe.wait(5) or child.poll() is not None:
                raise AssertionError("GET did not wait through active and stale lease replies")
            if kill_daemon:
                daemon.kill()
            else:
                signals.release.set()
            if child.wait(timeout=5) != 0:
                raise AssertionError("Quiescent GET did not report shutdown")
            signals.finished.set()
            daemon.join(5)
            if daemon.exitcode != (-signal.SIGKILL if kill_daemon else 0):
                raise AssertionError(f"Unexpected daemon exit code {daemon.exitcode}")
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    finally:
        if daemon.is_alive():
            daemon.kill()
        daemon.join()
        os.close(stop_read)
        os.close(stop_write)


if __name__ == "__main__":
    with TemporaryDirectory() as directory, socket.socket(socket.AF_UNIX) as listener:
        path = str(Path(directory) / "daemon.sock")
        listener.bind(path)
        listener.listen()
        listener.settimeout(5)
        for kill_daemon in (False, True):
            check_shutdown(sys.argv[1], listener, path, kill_daemon=kill_daemon)
    print("Armed GET shutdown passed for a live daemon and a killed daemon")
