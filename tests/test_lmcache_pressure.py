from __future__ import annotations

import os
import socket
import struct
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import test_kvcache_lmcache as plugin
from kvcache_probe import wait_for_marker
from test_kvcache_lmcache import (
    ALIGN_BYTES,
    DEFAULT_LMCACHE_PYTHON,
    GIB,
    HIGH_PAGES,
    KVCACHE_STATUS_BUSY,
    KVCACHE_STATUS_ERROR,
    KVCACHE_STATUS_OK,
    LOW_PAGES,
    PAGE_BYTES,
    SESSION_DIR_MODE,
    SLOT_BYTES,
    SMALL_ARGS,
    SMALL_DISK_ARGS,
    _assert_empty,
    _assert_pool,
    _probe,
    _spill_first,
    _wait_pid_dead,
    _wait_resident,
)

if TYPE_CHECKING:
    from collections.abc import Generator
    from typing import BinaryIO

    from test_kvcache_lmcache import _Probe

kvcache_probe_binary = plugin.kvcache_probe_binary
disk_args = plugin.disk_args
HEADER = struct.Struct("<IHHII")
MAGIC = 0x34434C53
VERSION = 4
LOAD_PREPARE = 4
LOAD_COMMIT = 5
CLEAR = 6
DISK_PROGRESS = 256
DRAM_PROGRESS = 258
DISK_BATCH = 256
DISK_SLOT = 2


@contextmanager
def _observed_probe(
    binary: Path, args: tuple[str, ...], root: Path, mode: str
) -> Generator[_Probe, None, None]:
    wrapper = root / mode
    module = Path(__file__).with_name("kvcache_probe.py")
    wrapper.write_text(
        f"#!{DEFAULT_LMCACHE_PYTHON} -sBP\n"
        "import runpy\n"
        f"runpy.run_path({str(module)!r})['run_observed_daemon']()\n",
        encoding="utf-8",
    )
    wrapper.chmod(SESSION_DIR_MODE)
    with _probe(binary, *args, *SMALL_ARGS, "--lmcache-python", str(wrapper)) as probe:
        try:
            yield probe
        finally:
            (root / "release").touch()


def _assert_readiness(probe: _Probe, *, ready: bool) -> None:
    state = probe.call("ready")
    assert state["enabled"] == 1
    assert state["api_ready"] == int(ready)
    assert state["info_ready"] == int(ready)
    assert state["plugin_ready"] == int(ready)


@pytest.mark.parametrize("failure", ["worker", "completion"])
def test_fatal_spill_rejects_admissions_without_stats(
    kvcache_probe_binary: Path, disk_args: tuple[str, ...], tmp_path: Path, failure: str
) -> None:
    with _observed_probe(kvcache_probe_binary, disk_args, tmp_path, failure) as p:
        pid = int((tmp_path / "pid").read_text(encoding="ascii"))
        assert os.getpgid(pid) == p.proc.pid
        (tmp_path / "armed").touch()
        p.store(*range(1, HIGH_PAGES + 1))
        wait_for_marker(tmp_path / "paused")
        _assert_readiness(p, ready=True)
        assert p.call("hint", 1)["matched"] == 1
        (tmp_path / "release").touch()
        assert _wait_pid_dead(pid)
        _assert_readiness(p, ready=False)
        assert p.call("hint", 1)["matched"] == 0
        for operation in ("store", "load", "async"):
            result = p.call(operation, 1)["results"][0]
            assert result["submit"] == KVCACHE_STATUS_ERROR
            assert result["completed"] == 0
            assert result["callbacks"] == 0
            if operation != "store":
                assert result["exact"] == 1
        assert p.call("clear")["status"] == KVCACHE_STATUS_ERROR
    _assert_empty(p.proc.pid)


def test_uncertain_read_fails_outstanding_request_and_daemon(
    kvcache_probe_binary: Path, disk_args: tuple[str, ...], tmp_path: Path
) -> None:
    with _observed_probe(kvcache_probe_binary, disk_args, tmp_path, "reader") as p:
        before = _spill_first(p, 1)
        (tmp_path / "armed").touch()
        (tmp_path / "release").touch()
        result = p.call("async", 1)["results"][0]
        assert (tmp_path / "paused").exists()
        assert result["submit"] == KVCACHE_STATUS_OK
        assert result["callbacks"] == 1
        assert result["inline"] == 0
        assert result["status"] == KVCACHE_STATUS_ERROR
        assert result["completed"] == 0
        assert result["exact"] == 1
        assert _wait_pid_dead(before["daemon_pid"])
        _assert_readiness(p, ready=False)
    _assert_empty(p.proc.pid)


def test_disk_read_can_finish_before_native_spill_is_acknowledged(
    kvcache_probe_binary: Path, disk_args: tuple[str, ...], tmp_path: Path
) -> None:
    with _observed_probe(kvcache_probe_binary, disk_args, tmp_path, "overlap") as p:
        before = _spill_first(p, 1)
        (tmp_path / "armed").touch()
        p.store(9, 10, 11, completed=1)
        wait_for_marker(tmp_path / "paused")
        p.store(12, completed=0, status=KVCACHE_STATUS_BUSY)
        p.load(1, asynchronous=True)
        active = p.call("snapshot")["stats"]["daemon"]
        assert active["pending_spills"] == 1
        assert active["disk_read_pages"] == before["daemon"]["disk_read_pages"] + 1
        assert active["pending_loads"] == 0
        (tmp_path / "release").touch()
        settled = _wait_resident(p, LOW_PAGES, 2)
        assert settled["daemon"]["spill_errors"] == 0
        p.load(*range(1, 10))


@pytest.mark.parametrize("race", ["evicted", "busy"])
def test_mixed_prefix_when_disk_victim_changes_between_lookup_and_pin(
    kvcache_probe_binary: Path, disk_args: tuple[str, ...], tmp_path: Path, race: str
) -> None:
    with _observed_probe(kvcache_probe_binary, disk_args, tmp_path, race) as p:
        _spill_first(p, 1)
        p.store(9)
        before = _wait_resident(p, LOW_PAGES, 2)
        (tmp_path / "armed").touch()
        p.store(10)
        wait_for_marker(tmp_path / "paused")
        mixed = (8, 1, 7)
        assert p.call("hint", *mixed)["matched"] == len(mixed)
        p.load(*mixed, hits=1)
        busy = race == "busy"
        pin_result = (tmp_path / "pin-result").read_text(encoding="ascii")
        assert pin_result == ("None" if busy else "False")
        assert p.call("hint", 1)["matched"] == int(busy)
        after = p.call("snapshot")["stats"]
        assert after["load_prepares"] == before["load_prepares"] + 1 + int(busy)
        assert after["daemon"]["disk_read_errors"] == 0
        (tmp_path / "release").touch()
        settled = _wait_resident(p, LOW_PAGES, 2)
        assert settled["daemon"]["disk_evicted_pages"] == 1
        p.load(1, hits=0)
        assert p.call("hint", 1)["matched"] == 0
        p.load(8, 2, 7)


@contextmanager
def _control_socket(session: str) -> Generator[tuple[socket.socket, BinaryIO], None, None]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(5.0)
        sock.connect(str(Path(session) / "ctrl.sock"))
        with sock.makefile("rb") as stream:
            yield sock, stream


def _send(sock: socket.socket, op: int, payload: bytes = b"") -> None:
    sock.sendall(HEADER.pack(MAGIC, VERSION, op, 0, len(payload)) + payload)


def _receive(stream: BinaryIO, op: int, status: int, size: int) -> bytes:
    assert HEADER.unpack(stream.read(HEADER.size)) == (MAGIC, VERSION, op, status, size)
    payload = stream.read(size)
    assert len(payload) == size
    return payload


def test_tiny_pool_counts_active_cold_lease_towards_reserve(
    kvcache_probe_binary: Path, disk_args: tuple[str, ...]
) -> None:
    limit = 5 * SLOT_BYTES
    args = (*disk_args, *SMALL_DISK_ARGS, f"--lmcache-dram-gb={limit / GIB}")
    with _probe(kvcache_probe_binary, *args) as p:
        p.store(1)
        p.store(2, 3, 4, 5, completed=3)
        stats = _wait_resident(p, 3, 1, limit=limit)
        assert stats["stores_partial"] == 1
        with _control_socket(stats["session_dir"]) as (sock, stream):
            payload = struct.pack("<III", PAGE_BYTES, 5000, 1) + struct.pack("<I", 1) * 8
            _send(sock, LOAD_PREPARE, payload)
            reply = _receive(stream, LOAD_PREPARE, KVCACHE_STATUS_OK, 32)
            txn, count, terminal, offset, size, tier = struct.unpack("<QIIQII", reply)
            assert txn > 0
            assert (count, terminal, size, tier) == (1, 0, PAGE_BYTES, DISK_SLOT)
            assert offset % ALIGN_BYTES == 0
            assert offset + SLOT_BYTES <= limit
            p.store(5, 6, completed=1)
            result = p.call("load", 1)["results"][0]
            assert result["status"] == KVCACHE_STATUS_BUSY
            assert result["completed"] == 0
            assert result["exact"] == 1
            assert p.call("hint", 1)["matched"] == 1
            _send(sock, LOAD_COMMIT, struct.pack("<Q", txn))
            assert _receive(stream, LOAD_COMMIT, KVCACHE_STATUS_OK, 4) == struct.pack("<I", 1)
        settled = _wait_resident(p, 3, 2, limit=limit)
        assert settled["loads_busy"] == 1
        assert settled["stores_partial"] == stats["stores_partial"] + 1
        p.load(1, 2, 3, 4, 5, 6, hits=5)


def test_failed_clear_preserves_generation_and_allows_retry(
    kvcache_probe_binary: Path, disk_args: tuple[str, ...]
) -> None:
    with _probe(kvcache_probe_binary, *disk_args, *SMALL_ARGS) as p:
        before = _spill_first(p, 1)
        data = Path(before["disk_dir"])
        assert data.resolve().parent.parent == Path(disk_args[1]).resolve()
        data.chmod(0o500)
        try:
            if os.access(data, os.W_OK):
                pytest.skip("Delete denial requires an account subject to directory permissions")
            assert p.call("clear")["status"] == KVCACHE_STATUS_ERROR
            _assert_readiness(p, ready=True)
            failed = _wait_resident(p, LOW_PAGES, 1)
            assert failed["salt_gen"] == failed["daemon"]["salt_gen"] == before["salt_gen"]
            assert failed["clears"] == 0
            assert failed["daemon"]["disk_delete_errors"] == 1
            assert failed["directory_entries"] == 0
            assert p.call("hint", 1)["matched"] == 0
            assert p.call("hint", 8)["matched"] == 0
            retained = (1, 8)
            p.store(*retained)
            assert p.call("hint", *retained)["matched"] == len(retained)
            p.load(*retained)
        finally:
            data.chmod(SESSION_DIR_MODE)
        assert p.call("clear")["status"] == KVCACHE_STATUS_OK
        cleared = _wait_resident(p, 0)
        assert cleared["salt_gen"] == cleared["daemon"]["salt_gen"] == before["salt_gen"] + 1
        assert cleared["clears"] == 1
        assert cleared["directory_entries"] == 0
        p.load(1, hits=0)
        p.load(8, hits=0)


def test_clear_reports_completed_disk_batches_before_dram_and_generation(
    kvcache_probe_binary: Path, disk_args: tuple[str, ...]
) -> None:
    limit = 160 * SLOT_BYTES
    hot = 112
    step = 16
    cold = DISK_BATCH + step
    disk_limit = cold * SLOT_BYTES
    with _probe(
        kvcache_probe_binary,
        *disk_args,
        f"--lmcache-dram-gb={limit / GIB}",
        f"--lmcache-disk-gb={disk_limit / GIB}",
    ) as p:
        p.store(*range(64))
        p.store(*range(64, hot))
        for count in range(step, cold + 1, step):
            p.store(*range(hot + count - step, hot + count))
            _wait_resident(p, hot, count, limit=limit, disk_limit=disk_limit)
        p.load(0, hot + cold - 1)
        before = p.call("snapshot")["stats"]
        with _control_socket(before["session_dir"]) as (sock, stream):
            _send(sock, CLEAR)
            done = 0
            while done < cold:
                payload = _receive(stream, CLEAR, DISK_PROGRESS, 16)
                completed, total = struct.unpack("<QQ", payload)
                assert total == cold
                assert done < completed <= min(cold, done + DISK_BATCH)
                done = completed
            assert _receive(stream, CLEAR, DRAM_PROGRESS, 16) == struct.pack("<QQ", hot, hot)
            assert _receive(stream, CLEAR, KVCACHE_STATUS_OK, 8) == struct.pack("<Q", 1)
        second_generation = 2
        with _control_socket(before["session_dir"]) as (sock, stream):
            _send(sock, CLEAR)
            assert _receive(stream, CLEAR, KVCACHE_STATUS_OK, 8) == struct.pack(
                "<Q", second_generation
            )
        snapshot = p.call("snapshot")
        _assert_pool(snapshot, 0, limit, disk_limit=disk_limit)
        assert snapshot["stats"]["daemon"]["salt_gen"] == second_generation
