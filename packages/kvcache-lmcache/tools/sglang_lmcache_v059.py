from __future__ import annotations

import contextlib
import ctypes
import json
import logging
import os
import socket
import struct
import sys
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any

import lmcache
import torch
from lmcache.v1.distributed.api import L1BackendType, MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.eviction_policy.lru import LRUEvictionPolicy
from lmcache.v1.multiprocess.engine_module import DiscoverableModule
from sglang_lmcache_disk import DiskTier

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping

    from lmcache.v1.distributed.internal_api import L1OperationResult
    from lmcache.v1.memory_management import MemoryObj
    from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
    from lmcache.v1.multiprocess.engine_module import EngineModule, ModuleBuildContext

LOGGER = logging.getLogger(__name__)

MAGIC = 0x34434C53
PROTO_VERSION = 4
HEADER = struct.Struct("<IHHII")
MAX_PAYLOAD_BYTES = 16 * 1024 * 1024
KEY = struct.Struct("<32s")
DEFAULT_PAGE_BYTES = 227840
ALIGN_BYTES = 4096
SOCKET_BACKLOG = 32
PEERCRED = struct.Struct("3i")
STORE_PREP = struct.Struct("<II")
STORE_COMMIT = struct.Struct("<QI")
LOAD_PREP = struct.Struct("<III")
LOAD_COMMIT = struct.Struct("<Q")
SLOT_HEADER = struct.Struct("<QI")
LOAD_HEADER = struct.Struct("<QII")
CLEAR_PROGRESS = struct.Struct("<QQ")
CLEAR_L1_BATCH = 4096
CLEAR_WRITE_TIMEOUT = 30.0
SLOT = struct.Struct("<QII")
STORE_SLOT = struct.Struct("<QIIQ")
HIGH_PERCENT = 80
LOW_PERCENT = 70
MAX_IO_PAGES = 64
MADV_POPULATE_WRITE = 23
_MADVISE = ctypes.CDLL(None, use_errno=True).madvise
_MADVISE.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)

OP_HELLO = 1
OP_STORE_PREPARE = 2
OP_STORE_COMMIT = 3
OP_LOAD_PREPARE = 4
OP_LOAD_COMMIT = 5
OP_CLEAR = 6
OP_STATS = 7

STATUS_OK = 0
STATUS_ERROR = 1
STATUS_INVALID = 2
STATUS_BUSY = 4
STATUS_DISK_PROGRESS = 256
STATUS_CLEAR_FAILED = 257
STATUS_L1_PROGRESS = 258

SLOT_RESERVED = 1
SLOT_PRESENT = 2
SLOT_ON_DISK = 3
SLOT_HIT_L1 = 1
SLOT_HIT_L2 = 2


class _PressureError(Exception):
    pass


def _populate(address: int, size: int) -> None:
    if _MADVISE(address, size, MADV_POPULATE_WRITE):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


def _recv_exact(conn: socket.socket, size: int) -> bytearray | None:
    buf = bytearray(size)
    view = memoryview(buf)
    offset = 0
    while offset < size:
        chunk = conn.recv_into(view[offset:])
        if chunk == 0:
            return None
        offset += chunk
    return buf


def _send_frame(conn: socket.socket, op: int, status: int, payload: bytes | bytearray) -> None:
    header = HEADER.pack(MAGIC, PROTO_VERSION, op, status, len(payload))
    conn.sendall(header + payload)


@dataclass(slots=True)
class _Location:
    slot_id: int
    offset: int | None


@dataclass(slots=True)
class _Pending:
    keys: list[ObjectKey]
    salt_gen: int
    transient: list[ObjectKey] = field(default_factory=list)
    count: int = 0
    terminal_miss: bool = False


class _ConnTxns:
    def __init__(self) -> None:
        self.stores: dict[int, _Pending] = {}
        self.loads: dict[int, _Pending] = {}


class SglangKvBridgeModule(DiscoverableModule):
    module_name = "sglang_kv_bridge"

    @classmethod
    def create(cls, build_ctx: ModuleBuildContext) -> EngineModule | None:
        cfg = build_ctx.config_for(cls)
        socket_path = str(cfg.get("socket_path", ""))
        if not socket_path:
            raise ValueError("sglang_kv_bridge requires non-empty socket_path in config")
        return cls(build_ctx.engine_context, socket_path, cfg)

    def __init__(self, ctx: MPCacheServerContext, socket_path: str, cfg: Mapping[str, Any]) -> None:
        if lmcache.__version__ != "0.5.9":
            raise ValueError(f"Expected LMCache 0.5.9, found {lmcache.__version__}")
        self._ctx = ctx
        self._socket_path = Path(socket_path)
        self._model_name = str(cfg.get("model_name", "deepseek-v41"))
        self._page_bytes = page_bytes = int(cfg.get("page_bytes", DEFAULT_PAGE_BYTES))
        self._slot_bytes = (page_bytes + ALIGN_BYTES - 1) // ALIGN_BYTES * ALIGN_BYTES
        disk_capacity = int(cfg["disk_capacity_bytes"])
        self._layout = MemoryLayoutDesc(shapes=[torch.Size([page_bytes])], dtypes=[torch.uint8])
        (self._l1,) = ctx.storage_manager.l1_managers()
        info = ctx.shm_pool_info
        self._pool_size = int(info["pool_size"])
        name = info["shm_name"].encode("utf-8")
        if (
            self._l1.backend_type != L1BackendType.DRAM
            or ctx.storage_manager.l2_adapters()
            or not name
            or self._l1.config.memory_config.align_bytes != ALIGN_BYTES
            or self._pool_size % ALIGN_BYTES
            or not 0 < page_bytes <= self._pool_size
        ):
            raise ValueError("Expected one usable 4096-byte aligned LMCache DRAM SHM pool")
        if disk_capacity < self._slot_bytes or disk_capacity % self._slot_bytes:
            raise ValueError("Expected whole LMCache disk slots")
        self._hello = (
            struct.pack("<QII", self._pool_size, ALIGN_BYTES, len(name))
            + name
            + struct.pack("<Q", disk_capacity)
        )
        slots = self._pool_size // self._slot_bytes
        self._high = (slots * HIGH_PERCENT + 99) // 100
        self._low = slots * LOW_PERCENT // 100
        self._read_reserve = min(MAX_IO_PAGES, slots - self._high)
        self._draining = False
        self._spill_limit = min(MAX_IO_PAGES, disk_capacity // self._slot_bytes)
        self._id_limit = slots + disk_capacity // self._slot_bytes
        self._locations: dict[ObjectKey, _Location] = {}
        self._free_ids: deque[int] = deque()
        self._lru = LRUEvictionPolicy()
        self._lock = threading.Condition()
        self._salt_gen = 0
        self._next_txn_id = 1
        self._writing: set[ObjectKey] = set()
        self._staging: set[ObjectKey] = set()
        self._held: Counter[ObjectKey] = Counter()
        self._spilling: set[ObjectKey] = set()
        self._inflight = 0
        self._clearing = False
        self._stop_event = threading.Event()
        self._spill_thread = threading.Thread(
            target=self._spill_loop, name="sglang-kv-spill", daemon=True
        )
        self._clients: dict[threading.Thread, tuple[socket.socket, _ConnTxns]] = {}
        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name="sglang-kv-accept",
            daemon=True,
        )
        self._start(str(cfg["disk_dir"]), disk_capacity)

    def _start(self, disk_dir: str, disk_capacity: int) -> None:
        with contextlib.ExitStack() as setup:
            self._disk = DiskTier(disk_dir, disk_capacity, self._slot_bytes, on_fatal=self._fatal)
            setup.callback(self._disk.close)
            self._server_sock = setup.enter_context(
                socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            )
            self._server_sock.bind(str(self._socket_path))
            self._socket_stat = self._socket_path.lstat()
            setup.callback(self._unlink_socket)
            self._socket_path.chmod(0o600)
            self._server_sock.listen(SOCKET_BACKLOG)
            self._spill_thread.start()
            setup.callback(self._stop_spills)
            self._accept_thread.start()
            setup.pop_all()

    @property
    def context(self) -> MPCacheServerContext:
        return self._ctx

    def _status(self) -> dict[str, Any]:
        return {
            "salt_gen": self._salt_gen,
            "pending_stores": sum(len(c.stores) for _, c in self._clients.values()),
            "pending_loads": sum(len(c.loads) for _, c in self._clients.values()),
            "pending_spills": len(self._spilling),
            "l1_entries": self._lru.get_num_tracked_keys(),
            "high_watermark": HIGH_PERCENT / 100,
            "low_watermark": LOW_PERCENT / 100,
            **self._disk.stats(),
        }

    def report_status(self) -> dict[str, Any]:
        with self._lock:
            status = self._status()
        status["socket_path"] = str(self._socket_path)
        return {"sglang_kv_bridge": status}

    def _unlink_socket(self) -> None:
        with contextlib.suppress(FileNotFoundError):
            if os.path.samestat(self._socket_stat, self._socket_path.lstat()):
                self._socket_path.unlink()

    def _fatal(self) -> None:
        with self._lock:
            self._stop_event.set()
            self._lock.notify_all()
        try:
            LOGGER.critical("Fatal LMCache bridge failure (%r)", sys.exc_info()[1])
        finally:
            os._exit(1)

    def _stop_spills(self) -> None:
        self._stop_event.set()
        with self._lock:
            self._lock.notify_all()
        self._spill_thread.join()

    def close(self) -> None:
        self._stop_event.set()
        with contextlib.suppress(OSError):
            self._server_sock.shutdown(socket.SHUT_RDWR)
        self._server_sock.close()
        self._accept_thread.join()
        with self._lock:
            clients = self._clients.copy()
        for conn, _ in clients.values():
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)
        self._stop_spills()
        for worker in clients:
            worker.join()
        self._unlink_socket()
        self._disk.close()

    def _accept_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                conn, _addr = self._server_sock.accept()
            except OSError:
                if not self._stop_event.is_set():
                    self._fatal()
                return
            if not self._check_peer_uid(conn):
                conn.close()
                continue
            txns = _ConnTxns()
            worker = threading.Thread(
                target=self._serve_client,
                args=(conn, txns),
                name="sglang-kv-client",
                daemon=True,
            )
            with self._lock:
                self._clients[worker] = conn, txns
                try:
                    worker.start()
                except RuntimeError:
                    del self._clients[worker]
                    conn.close()
                    LOGGER.exception("LMCache bridge could not start a client thread")

    @staticmethod
    def _check_peer_uid(conn: socket.socket) -> bool:
        try:
            raw = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, PEERCRED.size)
            _pid, uid, _gid = PEERCRED.unpack(raw)
        except OSError:
            return False
        return uid == os.geteuid()

    def _release_txn(self, txns: _ConnTxns, txn_id: int) -> None:
        try:
            if txn_id in txns.stores:
                self._finish_store(txns, txn_id, commit=False)
            else:
                self._finish_load(txns, txn_id, commit=False)
        except Exception:
            LOGGER.exception("LMCache failed to release disconnected transaction %d", txn_id)

    def _serve_client(self, conn: socket.socket, txns: _ConnTxns) -> None:
        try:
            with conn:
                while not self._stop_event.is_set():
                    header = _recv_exact(conn, HEADER.size)
                    if header is None:
                        return
                    magic, version, op, _status, length = HEADER.unpack(header)
                    if magic != MAGIC or version != PROTO_VERSION or length > MAX_PAYLOAD_BYTES:
                        _send_frame(conn, op, STATUS_INVALID, b"Invalid protocol header")
                        return
                    payload = _recv_exact(conn, length)
                    if payload is None:
                        return
                    status, body = self._dispatch(op, payload, txns, conn)
                    _send_frame(conn, op, status, body)
                    if op == OP_CLEAR or status not in (STATUS_OK, STATUS_BUSY):
                        return
        except OSError:
            return
        finally:
            with self._lock:
                for txn_id in (*txns.stores, *txns.loads):
                    self._release_txn(txns, txn_id)
                del self._clients[threading.current_thread()]

    def _dispatch(
        self,
        op: int,
        payload: bytearray,
        txns: _ConnTxns,
        conn: socket.socket,
    ) -> tuple[int, bytes | bytearray]:
        try:
            with self._lock:
                self._lock.wait_for(lambda: not self._clearing or self._stop_event.is_set())
                if self._stop_event.is_set():
                    return STATUS_ERROR, b"Bridge stopped"
                if op == OP_STORE_PREPARE:
                    body = self._store_prepare(payload, txns)
                elif op == OP_STORE_COMMIT:
                    body = self._store_commit(payload, txns)
                elif op == OP_LOAD_PREPARE:
                    body = self._load_prepare(payload, txns)
                elif op == OP_LOAD_COMMIT:
                    body = self._load_commit(payload, txns)
                else:
                    return self._control(op, payload, conn)
        except _PressureError:
            return STATUS_BUSY, b""
        except (ValueError, struct.error) as exc:
            return STATUS_INVALID, str(exc).encode("utf-8")
        except Exception as exc:
            LOGGER.exception("sglang_kv_bridge op %d failed", op)
            return STATUS_ERROR, str(exc).encode("utf-8")
        return STATUS_OK, body

    def _control(self, op: int, payload: bytearray, conn: socket.socket) -> tuple[int, bytes]:
        if payload:
            raise ValueError("Control operation expects an empty payload")
        if op == OP_HELLO:
            return STATUS_OK, self._hello
        if op == OP_CLEAR:
            return self._clear(conn)
        if op == OP_STATS:
            return STATUS_OK, self._stats()
        raise ValueError("Unknown operation")

    @contextlib.contextmanager
    def _outside_lock(self) -> Generator[None, None, None]:
        self._inflight += 1
        self._lock.release()
        try:
            yield
        finally:
            self._lock.acquire()
            self._inflight -= 1
            self._lock.notify_all()

    def _clear_l1(self, conn: socket.socket) -> None:
        total = remaining = self._lru.get_num_tracked_keys()
        while remaining:
            count = min(remaining, CLEAR_L1_BATCH)
            ratio = (count + 0.5) / self._lru.get_num_tracked_keys()
            (action,) = self._lru.get_eviction_actions(ratio)
            keys = action.keys
            if self._held:
                self._lru.on_keys_touched([key for key in keys if key in self._held])
                keys = [key for key in keys if key not in self._held]
            if keys:
                result = self._l1.delete(keys, force=False)
                deleted = [key for key in keys if result[key] == L1Error.SUCCESS]
                self._lru.on_keys_removed(deleted)
                self._forget(deleted)
                if len(deleted) != len(keys):
                    raise RuntimeError("Cannot clear LMCache DRAM pages")
            remaining -= len(action.keys)
            progress = CLEAR_PROGRESS.pack(total - remaining, total)
            _send_frame(conn, OP_CLEAR, STATUS_L1_PROGRESS, progress)

    def _clear(self, conn: socket.socket) -> tuple[int, bytes]:
        def progress(done: int, total: int) -> None:
            try:
                _send_frame(conn, OP_CLEAR, STATUS_DISK_PROGRESS, CLEAR_PROGRESS.pack(done, total))
            except OSError as exc:
                raise RuntimeError("Cannot send LMCache clear progress") from exc

        conn.settimeout(CLEAR_WRITE_TIMEOUT)
        self._clearing = True
        try:
            self._lock.wait_for(lambda: self._inflight == 0 or self._stop_event.is_set())
            if self._stop_event.is_set():
                return STATUS_ERROR, b"Bridge stopped"
            try:
                with self._outside_lock():
                    self._disk.clear(progress)
            except OSError:
                return STATUS_CLEAR_FAILED, struct.pack("<Q", self._salt_gen)
            finally:
                self._forget(self._disk.take_removed())
            self._clear_l1(conn)
            self._salt_gen += 1
            self._draining = False
            self._lru = LRUEvictionPolicy()
            self._locations.clear()
            self._free_ids.clear()
            return STATUS_OK, struct.pack("<Q", self._salt_gen)
        finally:
            self._clearing = False
            self._lock.notify_all()

    def _eligible(self, key: ObjectKey) -> bool:
        return key not in self._held and self._l1.is_key_evictable(key)

    def _victims(self, entries: int) -> list[ObjectKey]:
        target = min(entries - self._low, self._spill_limit)
        actions = self._lru.get_eviction_actions((target + 0.5) / entries, self._eligible)
        return actions[0].keys if actions else []

    def _spill_loop(self) -> None:
        with self._lock:
            try:
                while not self._stop_event.is_set():
                    entries = self._lru.get_num_tracked_keys()
                    draining = self._draining and entries > self._low
                    self._draining = entries >= self._high or draining
                    if self._clearing or not self._draining:
                        self._lock.wait()
                        continue
                    keys = self._victims(entries)
                    if not keys:
                        self._lock.wait()
                        continue
                    if not self._spill(keys):
                        with self._outside_lock():
                            self._stop_event.wait(0.1)
            finally:
                if not self._stop_event.is_set():
                    self._fatal()

    def _store_disk(self, keys: list[ObjectKey], reads: dict[ObjectKey, L1OperationResult]) -> bool:
        addresses = [self._address(reads[key]) for key in keys]
        padding = self._slot_bytes - self._page_bytes
        with self._outside_lock():
            if padding:
                for address in addresses:
                    ctypes.memset(address + self._page_bytes, 0, padding)
            return self._disk.store(keys, addresses)

    def _reserve_reads(self, keys: list[ObjectKey]) -> dict[ObjectKey, L1OperationResult]:
        reads = self._l1.reserve_read(keys)
        if any(err != L1Error.SUCCESS for err, _ in reads.values()):
            acquired = [key for key in keys if reads[key][0] == L1Error.SUCCESS]
            if acquired:
                self._l1.finish_read(acquired)
            raise RuntimeError("Cannot reserve resident LMCache pages")
        return reads

    def _spill(self, keys: list[ObjectKey]) -> bool:
        reads = self._reserve_reads(keys)
        self._spilling.update(keys)
        try:
            try:
                success = self._store_disk(keys, reads)
            finally:
                self._l1.finish_read(keys)
                self._forget(self._disk.take_removed())
            if not success:
                return False
            result = self._l1.delete(keys, force=False)
            moved = [key for key in keys if result[key] == L1Error.SUCCESS]
            for key in moved:
                self._locations[key].offset = None
            self._lru.on_keys_removed(moved)
            if len(moved) != len(keys):
                rollback = [key for key in keys if result[key] != L1Error.SUCCESS]
                with self._outside_lock():
                    self._disk.delete(rollback)
            return bool(moved)
        finally:
            self._spilling.clear()
            self._lock.notify_all()

    def _make_keys(self, payload: bytearray, header: struct.Struct) -> list[ObjectKey]:
        page_bytes, *_, count = header.unpack_from(payload)
        if page_bytes != self._page_bytes or len(payload) != header.size + count * KEY.size:
            raise ValueError("Invalid page size or key payload length")
        salt = f"g{self._salt_gen}"
        return [
            ObjectKey(
                chunk_hash=raw,
                model_name=self._model_name,
                kv_rank=0,
                object_group_id=0,
                cache_salt=salt,
            )
            for (raw,) in KEY.iter_unpack(memoryview(payload)[header.size :])
        ]

    def _remember(self, pending: dict[int, _Pending], txn: _Pending) -> int:
        txn_id = self._next_txn_id
        self._next_txn_id += 1
        pending[txn_id] = txn
        return txn_id

    def _offset(self, obj: MemoryObj | None) -> int:
        if obj is None or obj.shm_byte_length != self._page_bytes:
            raise RuntimeError("Invalid LMCache DRAM object length")
        offset = obj.shm_offset
        if offset % ALIGN_BYTES or not 0 <= offset <= self._pool_size - self._slot_bytes:
            raise RuntimeError("Invalid LMCache DRAM object offset")
        return offset

    def _address(self, result: L1OperationResult) -> int:
        err, obj = result
        if err != L1Error.SUCCESS or obj is None or obj.get_physical_size() < self._slot_bytes:
            raise RuntimeError("Invalid LMCache physical reservation")
        self._offset(obj)
        address = obj.data_ptr
        if address <= 0 or address % ALIGN_BYTES:
            raise RuntimeError("Unaligned LMCache shared memory")
        return address

    def _free_slots(self) -> int:
        used, total = self._l1.get_memory_usage()
        return (total - used) // self._slot_bytes

    def _forget(self, keys: list[ObjectKey]) -> None:
        for key in keys:
            self._free_ids.append(self._locations.pop(key).slot_id)

    def _admit(self, key: ObjectKey, obj: MemoryObj | None) -> None:
        offset = self._offset(obj)
        slot_id = self._free_ids.popleft() if self._free_ids else len(self._locations) + 1
        if slot_id > self._id_limit:
            raise RuntimeError("LMCache logical slot capacity exceeded")
        self._locations[key] = _Location(slot_id, offset)

    def _store_candidates(self, first: dict[ObjectKey, int]) -> list[ObjectKey]:
        self._forget(self._disk.take_removed())
        reserve = max(0, self._read_reserve - len(self._staging))
        free = self._free_slots() - reserve
        if free <= 0:
            return []
        missing = []
        for key in first:
            if key in self._writing or key in self._staging:
                continue
            loc = self._locations.get(key)
            if loc is not None and (loc.offset is not None or self._disk.present(key) is not False):
                continue
            missing.append(key)
            if len(missing) == free:
                break
        self._forget(self._disk.take_removed())
        return missing

    def _reserve_store(
        self, missing: list[ObjectKey], txns: _ConnTxns
    ) -> tuple[int, set[ObjectKey]]:
        if not missing:
            return 0, set()
        writes = self._l1.reserve_write(missing, [False] * len(missing), self._layout)
        new = [key for key, (err, _) in writes.items() if err == L1Error.SUCCESS]
        if not new:
            return 0, set()
        txn_id = self._remember(txns.stores, _Pending(new, self._salt_gen))
        self._writing.update(new)
        for key in new:
            self._admit(key, writes[key][1])
        return txn_id, set(new)

    def _store_prepare(self, payload: bytearray, txns: _ConnTxns) -> bytearray:
        keys = self._make_keys(payload, STORE_PREP)
        first: dict[ObjectKey, int] = {}
        for index, key in enumerate(keys):
            first.setdefault(key, index)
        body = bytearray(SLOT_HEADER.size + len(keys) * STORE_SLOT.size)
        txn_id, reserved = self._reserve_store(self._store_candidates(first), txns)
        SLOT_HEADER.pack_into(body, 0, txn_id, len(keys))
        for index, key in enumerate(keys):
            loc = self._locations.get(key)
            if loc is None or (key in self._writing and key not in reserved):
                continue
            if loc.offset is None:
                if not self._disk.present(key):
                    continue
                flag = SLOT_ON_DISK
            else:
                flag = SLOT_RESERVED if key in reserved and first[key] == index else SLOT_PRESENT
            pos = SLOT_HEADER.size + index * STORE_SLOT.size
            STORE_SLOT.pack_into(body, pos, loc.offset or 0, self._page_bytes, flag, loc.slot_id)
        return body

    def _expire(self, result: dict[ObjectKey, L1Error]) -> None:
        expired = [key for key, err in result.items() if err == L1Error.KEY_IN_WRONG_STATE]
        if expired:
            self._l1.delete(expired, force=False)

    def _finish_store(self, txns: _ConnTxns, txn_id: int, *, commit: bool) -> int:
        pending = txns.stores[txn_id]
        keys = pending.keys
        current = pending.salt_gen == self._salt_gen
        publish = commit and current
        result = self._l1.finish_write(keys) if publish else self._l1.finish_write_and_delete(keys)
        del txns.stores[txn_id]
        self._writing.difference_update(keys)
        self._expire(result)
        admitted = [key for key in keys if publish and result[key] == L1Error.SUCCESS]
        if current:
            self._forget([key for key in keys if not publish or result[key] != L1Error.SUCCESS])
            self._lru.on_keys_created(admitted)
        self._lock.notify_all()
        return len(admitted)

    def _store_commit(self, payload: bytearray, txns: _ConnTxns) -> bytes:
        txn_id, ok = STORE_COMMIT.unpack(payload)
        if txn_id not in txns.stores or ok not in (0, 1):
            raise ValueError("Invalid store transaction")
        count = self._finish_store(txns, txn_id, commit=bool(ok))
        return struct.pack("<I", count)

    def _tier(self, key: ObjectKey, free: int) -> int | None:
        if key in self._writing or key in self._spilling or key in self._staging:
            return None
        loc = self._locations.get(key)
        if loc is None:
            return 0
        if loc.offset is not None:
            return SLOT_HIT_L1
        present = self._disk.present(key)
        if present is False:
            return 0
        if present is None or free <= 0:
            return None
        return SLOT_HIT_L2

    def _window(self, keys: list[ObjectKey], cold_limit: int) -> _Pending | None:
        pending = _Pending([], self._salt_gen)
        seen: set[ObjectKey] = set()
        free = min(self._free_slots(), cold_limit)
        for key in keys:
            if key not in seen:
                tier = self._tier(key, free)
                if tier is None and not pending.count:
                    return None
                if not tier:
                    pending.terminal_miss = tier == 0
                    break
                if tier == SLOT_HIT_L1:
                    pending.keys.append(key)
                else:
                    pending.transient.append(key)
                    free -= 1
                seen.add(key)
            pending.count += 1
        return pending

    def _pin_window(self, keys: list[ObjectKey]) -> _Pending | None:
        limit = MAX_IO_PAGES
        while (pending := self._window(keys, limit)) is not None and pending.transient:
            pinned = self._disk.pin(pending.transient)
            if pinned is False:
                self._forget(self._disk.take_removed())
            elif pinned is None:
                limit = len(pending.transient) - 1
            else:
                break
        return pending

    def _stage(self, keys: list[ObjectKey]) -> dict[ObjectKey, L1OperationResult]:
        writes = self._l1.reserve_write(keys, [True] * len(keys), self._layout, tag="disk_read")
        if any(err != L1Error.SUCCESS for err, _ in writes.values()):
            allocated = [key for key in keys if writes[key][0] == L1Error.SUCCESS]
            if allocated:
                self._l1.finish_write_and_delete(allocated, tag="disk_read")
            raise _PressureError
        self._staging.update(keys)
        return writes

    def _read_disk(
        self, keys: list[ObjectKey], staged: dict[ObjectKey, L1OperationResult]
    ) -> set[ObjectKey]:
        addresses = [self._address(staged[key]) for key in keys]
        with self._outside_lock():
            try:
                for address in addresses:
                    _populate(address, self._slot_bytes)
            except OSError as exc:
                raise _PressureError from exc
            hits = self._disk.read(keys, addresses)
        return {key for key, hit in zip(keys, hits, strict=True) if not hit}

    def _release(self, pending: _Pending) -> None:
        expired = False
        if pending.transient:
            result = self._l1.finish_write_and_delete(pending.transient, tag="disk_read")
            self._staging.difference_update(pending.transient)
            self._expire(result)
            expired = any(err != L1Error.SUCCESS for err in result.values())
        if pending.keys:
            result = self._l1.finish_read(pending.keys)
            for key in pending.keys:
                self._held[key] -= 1
                if not self._held[key]:
                    del self._held[key]
            if pending.salt_gen != self._salt_gen:
                retired = [key for key in pending.keys if key not in self._held]
                self._l1.delete(retired, force=False)
            expired = expired or any(err != L1Error.SUCCESS for err in result.values())
        self._lock.notify_all()
        if expired:
            raise RuntimeError("LMCache read reservation expired")

    def _trim(self, pending: _Pending, keys: list[ObjectKey], failed: set[ObjectKey]) -> None:
        pending.count = next(i for i, key in enumerate(keys) if key in failed)
        pending.terminal_miss = True
        keep = set(islice(keys, pending.count))
        suffix = _Pending(
            [key for key in pending.keys if key not in keep],
            pending.salt_gen,
            [key for key in pending.transient if key not in keep],
        )
        pending.keys = [key for key in pending.keys if key in keep]
        pending.transient = [key for key in pending.transient if key in keep]
        self._release(suffix)

    def _prepare_window(self, keys: list[ObjectKey], txns: _ConnTxns) -> bytes | bytearray | None:
        pending = self._pin_window(keys)
        if pending is None:
            return None
        if not pending.count:
            return LOAD_HEADER.pack(0, 0, 1)
        cold = pending.transient
        try:
            staged = self._stage(cold) if cold else {}
            reads = None
            try:
                reads = self._reserve_reads(pending.keys) if pending.keys else {}
                self._held.update(pending.keys)
                if cold and (failed := self._read_disk(cold, staged)):
                    self._trim(pending, keys, failed)
                if not pending.count:
                    return LOAD_HEADER.pack(0, 0, 1)
                txn_id = self._remember(txns.loads, pending)
            except BaseException:
                if reads is None:
                    pending.keys.clear()
                self._release(pending)
                raise
        finally:
            if cold:
                self._disk.unpin(cold)
                self._forget(self._disk.take_removed())
        header = txn_id, pending.count, pending.terminal_miss
        return self._load_slots(keys, header, reads, staged)

    def _load_slots(
        self,
        keys: list[ObjectKey],
        header: tuple[int, int, bool],
        reads: dict[ObjectKey, L1OperationResult],
        staged: dict[ObjectKey, L1OperationResult],
    ) -> bytearray:
        _, count, _ = header
        body = bytearray(LOAD_HEADER.size + count * SLOT.size)
        LOAD_HEADER.pack_into(body, 0, *header)
        for index in range(count):
            key = keys[index]
            if key in staged:
                tier, obj = SLOT_HIT_L2, staged[key][1]
            else:
                tier, obj = SLOT_HIT_L1, reads[key][1]
            pos = LOAD_HEADER.size + index * SLOT.size
            SLOT.pack_into(body, pos, self._offset(obj), self._page_bytes, tier)
        return body

    def _load_prepare(self, payload: bytearray, txns: _ConnTxns) -> bytes | bytearray:
        keys = self._make_keys(payload, LOAD_PREP)
        if not keys:
            raise ValueError("Load operation expects a nonempty key list")
        _, timeout_ms, _ = LOAD_PREP.unpack_from(payload)
        deadline = time.monotonic() + min(timeout_ms / 2000, 1.0)
        salt_gen = self._salt_gen
        while (reply := self._prepare_window(keys, txns)) is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or self._stop_event.is_set():
                raise _PressureError
            self._lock.wait(remaining)
            if self._clearing or self._salt_gen != salt_gen or self._stop_event.is_set():
                raise _PressureError
        return reply

    def _finish_load(self, txns: _ConnTxns, txn_id: int, *, commit: bool) -> int:
        pending = txns.loads.pop(txn_id)
        try:
            if commit and pending.salt_gen == self._salt_gen and pending.keys:
                self._lru.on_keys_touched(pending.keys)
        finally:
            self._release(pending)
        return pending.count

    def _load_commit(self, payload: bytearray, txns: _ConnTxns) -> bytes:
        (txn_id,) = LOAD_COMMIT.unpack(payload)
        if txn_id not in txns.loads:
            raise ValueError("Invalid load transaction")
        count = self._finish_load(txns, txn_id, commit=True)
        return struct.pack("<I", count)

    def _stats(self) -> bytes:
        l1_used, l1_total = self._l1.get_memory_usage()
        status = self._status()
        healthy = self._spill_thread.is_alive() and not self._stop_event.is_set()
        data = {
            **status,
            "healthy": healthy and status["l2_adapter_count"] == 1,
            "l1_backend": self._l1.backend_type.value,
            "l1_used_bytes": int(l1_used),
            "l1_total_bytes": int(l1_total),
        }
        return json.dumps(data, separators=(",", ":")).encode("utf-8")
