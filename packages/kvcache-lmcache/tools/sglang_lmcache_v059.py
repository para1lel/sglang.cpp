from __future__ import annotations

import contextlib
import json
import logging
import os
import socket
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import lmcache
import torch
from lmcache.v1.distributed.api import L1BackendType, MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.multiprocess.engine_module import DiscoverableModule

if TYPE_CHECKING:
    from lmcache.v1.distributed.internal_api import L1OperationResult
    from lmcache.v1.memory_management import MemoryObj
    from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
    from lmcache.v1.multiprocess.engine_module import EngineModule, ModuleBuildContext

LOGGER = logging.getLogger(__name__)

MAGIC = 0x34434C53
PROTO_VERSION = 2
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
SLOT = struct.Struct("<QII")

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

SLOT_RESERVED = 1
SLOT_PRESENT = 2
SLOT_HIT_L1 = 1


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
class _Pending:
    keys: list[ObjectKey]
    salt_gen: int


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
        return cls(
            build_ctx.engine_context,
            socket_path=socket_path,
            model_name=str(cfg.get("model_name", "deepseek-v41")),
            page_bytes=int(cfg.get("page_bytes", DEFAULT_PAGE_BYTES)),
        )

    def __init__(
        self,
        ctx: MPCacheServerContext,
        *,
        socket_path: str,
        model_name: str,
        page_bytes: int,
    ) -> None:
        if lmcache.__version__ != "0.5.9":
            raise ValueError(f"Expected LMCache 0.5.9, found {lmcache.__version__}")
        self._ctx = ctx
        self._socket_path = Path(socket_path)
        self._model_name = model_name
        self._page_bytes = page_bytes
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
        self._hello = struct.pack("<QII", self._pool_size, ALIGN_BYTES, len(name)) + name
        self._lock = threading.Lock()
        self._salt_gen = 0
        self._next_txn_id = 1
        self._writing: set[ObjectKey] = set()
        self._stop_event = threading.Event()
        self._clients: dict[threading.Thread, tuple[socket.socket, _ConnTxns]] = {}
        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name="sglang-kv-accept",
            daemon=True,
        )
        with contextlib.ExitStack() as setup:
            self._server_sock = setup.enter_context(
                socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            )
            self._server_sock.bind(socket_path)
            self._socket_stat = self._socket_path.lstat()
            setup.callback(self._unlink_socket)
            self._socket_path.chmod(0o600)
            self._server_sock.listen(SOCKET_BACKLOG)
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
        for worker in clients:
            worker.join()
        self._unlink_socket()

    def _accept_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                conn, _addr = self._server_sock.accept()
            except OSError:
                if not self._stop_event.is_set():
                    LOGGER.exception("LMCache bridge accept failed")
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
                    status, body = self._dispatch(op, payload, txns)
                    _send_frame(conn, op, status, body)
                    if status != STATUS_OK:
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
    ) -> tuple[int, bytes | bytearray]:
        try:
            with self._lock:
                if op == OP_STORE_PREPARE:
                    body = self._store_prepare(payload, txns)
                elif op == OP_STORE_COMMIT:
                    body = self._store_commit(payload, txns)
                elif op == OP_LOAD_PREPARE:
                    body = self._load_prepare(payload, txns)
                elif op == OP_LOAD_COMMIT:
                    body = self._load_commit(payload, txns)
                else:
                    body = self._control(op, payload)
        except (ValueError, struct.error) as exc:
            return STATUS_INVALID, str(exc).encode("utf-8")
        except Exception as exc:
            LOGGER.exception("sglang_kv_bridge op %d failed", op)
            return STATUS_ERROR, str(exc).encode("utf-8")
        return STATUS_OK, body

    def _control(self, op: int, payload: bytearray) -> bytes:
        if payload:
            raise ValueError("Control operation expects an empty payload")
        if op == OP_HELLO:
            return self._hello
        if op == OP_CLEAR:
            self._l1.clear(force=False)
            self._salt_gen += 1
            return struct.pack("<Q", self._salt_gen)
        if op == OP_STATS:
            return self._stats()
        raise ValueError("Unknown operation")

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

    def _remember(self, pending: dict[int, _Pending], keys: list[ObjectKey]) -> int:
        if not keys:
            return 0
        txn_id = self._next_txn_id
        self._next_txn_id += 1
        pending[txn_id] = _Pending(keys, self._salt_gen)
        return txn_id

    def _pack_slot(self, body: bytearray, index: int, obj: MemoryObj | None, flag: int) -> None:
        if obj is None or obj.shm_byte_length != self._page_bytes:
            raise RuntimeError("Invalid LMCache DRAM object length")
        offset = obj.shm_offset
        if offset % ALIGN_BYTES or not 0 <= offset <= self._pool_size - self._page_bytes:
            raise RuntimeError("Invalid LMCache DRAM object offset")
        pos = SLOT_HEADER.size + index * SLOT.size
        SLOT.pack_into(body, pos, offset, self._page_bytes, flag)

    def _store_prepare(self, payload: bytearray, txns: _ConnTxns) -> bytearray:
        keys = self._make_keys(payload, STORE_PREP)
        first: dict[ObjectKey, int] = {}
        for index, key in enumerate(keys):
            if key not in self._writing:
                first.setdefault(key, index)
        body = bytearray(SLOT_HEADER.size + len(keys) * SLOT.size)
        writes = self._l1.reserve_write(list(first), [False] * len(first), self._layout)
        reserved = [key for key, (err, _) in writes.items() if err == L1Error.SUCCESS]
        txn_id = self._remember(txns.stores, reserved)
        self._writing.update(reserved)
        SLOT_HEADER.pack_into(body, 0, txn_id, len(keys))
        blocked = [key for key, (err, _) in writes.items() if err == L1Error.KEY_NOT_WRITABLE]
        reads, lease = self._reserve_reads(txns, blocked)
        try:
            for index, key in enumerate(keys):
                result = writes.get(key)
                if result is not None and result[0] == L1Error.SUCCESS:
                    flag = SLOT_RESERVED if index == first[key] else SLOT_PRESENT
                    self._pack_slot(body, index, result[1], flag)
                elif key in reads and reads[key][0] == L1Error.SUCCESS:
                    self._pack_slot(body, index, reads[key][1], SLOT_PRESENT)
        finally:
            if lease:
                self._finish_load(txns, lease, commit=False)
        return body

    def _finish_store(self, txns: _ConnTxns, txn_id: int, *, commit: bool) -> int:
        pending = txns.stores[txn_id]
        keys = pending.keys
        publish = commit and pending.salt_gen == self._salt_gen
        result = self._l1.finish_write(keys) if publish else self._l1.finish_write_and_delete(keys)
        del txns.stores[txn_id]
        self._writing.difference_update(keys)
        expired = [key for key, err in result.items() if err == L1Error.KEY_IN_WRONG_STATE]
        if expired:
            self._l1.delete(expired, force=False)
        return sum(err == L1Error.SUCCESS for err in result.values()) if publish else 0

    def _store_commit(self, payload: bytearray, txns: _ConnTxns) -> bytes:
        txn_id, ok = STORE_COMMIT.unpack(payload)
        if txn_id not in txns.stores or ok not in (0, 1):
            raise ValueError("Invalid store transaction")
        count = self._finish_store(txns, txn_id, commit=bool(ok))
        return struct.pack("<I", count)

    def _reserve_reads(
        self, txns: _ConnTxns, keys: list[ObjectKey]
    ) -> tuple[dict[ObjectKey, L1OperationResult], int]:
        if not keys:
            return {}, 0
        reads = self._l1.reserve_read(keys)
        locked = [key for key in keys if reads[key][0] == L1Error.SUCCESS]
        return reads, self._remember(txns.loads, locked)

    def _load_prepare(self, payload: bytearray, txns: _ConnTxns) -> bytes | bytearray:
        keys = self._make_keys(payload, LOAD_PREP)
        reads, txn_id = self._reserve_reads(txns, keys)
        if not txn_id:
            return SLOT_HEADER.pack(0, 0)
        locked = txns.loads[txn_id].keys
        count = len(locked)
        if count != len(keys):
            count = next(i for i, key in enumerate(keys) if reads[key][0] != L1Error.SUCCESS)
            if not count:
                self._finish_load(txns, txn_id, commit=False)
                return SLOT_HEADER.pack(0, 0)
            if count < len(locked):
                result = self._l1.finish_read(locked[count:])
                del locked[count:]
                self._check_release(result)
        body = bytearray(SLOT_HEADER.size + count * SLOT.size)
        SLOT_HEADER.pack_into(body, 0, txn_id, count)
        for index, key in enumerate(locked):
            self._pack_slot(body, index, reads[key][1], SLOT_HIT_L1)
        return body

    @staticmethod
    def _check_release(result: dict[ObjectKey, L1Error]) -> None:
        if any(err != L1Error.SUCCESS for err in result.values()):
            raise RuntimeError("LMCache read reservation expired")

    def _finish_load(self, txns: _ConnTxns, txn_id: int, *, commit: bool) -> int:
        pending = txns.loads[txn_id]
        current = pending.salt_gen == self._salt_gen
        try:
            if commit and current:
                self._ctx.storage_manager.touch_cached_keys(pending.keys)
        finally:
            result = self._l1.finish_read(pending.keys)
            del txns.loads[txn_id]
            if not current:
                self._l1.delete(pending.keys, force=False)
            self._check_release(result)
        return len(pending.keys)

    def _load_commit(self, payload: bytearray, txns: _ConnTxns) -> bytes:
        (txn_id,) = LOAD_COMMIT.unpack(payload)
        if txn_id not in txns.loads:
            raise ValueError("Invalid load transaction")
        count = self._finish_load(txns, txn_id, commit=True)
        return struct.pack("<I", count)

    def _stats(self) -> bytes:
        sm = self._ctx.storage_manager
        l1_used, l1_total = sm.get_l1_usage()
        l2_used = 0
        l2_cap = 0
        for usages in sm.get_l2_usages_by_type().values():
            for usage in usages:
                l2_used += int(usage.total_bytes_used)
                l2_cap += int(usage.total_capacity_bytes)
        adapters = sm.l2_adapters()
        data = {
            **self._status(),
            "healthy": not adapters,
            "l1_backend": self._l1.backend_type.value,
            "l2_adapter_count": len(adapters),
            "l1_used_bytes": int(l1_used),
            "l1_total_bytes": int(l1_total),
            "l2_used_bytes": l2_used,
            "l2_capacity_bytes": l2_cap,
        }
        return json.dumps(data, separators=(",", ":")).encode("utf-8")
