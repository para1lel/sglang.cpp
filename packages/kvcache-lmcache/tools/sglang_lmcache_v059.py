from __future__ import annotations

import contextlib
import json
import logging
import os
import queue
import socket
import struct
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchLockMode,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.storage_manager import l1_owners_of
from lmcache.v1.multiprocess.engine_module import DiscoverableModule

if TYPE_CHECKING:
    from lmcache.v1.distributed.api import PrefetchResult
    from lmcache.v1.distributed.storage_manager import StorageManager
    from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
    from lmcache.v1.multiprocess.engine_module import EngineModule, ModuleBuildContext

LOGGER = logging.getLogger(__name__)

MAGIC = 0x34434C53
PROTO_VERSION = 1
HEADER_FMT = "<IHHII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
MAX_PAYLOAD_BYTES = 16 * 1024 * 1024
KEY_BYTES = 32
DEFAULT_PAGE_BYTES = 227840
DELETE_BATCH_SIZE = 256
SOCKET_BACKLOG = 32
SOCKET_ACCEPT_TIMEOUT_S = 0.25
PEERCRED_FMT = "3i"
PEERCRED_SIZE = struct.calcsize(PEERCRED_FMT)
STORE_PREP_HEADER = 8
STORE_COMMIT_SIZE = 12
LOAD_PREP_HEADER = 12
LOAD_COMMIT_SIZE = 8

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
STATUS_TIMEOUT = 5

SLOT_RESERVED = 1
SLOT_HIT_L1 = 1
SLOT_HIT_L2 = 2


def _recv_exact(conn: socket.socket, size: int) -> bytes | None:
    if size == 0:
        return b""
    buf = bytearray(size)
    view = memoryview(buf)
    offset = 0
    while offset < size:
        chunk = conn.recv_into(view[offset:])
        if chunk == 0:
            return None
        offset += chunk
    return bytes(buf)


def _send_frame(conn: socket.socket, op: int, status: int, payload: bytes) -> None:
    header = struct.pack(HEADER_FMT, MAGIC, PROTO_VERSION, op, status, len(payload))
    conn.sendall(header + payload)


def _make_layout(page_bytes: int) -> MemoryLayoutDesc:
    return MemoryLayoutDesc(shapes=[torch.Size([page_bytes])], dtypes=[torch.uint8])


def _parse_keys(payload: bytes, offset: int, count: int) -> list[bytes]:
    expected = offset + (count * KEY_BYTES)
    if len(payload) != expected:
        msg = "Invalid key payload length"
        raise ValueError(msg)
    return [
        payload[offset + (idx * KEY_BYTES) : offset + ((idx + 1) * KEY_BYTES)]
        for idx in range(count)
    ]


class _PendingStore:
    def __init__(
        self,
        keys: list[ObjectKey],
        owners: dict[ObjectKey, int],
        salt_gen: int,
    ) -> None:
        self.keys = keys
        self.owners = owners
        self.salt_gen = salt_gen


class _PendingLoad:
    def __init__(
        self,
        keys: list[ObjectKey],
        l2_keys: list[ObjectKey],
        owners: dict[ObjectKey, int],
    ) -> None:
        self.keys = keys
        self.l2_keys = l2_keys
        self.owners = owners


class _ConnTxns:
    def __init__(self) -> None:
        self.stores: set[int] = set()
        self.loads: set[int] = set()


class SglangKvBridgeModule(DiscoverableModule):
    module_name = "sglang_kv_bridge"

    @classmethod
    def create(cls, build_ctx: ModuleBuildContext) -> EngineModule | None:
        cfg = build_ctx.config_for(cls)
        socket_path = str(cfg.get("socket_path", ""))
        if not socket_path:
            msg = "sglang_kv_bridge requires non-empty socket_path in config"
            raise ValueError(msg)
        disk_dir = str(cfg.get("disk_dir", ""))
        model_name = str(cfg.get("model_name", "deepseek-v41"))
        page_bytes = int(cfg.get("page_bytes", DEFAULT_PAGE_BYTES))
        return cls(
            build_ctx.engine_context,
            socket_path=socket_path,
            disk_dir=disk_dir,
            model_name=model_name,
            page_bytes=page_bytes,
        )

    def __init__(
        self,
        ctx: MPCacheServerContext,
        *,
        socket_path: str,
        disk_dir: str,
        model_name: str,
        page_bytes: int,
    ) -> None:
        self._ctx = ctx
        self._socket_path = socket_path
        self._disk_dir = disk_dir
        self._model_name = model_name
        self._page_bytes = page_bytes
        self._lock = threading.Lock()
        self._salt_gen = 0
        self._next_txn_id = 1
        self._pending_stores: dict[int, _PendingStore] = {}
        self._pending_loads: dict[int, _PendingLoad] = {}
        self._stored_by_gen: dict[int, list[ObjectKey]] = {}
        self._delete_queue: queue.Queue[list[ObjectKey] | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._client_threads: set[threading.Thread] = set()
        self._server_sock = self._bind_socket(socket_path)
        self._delete_thread = threading.Thread(
            target=self._delete_worker,
            name="sglang-kv-delete",
            daemon=True,
        )
        self._delete_thread.start()
        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name="sglang-kv-accept",
            daemon=True,
        )
        self._accept_thread.start()

    @property
    def context(self) -> MPCacheServerContext:
        return self._ctx

    def report_status(self) -> dict[str, Any]:
        with self._lock:
            salt_gen = self._salt_gen
            pending_stores = len(self._pending_stores)
            pending_loads = len(self._pending_loads)
        return {
            "sglang_kv_bridge": {
                "socket_path": self._socket_path,
                "disk_dir": self._disk_dir,
                "salt_gen": salt_gen,
                "pending_stores": pending_stores,
                "pending_loads": pending_loads,
            },
        }

    def close(self) -> None:
        self._stop_event.set()
        with contextlib.suppress(OSError):
            self._server_sock.close()
        self._accept_thread.join(timeout=2.0)
        with self._lock:
            threads = list(self._client_threads)
        for worker in threads:
            worker.join(timeout=1.0)
        self._release_pending_txns()
        self._delete_queue.put(None)
        self._delete_thread.join(timeout=2.0)
        with contextlib.suppress(OSError):
            Path(self._socket_path).unlink()

    def _bind_socket(self, socket_path: str) -> socket.socket:
        path = Path(socket_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            path.unlink()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(socket_path)
        path.chmod(0o600)
        sock.listen(SOCKET_BACKLOG)
        sock.settimeout(SOCKET_ACCEPT_TIMEOUT_S)
        return sock

    def _release_pending_txns(self) -> None:
        sm = self._ctx.storage_manager
        with self._lock:
            stores = list(self._pending_stores.values())
            loads = list(self._pending_loads.values())
            self._pending_stores.clear()
            self._pending_loads.clear()
        for pending in stores:
            with contextlib.suppress(Exception):
                sm.abort_write(pending.keys, pending.owners)
        for pending in loads:
            with contextlib.suppress(Exception):
                sm.finish_read_prefetched(pending.keys, l1_owners=pending.owners)
            if pending.l2_keys:
                with contextlib.suppress(Exception):
                    sm.delete_l1_keys(pending.l2_keys, force=False)

    def _delete_worker(self) -> None:
        sm = self._ctx.storage_manager
        while True:
            keys = self._delete_queue.get()
            if keys is None:
                return
            for _desc, adapter in sm.l2_adapters():
                for start in range(0, len(keys), DELETE_BATCH_SIZE):
                    batch = keys[start : start + DELETE_BATCH_SIZE]
                    with contextlib.suppress(Exception):
                        adapter.delete(batch)

    def _accept_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                conn, _addr = self._server_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                if self._stop_event.is_set():
                    return
                continue
            if not self._check_peer_uid(conn):
                with contextlib.suppress(OSError):
                    conn.close()
                continue
            worker = threading.Thread(
                target=self._serve_client,
                args=(conn,),
                name="sglang-kv-client",
                daemon=True,
            )
            with self._lock:
                self._client_threads.add(worker)
            worker.start()

    @staticmethod
    def _check_peer_uid(conn: socket.socket) -> bool:
        try:
            raw = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, PEERCRED_SIZE)
            _pid, uid, _gid = struct.unpack(PEERCRED_FMT, raw)
        except OSError:
            return False
        return uid == os.geteuid()

    def _release_conn_txns(self, conn_txns: _ConnTxns) -> None:
        if not conn_txns.stores and not conn_txns.loads:
            return
        sm = self._ctx.storage_manager
        stores: list[_PendingStore] = []
        loads: list[_PendingLoad] = []
        with self._lock:
            for txn_id in conn_txns.stores:
                pending_s = self._pending_stores.pop(txn_id, None)
                if pending_s is not None:
                    stores.append(pending_s)
            for txn_id in conn_txns.loads:
                pending_l = self._pending_loads.pop(txn_id, None)
                if pending_l is not None:
                    loads.append(pending_l)
        conn_txns.stores.clear()
        conn_txns.loads.clear()
        for pending in stores:
            with contextlib.suppress(Exception):
                sm.abort_write(pending.keys, pending.owners)
        for pending in loads:
            with contextlib.suppress(Exception):
                sm.finish_read_prefetched(pending.keys, l1_owners=pending.owners)
            if pending.l2_keys:
                with contextlib.suppress(Exception):
                    sm.delete_l1_keys(pending.l2_keys, force=False)

    def _serve_client(self, conn: socket.socket) -> None:
        conn_txns = _ConnTxns()
        try:
            while not self._stop_event.is_set():
                header = _recv_exact(conn, HEADER_SIZE)
                if header is None:
                    return
                magic, version, op, _status, payload_len = struct.unpack(HEADER_FMT, header)
                if magic != MAGIC or version != PROTO_VERSION or payload_len > MAX_PAYLOAD_BYTES:
                    _send_frame(conn, op, STATUS_INVALID, b"Invalid protocol header")
                    return
                payload = _recv_exact(conn, payload_len)
                if payload is None:
                    return
                resp_status, resp_payload = self._dispatch(op, payload, conn_txns)
                _send_frame(conn, op, resp_status, resp_payload)
        except OSError:
            return
        finally:
            self._release_conn_txns(conn_txns)
            with contextlib.suppress(OSError):
                conn.close()
            with self._lock:
                self._client_threads.discard(threading.current_thread())

    def _dispatch(
        self,
        op: int,
        payload: bytes,
        conn_txns: _ConnTxns,
    ) -> tuple[int, bytes]:
        stateless = {
            OP_HELLO: self._handle_hello,
            OP_CLEAR: self._handle_clear,
            OP_STATS: self._handle_stats,
        }
        stateful = {
            OP_STORE_PREPARE: self._handle_store_prepare,
            OP_STORE_COMMIT: self._handle_store_commit,
            OP_LOAD_PREPARE: self._handle_load_prepare,
            OP_LOAD_COMMIT: self._handle_load_commit,
        }
        try:
            if op in stateless:
                return stateless[op](payload)
            if op in stateful:
                return stateful[op](payload, conn_txns)
        except ValueError as exc:
            return STATUS_INVALID, str(exc).encode("utf-8")
        except Exception as exc:
            LOGGER.exception("sglang_kv_bridge op %d failed", op)
            return STATUS_ERROR, str(exc).encode("utf-8")
        return STATUS_INVALID, b"Unknown operation"

    def _make_obj_keys(self, raw_keys: list[bytes], salt_gen: int) -> list[ObjectKey]:
        salt = f"g{salt_gen}"
        return [
            ObjectKey(
                chunk_hash=raw,
                model_name=self._model_name,
                kv_rank=0,
                object_group_id=0,
                cache_salt=salt,
            )
            for raw in raw_keys
        ]

    def _alloc_txn_id(self) -> int:
        with self._lock:
            txn_id = self._next_txn_id
            self._next_txn_id += 1
            return txn_id

    def _handle_hello(self, payload: bytes) -> tuple[int, bytes]:
        if payload:
            msg = "OP_HELLO expects empty payload"
            raise ValueError(msg)
        info = self._ctx.shm_pool_info
        shm_name = info["shm_name"].encode("utf-8")
        pool_size = int(info["pool_size"])
        align_bytes = 4096
        managers = self._ctx.storage_manager.l1_managers()
        if managers:
            align_bytes = int(managers[0].config.memory_config.align_bytes)
        disk_dir = self._disk_dir.encode("utf-8")
        body = (
            struct.pack("<QII", pool_size, align_bytes, len(shm_name))
            + shm_name
            + struct.pack("<I", len(disk_dir))
            + disk_dir
        )
        return STATUS_OK, body

    def _handle_store_prepare(
        self,
        payload: bytes,
        conn_txns: _ConnTxns,
    ) -> tuple[int, bytes]:
        if len(payload) < STORE_PREP_HEADER:
            msg = "Truncated OP_STORE_PREPARE payload"
            raise ValueError(msg)
        page_bytes, count = struct.unpack_from("<II", payload, 0)
        if page_bytes == 0:
            msg = "page_bytes must be positive"
            raise ValueError(msg)
        raw_keys = _parse_keys(payload, STORE_PREP_HEADER, count)
        with self._lock:
            salt_gen = self._salt_gen
        obj_keys = self._make_obj_keys(raw_keys, salt_gen)
        unique_keys: list[ObjectKey] = []
        seen_unique: set[ObjectKey] = set()
        for key in obj_keys:
            if key not in seen_unique:
                seen_unique.add(key)
                unique_keys.append(key)
        sm: StorageManager = self._ctx.storage_manager
        reserved = sm.reserve_write(unique_keys, _make_layout(page_bytes)) if unique_keys else {}
        owners = l1_owners_of(reserved)
        reserved_keys: list[ObjectKey] = []
        reserved_owners: dict[ObjectKey, int] = {}
        emitted: set[ObjectKey] = set()
        entries = bytearray()
        for key in obj_keys:
            mem_obj = None if key in emitted else reserved.get(key)
            if mem_obj is None:
                entries.extend(struct.pack("<QII", 0, 0, 0))
            else:
                emitted.add(key)
                reserved_keys.append(key)
                reserved_owners[key] = owners[key]
                entries.extend(
                    struct.pack(
                        "<QII",
                        int(mem_obj.shm_offset),
                        int(mem_obj.shm_byte_length),
                        SLOT_RESERVED,
                    ),
                )
        txn_id = 0
        if reserved_keys:
            txn_id = self._alloc_txn_id()
            with self._lock:
                self._pending_stores[txn_id] = _PendingStore(
                    reserved_keys,
                    reserved_owners,
                    salt_gen,
                )
            conn_txns.stores.add(txn_id)
        return STATUS_OK, struct.pack("<QI", txn_id, count) + bytes(entries)

    def _handle_store_commit(
        self,
        payload: bytes,
        conn_txns: _ConnTxns,
    ) -> tuple[int, bytes]:
        if len(payload) != STORE_COMMIT_SIZE:
            msg = "Invalid OP_STORE_COMMIT payload"
            raise ValueError(msg)
        txn_id, ok = struct.unpack("<QI", payload)
        conn_txns.stores.discard(txn_id)
        with self._lock:
            pending = self._pending_stores.pop(txn_id, None)
        if pending is None:
            return STATUS_OK, struct.pack("<I", 0)
        sm = self._ctx.storage_manager
        if ok != 0:
            sm.finish_write(pending.keys, pending.owners)
            with self._lock:
                if pending.salt_gen == self._salt_gen:
                    self._stored_by_gen.setdefault(pending.salt_gen, []).extend(pending.keys)
                else:
                    self._delete_queue.put(pending.keys)
            return STATUS_OK, struct.pack("<I", len(pending.keys))
        sm.abort_write(pending.keys, pending.owners)
        return STATUS_OK, struct.pack("<I", 0)

    def _handle_load_prepare(
        self,
        payload: bytes,
        conn_txns: _ConnTxns,
    ) -> tuple[int, bytes]:
        if len(payload) < LOAD_PREP_HEADER:
            msg = "Truncated OP_LOAD_PREPARE payload"
            raise ValueError(msg)
        page_bytes, timeout_ms, count = struct.unpack_from("<III", payload, 0)
        if page_bytes == 0:
            msg = "page_bytes must be positive"
            raise ValueError(msg)
        raw_keys = _parse_keys(payload, LOAD_PREP_HEADER, count)
        if not raw_keys:
            return STATUS_OK, struct.pack("<QI", 0, 0)
        with self._lock:
            salt_gen = self._salt_gen
        obj_keys = self._make_obj_keys(raw_keys, salt_gen)
        sm = self._ctx.storage_manager
        spec = PrefetchTaskSpec(
            key_groups=[GroupedObjectKeys(obj_keys, 0, _make_layout(page_bytes))],
            fetching_policy="prefix",
            lock_mode=PrefetchLockMode.LOCK,
        )
        handle = sm.submit_prefetch_task(spec)
        timeout_s = max(0.05, timeout_ms / 1000.0) if timeout_ms > 0 else 30.0
        if not sm.wait_prefetch_status(handle, timeout_s):
            abandoned = sm.abandon_prefetch_task(handle)
            if abandoned:
                abandoned_keys = list(abandoned)
                sm.finish_read_prefetched(abandoned_keys, l1_owners=abandoned)
                sm.delete_l1_keys(abandoned_keys, force=False)
            return STATUS_TIMEOUT, b"Prefetch timed out"
        result = sm.query_prefetch_status(handle)
        if result is None or not result.hit_cells:
            return STATUS_OK, struct.pack("<QI", 0, 0)
        return self._build_load_response(obj_keys, result, conn_txns)

    def _build_load_response(
        self,
        obj_keys: list[ObjectKey],
        result: PrefetchResult,
        conn_txns: _ConnTxns,
    ) -> tuple[int, bytes]:
        sm = self._ctx.storage_manager
        hit_bitmap = result.hit_cells[0]
        l2_bitmap = result.l2_hit_cells[0] if result.l2_hit_cells else None
        hit_count = 0
        for idx in range(len(obj_keys)):
            if hit_bitmap.test(idx):
                hit_count += 1
            else:
                break
        if hit_count == 0:
            return STATUS_OK, struct.pack("<QI", 0, 0)
        prefix_keys = obj_keys[:hit_count]
        read_keys, mem_objs = sm.unsafe_read(prefix_keys, l1_owners=result.l1_owners)
        if len(read_keys) != hit_count or len(mem_objs) != hit_count:
            sm.finish_read_prefetched(prefix_keys, l1_owners=result.l1_owners)
            l2_drop = [
                key
                for idx, key in enumerate(prefix_keys)
                if l2_bitmap is not None and l2_bitmap.test(idx)
            ]
            if l2_drop:
                sm.delete_l1_keys(l2_drop, force=False)
            return STATUS_OK, struct.pack("<QI", 0, 0)
        l2_keys: list[ObjectKey] = []
        entries = bytearray()
        for idx, mem_obj in enumerate(mem_objs):
            is_l2 = l2_bitmap is not None and l2_bitmap.test(idx)
            if is_l2:
                l2_keys.append(prefix_keys[idx])
            flags = SLOT_HIT_L2 if is_l2 else SLOT_HIT_L1
            entries.extend(
                struct.pack("<QII", int(mem_obj.shm_offset), int(mem_obj.shm_byte_length), flags),
            )
        txn_id = self._alloc_txn_id()
        with self._lock:
            self._pending_loads[txn_id] = _PendingLoad(prefix_keys, l2_keys, result.l1_owners)
        conn_txns.loads.add(txn_id)
        return STATUS_OK, struct.pack("<QI", txn_id, hit_count) + bytes(entries)

    def _handle_load_commit(
        self,
        payload: bytes,
        conn_txns: _ConnTxns,
    ) -> tuple[int, bytes]:
        if len(payload) != LOAD_COMMIT_SIZE:
            msg = "Invalid OP_LOAD_COMMIT payload"
            raise ValueError(msg)
        (txn_id,) = struct.unpack("<Q", payload)
        conn_txns.loads.discard(txn_id)
        with self._lock:
            pending = self._pending_loads.pop(txn_id, None)
        if pending is None:
            return STATUS_OK, struct.pack("<I", 0)
        sm = self._ctx.storage_manager
        sm.finish_read_prefetched(pending.keys, l1_owners=pending.owners)
        if pending.l2_keys:
            sm.delete_l1_keys(pending.l2_keys, force=False)
        return STATUS_OK, struct.pack("<I", len(pending.keys))

    def _handle_clear(self, payload: bytes) -> tuple[int, bytes]:
        if payload:
            msg = "OP_CLEAR expects empty payload"
            raise ValueError(msg)
        sm = self._ctx.storage_manager
        sm.clear(force=False)
        old_keys: list[ObjectKey] = []
        with self._lock:
            self._salt_gen += 1
            new_gen = self._salt_gen
            for gen_id, keys in list(self._stored_by_gen.items()):
                if gen_id < new_gen:
                    old_keys.extend(keys)
                    del self._stored_by_gen[gen_id]
        if old_keys:
            self._delete_queue.put(old_keys)
        return STATUS_OK, struct.pack("<Q", new_gen)

    def _handle_stats(self, payload: bytes) -> tuple[int, bytes]:
        if payload:
            msg = "OP_STATS expects empty payload"
            raise ValueError(msg)
        sm = self._ctx.storage_manager
        l1_used, l1_total = sm.get_l1_usage()
        l2_used = 0
        l2_cap = 0
        for usages in sm.get_l2_usages_by_type().values():
            for usage in usages:
                l2_used += int(usage.total_bytes_used)
                l2_cap += int(usage.total_capacity_bytes)
        with self._lock:
            salt_gen = self._salt_gen
            pending_stores = len(self._pending_stores)
            pending_loads = len(self._pending_loads)
        data = {
            "healthy": True,
            "salt_gen": salt_gen,
            "l1_used_bytes": int(l1_used),
            "l1_total_bytes": int(l1_total),
            "l2_used_bytes": l2_used,
            "l2_capacity_bytes": l2_cap,
            "pending_stores": pending_stores,
            "pending_loads": pending_loads,
        }
        return STATUS_OK, json.dumps(data, separators=(",", ":")).encode("utf-8")
