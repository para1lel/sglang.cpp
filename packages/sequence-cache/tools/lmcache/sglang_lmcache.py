from __future__ import annotations

import concurrent.futures
import contextlib
import os
import re
import select
import socket
import socketserver
import struct
import threading
import time
from collections import Counter
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch
from lmcache.logging import init_logger
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.internal_api import L1ManagerListener
from lmcache.v1.distributed.l1_manager.dram import DramL1Manager
from lmcache.v1.distributed.storage_manager import _L1_WRITE_TAG, l1_owners_of
from lmcache.v1.multiprocess.engine_module import DiscoverableModule
from sglang_gpu_transfer import (
    DIGEST_BYTES,
    DRAFT_FAMILY,
    GDN_CHECKPOINT_TOKENS,
    GDN_END,
    MAX_TOKENS,
    PREFIX_CHUNK,
    DeviceCopies,
    Transfer,
)
from sglang_socket import OwnedUnixStreamServer

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Mapping, Sequence

    from lmcache.lmcache_native import TTLLock
    from lmcache.v1.distributed.error import L1Error
    from lmcache.v1.distributed.l1_manager.base import L1ObjectState
    from lmcache.v1.distributed.storage_manager import StorageManager
    from lmcache.v1.memory_management import MemoryObj
    from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
    from lmcache.v1.multiprocess.engine_module import ModuleBuildContext
    from sglang_gpu_transfer import GdnRecord, NativeRecord, Retention

    PinnedEntries = dict[ObjectKey, tuple[L1ObjectState, "DmaLock"]]
    ReadableObjects = Mapping[ObjectKey, MemoryObj]
    ReadWriteObjects = dict[ObjectKey, MemoryObj]
    TransferRecord = NativeRecord | GdnRecord


VERSION = "0.5.8"
WIRE_VERSION = VERSION + "+native-v5"
MAGIC = b"SLC3"
HEADER = struct.Struct("!4sIQ")
MAX_METADATA = 64 << 20
MAX_KEYS = 1 << 20
LOOKUP_BATCH = 4096
READY_OP = 1
LOOKUP_OP = 2
CLEAR_OP = 5
DELETE_OP = 6
LEASE_STATUS_OP = 8
LOOKUP_PREFIX_OP = 9
RETRIEVE_OP = 10
STORE_OP = 11
WORKERS = 16
REQUEST_TIMEOUT = 10
LOG = init_logger(__name__)


def object_key(namespace: str, family: int, identity: bytes, endpoint: int = 0) -> ObjectKey:
    key = ObjectKey(
        chunk_hash=identity,
        model_name="sglang.cpp.gpu.v2",
        kv_rank=0,
        object_group_id=family,
        cache_salt=namespace,
    )
    if endpoint:
        return ObjectKey(identity=key.identity, extra_attributes={GDN_END: endpoint})
    return key


class GdnEndpoints(L1ManagerListener):
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.by_key: dict[ObjectKey, int] = {}
        self.counts: Counter[int] = Counter()

    def positions(self) -> set[int]:
        with self.lock:
            return set(self.counts)

    def snapshot(self, limit: int) -> list[int]:
        return sorted((end for end in self.positions() if end <= limit), reverse=True)

    def on_l1_keys_write_finished(self, keys: Iterable[ObjectKey]) -> None:
        with self.lock:
            for key in keys:
                end = cast("int | None", key.extra_attributes.get(GDN_END))
                if (
                    end is not None
                    and 0 < end <= MAX_TOKENS
                    and end % GDN_CHECKPOINT_TOKENS == 0
                    and key not in self.by_key
                ):
                    self.by_key[key] = end
                    self.counts[end] += 1

    def on_l1_keys_deleted_by_manager(self, keys: list[ObjectKey]) -> None:
        with self.lock:
            for key in keys:
                end = self.by_key.pop(key, None)
                if end is not None:
                    self.counts[end] -= 1
                    if not self.counts[end]:
                        del self.counts[end]

    def on_l1_keys_reserved_read(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_read_finished(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_reserved_write(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_finish_write_and_reserve_read(self, keys: list[ObjectKey]) -> None:
        self.on_l1_keys_write_finished(keys)

    def on_l1_keys_accessed(self, keys: list[ObjectKey]) -> None:
        pass


class TransferMetadata:
    def __init__(self, request: Request) -> None:
        self.body = BytesIO(request.read(request.remaining))

    def read(self, size: int) -> bytes:
        data = self.body.read(size)
        if len(data) != size:
            raise ValueError("truncated native GPU transfer")
        return data

    def number(self, width: int) -> int:
        return int.from_bytes(self.read(width), "big")

    def end(self) -> None:
        if self.body.read(1):
            raise ValueError("unexpected native GPU transfer bytes")


class PrefixLookup:
    def __init__(self, request: Request, namespace: str, records: Records) -> None:
        self.count = request.number(4)
        self.draft = request.number(1)
        if (
            self.count > MAX_TOKENS
            or self.draft > 1
            or self.count * DIGEST_BYTES != request.remaining
        ):
            raise ValueError("invalid prefix lookup size")
        self.digests = request.read(request.remaining)
        self.namespace = namespace
        self.records = records
        self.request = request

    def key(self, family: int, end: int) -> ObjectKey:
        index = (end - 1 + (family == DRAFT_FAMILY)) * DIGEST_BYTES
        return object_key(self.namespace, family, bytes(self.digests[index : index + DIGEST_BYTES]))

    def present(self, family: int, ends: Sequence[int]) -> Generator[bool, None, None]:
        for start in range(0, len(ends), LOOKUP_BATCH):
            self.request.time_left()
            keys = [self.key(family, end) for end in ends[start : start + LOOKUP_BATCH]]
            with self.records.read(keys) as resident:
                found = [key in resident for key in keys]
            yield from found

    def full_coverage(self, family: int, limit: int) -> int:
        ends = range(PREFIX_CHUNK, limit + 1, PREFIX_CHUNK)
        for end, found in zip(ends, self.present(family, ends), strict=False):
            if not found:
                return end - PREFIX_CHUNK
        return limit // PREFIX_CHUNK * PREFIX_CHUNK

    def coverage(self) -> tuple[int, int, list[tuple[int, bool]]]:
        full = self.full_coverage(1, self.count)
        tail = range(min(self.count, full + PREFIX_CHUNK - 1), full, -1)
        gqa = next(
            (end for end, found in zip(tail, self.present(1, tail), strict=False) if found), full
        )
        ends = self.records.gdn_endpoints.snapshot(self.count)
        states = [end for end, found in zip(ends, self.present(2, ends), strict=False) if found]
        if not self.draft:
            return gqa, 0, [(end, False) for end in states]

        draft_limit = max(0, self.count - 1)
        draft_full = self.full_coverage(DRAFT_FAMILY, draft_limit)
        tails = set(range(draft_full + 1, min(draft_limit, draft_full + PREFIX_CHUNK - 1) + 1))
        tails.update(end - 1 for end in states if end - 1 < draft_full and (end - 1) % PREFIX_CHUNK)
        ordered_tails = sorted(tails)
        resident_tails = {
            end
            for end, found in zip(
                ordered_tails, self.present(DRAFT_FAMILY, ordered_tails), strict=True
            )
            if found
        }
        return (
            gqa,
            max(draft_full, max(resident_tails, default=0)),
            [
                (
                    end,
                    (end - 1 <= draft_full and (end - 1) % PREFIX_CHUNK == 0)
                    or end - 1 in resident_tails,
                )
                for end in states
            ],
        )


class Request:
    def __init__(self, peer: socket.socket, deadline: float) -> None:
        self.peer = peer
        self.deadline = deadline
        self.armed = False
        self.remaining = HEADER.size
        magic, self.op, self.remaining = HEADER.unpack(self.read(HEADER.size))
        if magic != MAGIC:
            raise ValueError("invalid frame magic")
        if self.remaining > MAX_METADATA:
            raise ValueError("request too large")

    def time_left(self) -> float:
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("LMCache request deadline exceeded")
        return left

    def check_mutation(self) -> None:
        if not self.armed:
            self.time_left()
        hangup = select.POLLRDHUP | select.POLLHUP | select.POLLERR
        poller = select.poll()
        poller.register(self.peer, hangup)
        if poller.poll(0):
            raise ConnectionError("LMCache caller disconnected while waiting")

    def receive(self, data: memoryview) -> None:
        if len(data) > self.remaining:
            raise ValueError("truncated request")
        self.remaining -= len(data)
        while data:
            self.peer.settimeout(self.time_left())
            count = self.peer.recv_into(data)
            if not count:
                raise EOFError("incomplete LMCache request")
            data = data[count:]

    def read(self, size: int) -> bytearray:
        if size > self.remaining:
            raise ValueError("truncated request")
        data = bytearray(size)
        self.receive(memoryview(data))
        return data

    def number(self, width: int) -> int:
        return int.from_bytes(self.read(width), "big")

    def key(self, namespace: str) -> ObjectKey:
        family = self.number(1)
        identity = bytes(self.read(self.number(2)))
        if family not in (1, 2, 3) or not identity:
            raise ValueError("invalid record key")
        return object_key(namespace, family, identity)

    def end(self) -> None:
        if self.remaining:
            raise ValueError("unexpected request bytes")

    def reply(self, status: int, data: bytes | bytearray = b"") -> None:
        self.peer.settimeout(self.time_left())
        self.peer.sendall(HEADER.pack(MAGIC, status, len(data)))
        if data:
            self.peer.settimeout(self.time_left())
            self.peer.sendall(data)

    def arm(self, admission: bytes) -> None:
        self.reply(4, admission)
        self.peer.settimeout(self.time_left())
        if self.peer.recv(1) != b"\x01":
            raise EOFError("GPU operation was not armed")
        self.armed = True

    def release_reply(self, status: int, data: bytes = b"") -> None:
        self.peer.settimeout(REQUEST_TIMEOUT)
        self.peer.sendall(HEADER.pack(MAGIC, status, len(data)) + data)


class DmaFinishing(threading.local):
    locks: set[DmaLock]


class DmaWriting(threading.local):
    reserved: ReadWriteObjects
    entries: PinnedEntries
    published: set[ObjectKey]
    key: ObjectKey | None


class DmaLock:
    def __init__(self, ttl: TTLLock, finishing: DmaFinishing) -> None:
        self.ttl = ttl
        self.finishing = finishing
        self.pins = 0

    def is_locked(self) -> bool:
        return self.pins > 0 or self.ttl.is_locked()

    def lock(self) -> None:
        self.ttl.lock()

    def unlock(self) -> None:
        locks = getattr(self.finishing, "locks", None)
        if locks is not None and self in locks:
            locks.remove(self)
            self.pins -= 1
        else:
            self.ttl.unlock()


class DmaReservations(L1ManagerListener):
    """Keep eviction and reservation under the pinned manager's own mutex."""

    def __init__(self, manager: DramL1Manager) -> None:
        match manager:
            case DramL1Manager(
                _lock=lock,
                _objects=objects,
                _registered_listeners=listeners,
                _get_staging=get_staging,
                _report_read_reserved=report_read_reserved,
            ):
                self.lock = lock
                self.objects = objects
                self.listeners = listeners
                self.get_staging: Callable[[ObjectKey, str], L1ObjectState | None] = get_staging
                self.report_read_reserved: Callable[[list[ObjectKey]], None] = report_read_reserved
            case _:
                raise RuntimeError("Incompatible LMCache 0.5.8 DRAM manager state")
        self.manager = manager
        self.finishing = DmaFinishing()
        self.writing = DmaWriting()
        self.activity_lock = threading.Lock()
        self.active = 0
        self.clear_l1 = manager.clear
        self.delete_l1 = manager.delete
        manager.clear = self.clear
        manager.delete = self.delete
        with self.lock:
            self.listeners.insert(0, self)

    @contextlib.contextmanager
    def activity(self) -> Generator[None, None, None]:
        with self.activity_lock:
            self.active += 1
        try:
            yield
        finally:
            with self.activity_lock:
                self.active -= 1

    def clear(self, *positional_force: bool, force: bool | None = None) -> None:
        with self.reclaim(*positional_force, force=force) as forced:
            self.clear_l1(force=forced)

    def delete(
        self, keys: list[ObjectKey], *positional_force: bool, force: bool | None = None
    ) -> dict[ObjectKey, L1Error]:
        with self.reclaim(*positional_force, force=force) as forced:
            return self.delete_l1(keys, force=forced)

    @contextlib.contextmanager
    def reclaim(self, *positional_force: bool, force: bool | None) -> Generator[bool, None, None]:
        if positional_force:
            if len(positional_force) != 1 or force is not None:
                raise TypeError("force must be supplied at most once")
            (force,) = positional_force
        if not force:
            yield False
            return
        with self.activity_lock:
            if self.active:
                raise RuntimeError("Cannot force reclaim during an active sglang DMA reservation")
            yield True

    def pin(self, entry: L1ObjectState, field: str) -> DmaLock:
        lock: TTLLock | DmaLock = getattr(entry, field)
        if not isinstance(lock, DmaLock):
            lock = DmaLock(lock, self.finishing)
            setattr(entry, field, lock)
        lock.pins += 1
        return lock

    @contextlib.contextmanager
    def read(self, keys: Iterable[ObjectKey]) -> Generator[ReadWriteObjects, None, None]:
        with self.activity(), self.read_pinned(keys) as entries:
            yield entries

    @contextlib.contextmanager
    def read_pinned(self, keys: Iterable[ObjectKey]) -> Generator[ReadWriteObjects, None, None]:
        entries: PinnedEntries = {}
        try:
            with self.lock:
                for key in dict.fromkeys(keys):
                    entry = self.objects.get(key)
                    if entry is not None:
                        entries[key] = (entry, self.pin(entry, "read_lock"))
                self.report_read_reserved(list(entries))
            yield {key: entry.memory_obj for key, (entry, _) in entries.items()}
        finally:
            if entries:
                self.finish_read(entries)

    def finish_read(self, entries: PinnedEntries) -> None:
        with self.lock:
            pending = {
                key: lock
                for key, (entry, lock) in entries.items()
                if self.objects.get(key) is entry and entry.read_lock is lock
            }
        self.finishing.locks = set(pending.values())
        try:
            if pending:
                self.manager.finish_read(list(pending))
        finally:
            unconsumed = self.finishing.locks
            del self.finishing.locks
            with self.lock:
                for key, (entry, lock) in entries.items():
                    if key not in pending or lock in unconsumed:
                        lock.pins -= 1
                    if lock.pins == 0 and entry.read_lock is lock:
                        entry.read_lock = lock.ttl

    @contextlib.contextmanager
    def write(
        self, storage: StorageManager, reserved: ReadWriteObjects
    ) -> Generator[None, None, None]:
        with self.activity(), self.write_pinned(storage, reserved):
            yield

    @contextlib.contextmanager
    def write_pinned(
        self, storage: StorageManager, reserved: ReadWriteObjects
    ) -> Generator[None, None, None]:
        self.writing.reserved = reserved
        self.writing.entries = {}
        self.writing.published = set()
        self.writing.key = None
        try:
            yield
        finally:
            entries = self.writing.entries
            try:
                with self.lock:
                    aborted = {
                        key: obj
                        for key, obj in reserved.items()
                        if self.get_staging(key, _L1_WRITE_TAG) is entries[key][0]
                    }
                if aborted:
                    storage.abort_write(list(aborted), l1_owners_of(aborted))
            finally:
                with self.lock:
                    for entry, lock in entries.values():
                        if entry.write_lock is lock:
                            entry.write_lock = lock.ttl
                del self.writing.entries, self.writing.published, self.writing.key
                del self.writing.reserved

    def reserve_write(
        self,
        storage: StorageManager,
        key: ObjectKey,
        layout: MemoryLayoutDesc,
        reserved: ReadWriteObjects,
    ) -> bool:
        with self.lock:
            if self.get_staging(key, _L1_WRITE_TAG) is not None:
                return False
        self.writing.key = key
        try:
            objects = storage.reserve_write([key], layout)
            return key in self.writing.entries and objects.get(key) is reserved[key]
        finally:
            self.writing.key = None

    def finish_write(
        self, storage: StorageManager, key: ObjectKey, reserved: ReadWriteObjects
    ) -> bool:
        storage.finish_write([key], l1_owners_of({key: reserved[key]}))
        return key in self.writing.published

    def on_l1_keys_reserved_write(self, keys: list[ObjectKey]) -> None:
        key = getattr(self.writing, "key", None)
        if key is not None and key in keys:
            entry = self.get_staging(key, _L1_WRITE_TAG)
            if entry is not None:
                self.writing.entries[key] = (entry, self.pin(entry, "write_lock"))
                self.writing.reserved[key] = entry.memory_obj

    def on_l1_keys_write_finished(self, keys: list[ObjectKey]) -> None:
        entries = getattr(self.writing, "entries", {})
        for key in keys:
            if key in entries and self.objects.get(key) is entries[key][0]:
                self.writing.published.add(key)

    def on_l1_keys_reserved_read(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_read_finished(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_finish_write_and_reserve_read(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_deleted_by_manager(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_accessed(self, keys: list[ObjectKey]) -> None:
        pass


class Records:
    def __init__(self, storage: StorageManager, *, single_device: bool = False) -> None:
        self.storage = storage
        (self.l1,) = storage.l1_managers()
        if not isinstance(self.l1, DramL1Manager) or storage.l2_adapters():
            raise ValueError("sglang LMCache requires a dedicated DRAM L1 daemon")
        self.device = DeviceCopies(single_device=single_device)
        self.writes = threading.Condition()
        self.writing_keys: set[ObjectKey] = set()
        self.dma = DmaReservations(self.l1)
        self.gdn_endpoints = GdnEndpoints()
        with self.dma.lock:
            self.gdn_endpoints.on_l1_keys_write_finished(self.dma.objects)
            self.dma.listeners.append(self.gdn_endpoints)

    @contextlib.contextmanager
    def read(self, keys: Iterable[ObjectKey]) -> Generator[ReadWriteObjects, None, None]:
        with self.dma.read(keys) as resident:
            yield resident

    def lookup(self, request: Request, namespace: str) -> None:
        count = request.number(4)
        if count > MAX_KEYS or count * 4 > request.remaining:
            raise ValueError("invalid lookup size")
        found = bytearray(count)
        for start in range(0, count, LOOKUP_BATCH):
            end = min(start + LOOKUP_BATCH, count)
            keys = [request.key(namespace) for _ in range(start, end)]
            with self.read(list(dict.fromkeys(keys))) as resident:
                found[start:end] = bytes(key in resident for key in keys)
        request.end()
        request.reply(0, found)

    @contextlib.contextmanager
    def claim_write(self, request: Request, keys: list[ObjectKey]) -> Generator[None, None, None]:
        with self.writes:
            while not self.writing_keys.isdisjoint(keys):
                request.check_mutation()
                self.writes.wait(timeout=0.25)
            request.check_mutation()
            self.writing_keys.update(keys)
        try:
            yield
        finally:
            with self.writes:
                self.writing_keys.difference_update(keys)
                self.writes.notify_all()

    def touch_prefix(self, transfer: Transfer, *, stored: bool = False) -> None:
        ordered = [(record.prefix_end, record.key) for record in transfer.records]
        with self.dma.lock:
            if stored and transfer.retention is not None:
                ordered.extend(self.resident_anchors(transfer.retention, self.dma.objects))
            ordered.sort(key=lambda item: item[0])
            self.l1.touch_keys(
                list(dict.fromkeys(key for _, key in ordered if key in self.dma.objects))
            )

    @staticmethod
    def resident_anchors(
        retention: Retention, objects: Mapping[ObjectKey, object]
    ) -> Generator[tuple[int, ObjectKey], None, None]:
        def consecutive(keys: list[ObjectKey]) -> int:
            return next((index for index, key in enumerate(keys) if key not in objects), len(keys))

        target_ready = consecutive(retention.gqa_chunks)
        draft_ready = consecutive(retention.draft_chunks)
        target_needed = draft_needed = 0
        for end, target, anchor, shifted in retention.anchors:
            target_chunks = (end - 1) // PREFIX_CHUNK
            draft_chunks = (end - 2) // PREFIX_CHUNK if shifted is not None else 0
            if (
                target_chunks <= target_ready
                and draft_chunks <= draft_ready
                and target in objects
                and anchor in objects
                and (shifted is None or shifted in objects)
            ):
                yield end, target
                yield end, anchor
                if shifted is not None:
                    yield end, shifted
                target_needed = target_chunks
                draft_needed = draft_chunks
        for index in range(target_needed):
            yield (index + 1) * PREFIX_CHUNK, retention.gqa_chunks[index]
        for index in range(draft_needed):
            yield (index + 1) * PREFIX_CHUNK + 1, retention.draft_chunks[index]

    def retrieve(self, request: Request, transfer: Transfer) -> tuple[int, bytes]:
        keys = [record.key for record in transfer.records]
        with self.read(keys) as resident:
            if any(not self.fits(resident, record) for record in transfer.records):
                return 1, b""
            request.check_mutation()
            self.device.run(transfer, transfer.records, resident, store=False)
            self.touch_prefix(transfer)
            return self.receipt(transfer.records, store=False)

    def store(self, request: Request, transfer: Transfer) -> tuple[int, bytes]:
        keys = [record.key for record in transfer.records]
        with self.claim_write(request, keys), self.read(keys) as resident:
            pending = [record for record in transfer.records if record.key not in resident]
            if any(
                not self.fits(resident, record)
                for record in transfer.records
                if record.key in resident
            ):
                return 3, b""
            result = self.write(request, transfer, pending)
            if result[0] == 0:
                self.touch_prefix(transfer, stored=True)
            return result

    def write(
        self, request: Request, transfer: Transfer, pending: Sequence[TransferRecord]
    ) -> tuple[int, bytes]:
        reserved: ReadWriteObjects = {}
        with self.dma.write(self.storage, reserved):
            for record in pending:
                request.check_mutation()
                layout = MemoryLayoutDesc([torch.Size([record.size])], [torch.uint8])
                if not self.dma.reserve_write(self.storage, record.key, layout, reserved):
                    return 3, b""
            if pending:
                self.device.run(transfer, pending, reserved, store=True)
            request.check_mutation()
            for record in pending:
                if not self.dma.finish_write(self.storage, record.key, reserved):
                    return 3, b""
                del reserved[record.key]
            return self.receipt(pending, store=True)

    @staticmethod
    def fits(resident: ReadableObjects, record: TransferRecord) -> bool:
        obj = resident.get(record.key)
        return obj is not None and obj.get_size() == record.size

    @staticmethod
    def receipt(records: Iterable[TransferRecord], *, store: bool) -> tuple[int, bytes]:
        tally = [0, 0, 0]
        tokens = 0
        for record in records:
            family = record.key.object_group_id
            tally[family - 1] += record.size
            if store and family == 1:
                tokens += record.tokens
        return 0, struct.pack("!QQQI", *tally, tokens)


class SocketServer(OwnedUnixStreamServer):
    request_queue_size = 64

    def __init__(
        self,
        endpoint: str,
        namespace: str,
        records: Records,
        device_copies: DeviceCopies | None = None,
    ) -> None:
        self.namespace = namespace.encode("ascii")
        self.records = records
        self.device_copies = device_copies
        self.incarnation = os.urandom(16)
        self.leases: set[bytes] = set()
        self.condition = threading.Condition()
        self.operations = 0
        self.pending_mutations = 0
        device_count = 1 if device_copies is None else len(device_copies.devices)
        workers = WORKERS * device_count
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
        self.slots = threading.BoundedSemaphore(workers)
        self.gpu_slots = threading.BoundedSemaphore((WORKERS - 4) * device_count)
        super().__init__(endpoint, Handler)

    def verify_request(self, request: socket.socket, _address: str | bytes) -> bool:
        credentials = request.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
        return struct.unpack("3i", credentials)[1] == os.geteuid()

    def process_request(self, request: socket.socket, address: str | bytes) -> None:
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        self.pool.submit(self.run_request, request, address)

    def run_request(self, request: socket.socket, address: str | bytes) -> None:
        try:
            self.finish_request(request, address)
        finally:
            self.shutdown_request(request)
            self.slots.release()

    @contextlib.contextmanager
    def lease(self, request: Request) -> Generator[None, None, None]:
        token = os.urandom(16)
        with self.condition:
            self.leases.add(token)
        try:
            request.arm(struct.pack("!16s16sI", self.incarnation, token, os.getpid()))
            yield
        finally:
            with self.condition:
                self.leases.remove(token)

    def lease_status(self, request: Request) -> None:
        incarnation = request.read(16)
        token = bytes(request.read(16))
        request.end()
        with self.condition:
            status = 3 if incarnation != self.incarnation else (4 if token in self.leases else 0)
        request.reply(status)

    @contextlib.contextmanager
    def operation(self, request: Request, *, exclusive: bool) -> Generator[None, None, None]:
        with self.condition:
            if exclusive:
                self.pending_mutations += 1
            ready = False
            try:
                if exclusive:
                    ready = self.condition.wait_for(
                        lambda: self.operations == 0, timeout=request.time_left()
                    )
                else:
                    ready = self.condition.wait_for(
                        lambda: self.pending_mutations == 0, timeout=request.time_left()
                    )
            finally:
                if exclusive and not ready:
                    self.pending_mutations -= 1
                    self.condition.notify_all()
            if not ready:
                raise TimeoutError("LMCache operation deadline exceeded")
            self.operations += 1
        try:
            yield
        finally:
            with self.condition:
                self.operations -= 1
                if exclusive:
                    self.pending_mutations -= 1
                self.condition.notify_all()

    def close(self) -> None:
        self.shutdown()
        self.pool.shutdown()
        try:
            self.close_endpoint()
        except FileExistsError:
            LOG.warning("LMCache endpoint was replaced: %s", self.server_address)


class Handler(socketserver.BaseRequestHandler):
    request: socket.socket
    server: SocketServer

    def handle(self) -> None:
        deadline = time.monotonic() + REQUEST_TIMEOUT
        try:
            self.handle_request(Request(self.request, deadline))
        except (EOFError, OSError):
            return
        except Exception as error:
            if not isinstance(error, ValueError):
                LOG.exception("LMCache storage operation failed")
            detail = str(error).encode("utf-8", errors="replace")[:1024]
            with contextlib.suppress(OSError):
                left = deadline - time.monotonic()
                if left <= 0:
                    return
                self.request.settimeout(left)
                self.request.sendall(HEADER.pack(MAGIC, 2, len(detail)) + detail)

    def handle_request(self, request: Request) -> None:
        namespace = request.read(request.number(2))
        if namespace != self.server.namespace:
            raise ValueError("wrong LMCache namespace")
        if request.op == READY_OP:
            self.ready(request)
            return
        if request.op == LEASE_STATUS_OP:
            self.server.lease_status(request)
            return
        with self.server.operation(request, exclusive=request.op in (CLEAR_OP, DELETE_OP)):
            self.dispatch(request, namespace.decode("ascii"))

    def ready(self, request: Request) -> None:
        uuid_bytes = 16
        if request.remaining % uuid_bytes:
            raise ValueError("invalid readiness GPU UUID list")
        uuids = request.read(request.remaining)
        copies = self.server.device_copies
        if any(
            copies is None or bytes(uuids[index : index + uuid_bytes]) not in copies.devices
            for index in range(0, len(uuids), uuid_bytes)
        ):
            request.reply(3)
        else:
            request.reply(0, WIRE_VERSION.encode("ascii"))

    def dispatch(self, request: Request, namespace: str) -> None:
        records = self.server.records
        if request.op == LOOKUP_OP:
            records.lookup(request, namespace)
        elif request.op in (RETRIEVE_OP, STORE_OP):
            if not self.server.gpu_slots.acquire(blocking=False):
                request.reply(3)
                return
            try:
                metadata = TransferMetadata(request)
                transfer = Transfer.parse(
                    metadata,
                    lambda family, identity, endpoint: object_key(
                        namespace, family, identity, endpoint
                    ),
                    store=request.op == STORE_OP,
                )
                if self.server.device_copies is not None:
                    self.server.device_copies.device_for(transfer.device)
                operation = records.retrieve if request.op == RETRIEVE_OP else records.store
                with self.server.lease(request):
                    result = operation(request, transfer)
                request.release_reply(*result)
            finally:
                self.server.gpu_slots.release()
        elif request.op == CLEAR_OP:
            request.end()
            request.check_mutation()
            records.storage.clear()
            request.reply(0)
        elif request.op == DELETE_OP:
            key = request.key(namespace)
            request.end()
            request.check_mutation()
            _, skipped = records.storage.delete_l1_keys([key])
            request.reply(1 if skipped else 0)
        elif request.op == LOOKUP_PREFIX_OP:
            gqa, draft, entries = PrefixLookup(request, namespace, records).coverage()
            request.reply(
                0,
                struct.pack("!III", gqa, draft, len(entries))
                + b"".join(struct.pack("!IB", end, draft_ok) for end, draft_ok in entries),
            )
        else:
            raise ValueError("unknown LMCache operation")


class SglangSnapshotModule(DiscoverableModule):
    module_name = "sglang_gpu_snapshots_v2"

    @classmethod
    def create(cls, build_ctx: ModuleBuildContext) -> SglangSnapshotModule:
        config = build_ctx.config_for(cls)
        if version("lmcache") != VERSION:
            raise RuntimeError(f"Requires LMCache {VERSION}")
        if not os.environ.get("LMCACHE_API_KEY"):
            raise RuntimeError("sglang LMCache requires the dedicated authenticated launcher")
        endpoint = config["socket"]
        namespace = config["namespace"]
        if not (Path(endpoint).is_absolute() and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", namespace)):
            raise ValueError("invalid LMCache endpoint or namespace")
        single_device = config.get("single_device", False)
        return cls(build_ctx.engine_context, endpoint, namespace, single_device=single_device)

    def __init__(
        self,
        context: MPCacheServerContext,
        endpoint: str,
        namespace: str,
        *,
        single_device: bool = False,
    ) -> None:
        records = Records(context.storage_manager, single_device=single_device)
        self.server = SocketServer(endpoint, namespace, records, records.device)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        devices = records.device.devices
        LOG.info(
            "sglang GPU LMCache at %s, %s %s, L1 capacity %d bytes",
            endpoint,
            "device" if len(devices) == 1 else "devices",
            ",".join(uuid.hex() for uuid in devices),
            records.l1.get_capacity_bytes(),
        )

    def report_status(self) -> dict[str, int]:
        return {"capacity_bytes": self.server.records.l1.get_capacity_bytes()}

    def close(self) -> None:
        self.server.close()
        self.thread.join()
