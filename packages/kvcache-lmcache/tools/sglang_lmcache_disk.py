from __future__ import annotations

import contextlib
import ctypes
import fcntl
import logging
import os
import select
import stat
import threading
from collections import Counter, OrderedDict
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING
from zlib import crc32

from lmcache.lmcache_fs import LMCacheFSClient
from lmcache.v1.distributed.key_codec import encode_fs_filename, encode_storage_key

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from lmcache.v1.distributed.api import ObjectKey

LOGGER = logging.getLogger(__name__)
_ALIGNMENT = 4096
_USE_ODIRECT = True
_DELETE_BATCH = 256


def _open_directory(path: str, resources: contextlib.ExitStack) -> int:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    resources.callback(os.close, fd)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    info = os.fstat(fd)
    permissions = info.st_mode & (stat.S_IRWXU | stat.S_IRWXG | stat.S_IRWXO)
    if info.st_uid != os.geteuid() or permissions != stat.S_IRWXU:
        raise ValueError("LMCache disk directory must be private and owned by the daemon")
    with os.scandir(fd) as entries:
        if next(entries, None) is not None:
            raise ValueError("LMCache disk directory must be empty")
    block_bytes = os.fstatvfs(fd).f_bsize
    if not block_bytes or _ALIGNMENT % block_bytes:
        raise ValueError("LMCache disk block size is incompatible with direct I/O")
    return fd


def _absent(path: Path) -> bool:
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return False


class DiskTier:
    def __init__(self, disk_dir: str, capacity_bytes: int, slot_bytes: int) -> None:
        if slot_bytes <= 0 or slot_bytes % _ALIGNMENT or capacity_bytes < slot_bytes:
            raise ValueError("Expected at least one aligned LMCache disk slot")
        self._capacity = capacity_bytes // slot_bytes
        self._slot_bytes = slot_bytes
        self._buffer_type = ctypes.c_ubyte * slot_bytes
        self._io = threading.Lock()
        self._lock = threading.Lock()
        self._entries: OrderedDict[ObjectKey, int] = OrderedDict()
        self._pins: Counter[ObjectKey] = Counter()
        self._busy: set[ObjectKey] = set()
        self._quarantine: set[ObjectKey] = set()
        self._removed: list[ObjectKey] = []
        self._spill_pages = 0
        self._spill_errors = 0
        self._read_pages = 0
        self._read_errors = 0
        self._evicted_pages = 0
        self._delete_errors = 0
        self._closed = False
        with contextlib.ExitStack() as setup:
            fd = _open_directory(disk_dir, setup)
            self._path = Path(f"/proc/self/fd/{fd}")
            self._client = LMCacheFSClient(str(self._path), num_workers=4, use_odirect=_USE_ODIRECT)
            setup.callback(self._client.close)
            self._poller = select.poll()
            self._poller.register(self._client.event_fd(), select.POLLIN)
            self._resources = setup.pop_all()

    def present(self, key: ObjectKey) -> bool | None:
        with self._lock:
            if self._closed or key in self._busy:
                return None
            return key in self._entries

    def pin(self, keys: list[ObjectKey]) -> bool | None:
        with self._lock:
            if self._closed or not self._busy.isdisjoint(keys):
                return None
            if not all(key in self._entries for key in keys):
                return False
            self._pins.update(keys)
            return True

    def unpin(self, keys: list[ObjectKey]) -> None:
        with self._lock:
            for key in keys:
                if not self._pins[key]:
                    raise RuntimeError("Unpaired LMCache disk release")
                self._pins[key] -= 1
                if not self._pins[key]:
                    del self._pins[key]

    def take_removed(self) -> list[ObjectKey]:
        with self._lock:
            removed, self._removed = self._removed, []
            return removed

    def stats(self) -> dict[str, str | int | bool]:
        with self._lock:
            return {
                "l2_adapter_count": int(not self._closed),
                "l2_backend": "fs_native",
                "l2_client": type(self._client).__name__,
                "l2_use_odirect": _USE_ODIRECT,
                "l2_capacity_bytes": self._capacity * self._slot_bytes,
                "l2_used_bytes": (len(self._entries) + len(self._quarantine)) * self._slot_bytes,
                "l2_entries": len(self._entries),
                "l2_quarantined_entries": len(self._quarantine),
                "spill_pages": self._spill_pages,
                "spill_errors": self._spill_errors,
                "disk_read_pages": self._read_pages,
                "disk_read_errors": self._read_errors,
                "disk_evicted_pages": self._evicted_pages,
                "disk_delete_errors": self._delete_errors,
            }

    def _buffers(self, keys: list[ObjectKey], addresses: list[int]) -> list[memoryview]:
        if len(keys) != len(addresses) or len(set(keys)) != len(keys):
            raise ValueError("Expected one LMCache disk slot per distinct key")
        if any(address <= 0 or address % _ALIGNMENT for address in addresses):
            raise ValueError("Unaligned LMCache disk buffer")
        return [memoryview(self._buffer_type.from_address(address)) for address in addresses]

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("LMCache disk client is closed")

    def _submit(
        self,
        submit: Callable[..., int],
        keys: list[ObjectKey],
        views: list[memoryview] | None = None,
    ) -> tuple[bool, list[bool] | None]:
        names = [encode_storage_key(key) for key in keys]
        completed = False
        try:
            ticket = submit(names) if views is None else submit(names, views)
            while True:
                if not self._poller.poll()[0][1] & select.POLLIN:
                    raise OSError("Lost LMCache disk completion descriptor")
                results = self._client.drain_completions()
                if results:
                    break
            if len(results) != 1 or results[0][0] != ticket:
                raise RuntimeError("Mismatched LMCache disk completion")
            _, ok, error, bits = results[0]
            completed = True
            if not ok:
                LOGGER.error("LMCache disk batch failed: %s", error)
            return ok, bits
        finally:
            if not completed:
                self._shutdown()

    def _remove_temporary(self, key: ObjectKey) -> bool:
        try:
            path = self._path / encode_fs_filename(key)
            path.with_suffix(".tmp").unlink(missing_ok=True)
        except OSError:
            return False
        return True

    def _delete_batch(self, keys: list[ObjectKey]) -> list[bool]:
        _, bits = self._submit(self._client.submit_batch_delete, keys)
        if bits is None or len(bits) != len(keys):
            return [False] * len(keys)
        return bits

    def _discard(self, keys: Iterable[ObjectKey], *, partial: bool = False) -> None:
        remaining = iter(keys)
        while batch := list(islice(remaining, _DELETE_BATCH)):
            deleted = self._delete_batch(batch)
            failed = {key for key, gone in zip(batch, deleted, strict=True) if not gone}
            if partial:
                failed.update(key for key in batch if not self._remove_temporary(key))
            with self._lock:
                self._quarantine.difference_update(batch)
                self._quarantine.update(failed)
                self._delete_errors += len(failed)

    def _reclaim(self) -> None:
        with self._lock:
            retry = list(self._quarantine)
        self._discard(retry, partial=True)

    def _evict(self, incoming: int) -> bool:
        with self._lock:
            count = len(self._entries) + len(self._quarantine) + incoming - self._capacity
            if count <= 0:
                return True
            candidates = (key for key in self._entries if key not in self._pins)
            victims = list(islice(candidates, count))
            if len(victims) < count:
                return False
            self._busy.update(victims)
        deleted = self._delete_batch(victims)
        with self._lock:
            for key, gone in zip(victims, deleted, strict=True):
                if gone:
                    del self._entries[key]
                    self._removed.append(key)
                    self._evicted_pages += 1
                else:
                    self._delete_errors += 1
            self._busy.difference_update(victims)
        return all(deleted)

    def _fresh(self, keys: list[ObjectKey]) -> bool:
        with self._lock:
            if not self._quarantine.isdisjoint(keys):
                return False
        for key in keys:
            path = self._path / encode_fs_filename(key)
            if not _absent(path) or not _absent(path.with_suffix(".tmp")):
                return False
        return True

    def store(self, keys: list[ObjectKey], addresses: list[int]) -> bool:
        if not keys:
            return True
        with self._io:
            self._check_open()
            views = self._buffers(keys, addresses)
            with self._lock:
                if len(keys) > self._capacity:
                    return False
                if any(key in self._entries or self._pins[key] for key in keys):
                    return False
                self._busy.update(keys)
                reclaim = bool(self._quarantine)
            try:
                if reclaim:
                    self._reclaim()
                if not self._fresh(keys):
                    with self._lock:
                        self._spill_errors += 1
                    return False
                if not self._evict(len(keys)):
                    return False
                checksums = [crc32(view) for view in views]
                ok, _ = self._submit(self._client.submit_batch_set, keys, views)
                if not ok:
                    self._discard(keys, partial=True)
                with self._lock:
                    if ok:
                        self._entries.update(zip(keys, checksums, strict=True))
                        self._spill_pages += len(keys)
                    else:
                        self._spill_errors += 1
                return ok
            finally:
                with self._lock:
                    self._busy.difference_update(keys)

    def _readable(self, key: ObjectKey) -> bool:
        try:
            info = (self._path / encode_fs_filename(key)).lstat()
        except OSError:
            return False
        return (
            stat.S_ISREG(info.st_mode)
            and info.st_uid == os.geteuid()
            and info.st_nlink == 1
            and info.st_size == self._slot_bytes
        )

    def _read_files(self, keys: list[ObjectKey], views: list[memoryview]) -> list[bool]:
        positions = [i for i, key in enumerate(keys) if self._readable(key)]
        valid = [False] * len(keys)
        if positions:
            ok, bits = self._submit(
                self._client.submit_batch_get,
                [keys[i] for i in positions],
                [views[i] for i in positions],
            )
            if ok and bits is not None and len(bits) == len(positions):
                for i, hit in zip(positions, bits, strict=True):
                    valid[i] = hit
        return valid

    def read(self, keys: list[ObjectKey], addresses: list[int]) -> list[bool]:
        if len(set(addresses)) != len(addresses):
            raise ValueError("LMCache disk read destinations must be distinct")
        with self._io:
            self._check_open()
            views = self._buffers(keys, addresses)
            with self._lock:
                if not all(self._pins[key] for key in keys):
                    raise RuntimeError("Unpinned LMCache disk read")
                checksums = [self._entries.get(key) for key in keys]
            hits = self._read_files(keys, views)
            valid = [
                hit and crc32(view) == expected
                for hit, view, expected in zip(hits, views, checksums, strict=True)
            ]
            corrupt = []
            with self._lock:
                for key, success in zip(keys, valid, strict=True):
                    if success:
                        self._entries.move_to_end(key)
                        self._read_pages += 1
                    else:
                        self._read_errors += 1
                        if key in self._entries:
                            del self._entries[key]
                            self._removed.append(key)
                            corrupt.append(key)
            self._discard(corrupt)
            return valid

    def delete(self, keys: list[ObjectKey]) -> None:
        with self._io:
            self._check_open()
            with self._lock:
                if any(self._pins[key] for key in keys):
                    raise RuntimeError("Cannot roll back pinned LMCache disk pages")
                for key in keys:
                    del self._entries[key]
                self._spill_pages -= len(keys)
                self._spill_errors += 1
            self._discard(keys)

    def clear(self) -> None:
        with self._io:
            self._check_open()
            with self._lock:
                if self._pins:
                    raise RuntimeError("Cannot clear pinned LMCache disk pages")
                old, self._entries = self._entries, OrderedDict()
                self._removed.clear()
            self._reclaim()
            self._discard(old)

    def _shutdown(self) -> None:
        with self._lock:
            self._closed = True
        self._resources.close()

    def close(self) -> None:
        with self._io:
            self._shutdown()
