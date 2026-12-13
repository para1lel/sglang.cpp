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
    from collections.abc import Callable, Generator

    from lmcache.v1.distributed.api import ObjectKey

LOGGER = logging.getLogger(__name__)
_ALIGNMENT = 4096
_USE_ODIRECT = True
_DELETE_BATCH = 256
_MAX_DISK_SLOTS = 262144
_COMPLETION_TIMEOUT_MS = 30000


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


class _DiskLane:
    def __init__(
        self,
        path: Path,
        workers: int,
        resources: contextlib.ExitStack,
        on_fatal: Callable[[], None],
        *,
        read_workers: int = 0,
    ) -> None:
        self.lock = threading.Lock()
        self._on_fatal = on_fatal
        self.client = LMCacheFSClient(
            str(path), num_workers=workers, use_odirect=_USE_ODIRECT, num_read_workers=read_workers
        )
        resources.callback(self.client.close)
        self._poller = select.poll()
        self._poller.register(self.client.event_fd(), select.POLLIN)

    def submit(
        self,
        submit: Callable[..., int],
        keys: list[ObjectKey],
        views: list[memoryview] | None = None,
    ) -> tuple[bool, list[bool] | None]:
        names = [encode_storage_key(key) for key in keys]
        completed = False
        try:
            ticket = submit(names) if views is None else submit(names, views)
            events = self._poller.poll(_COMPLETION_TIMEOUT_MS)
            if not events:
                raise TimeoutError("Missing LMCache disk completion")
            if events[0][1] != select.POLLIN:
                raise OSError("Lost LMCache disk completion descriptor")
            results = self.client.drain_completions()
            if len(results) != 1 or results[0][0] != ticket:
                raise RuntimeError("Mismatched LMCache disk completion")
            _, ok, error, bits = results[0]
            completed = True
            if not ok:
                LOGGER.error("LMCache disk batch failed: %s", error)
            return ok, bits
        finally:
            if not completed:
                self._on_fatal()


class DiskTier:
    def __init__(
        self,
        disk_dir: str,
        capacity_bytes: int,
        slot_bytes: int,
        *,
        on_fatal: Callable[[], None] | None = None,
    ) -> None:
        if slot_bytes <= 0 or slot_bytes % _ALIGNMENT or capacity_bytes < slot_bytes:
            raise ValueError("Expected at least one aligned LMCache disk slot")
        self._capacity = capacity_bytes // slot_bytes
        if self._capacity > _MAX_DISK_SLOTS:
            raise ValueError("LMCache disk capacity exceeds the flat directory limit")
        self._slot_bytes = slot_bytes
        self._buffer_type = ctypes.c_ubyte * slot_bytes
        self._on_fatal = on_fatal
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
        self._clearing = False
        with contextlib.ExitStack() as setup:
            fd = _open_directory(disk_dir, setup)
            self._path = Path(f"/proc/self/fd/{fd}")
            self._writer = _DiskLane(self._path, 4, setup, self._fail)
            self._reader = _DiskLane(self._path, 1, setup, self._fail, read_workers=4)
            self._resources = setup.pop_all()

    def present(self, key: ObjectKey) -> bool | None:
        with self._lock:
            if self._closed or self._clearing or key in self._busy:
                return None
            return key in self._entries

    def pin(self, keys: list[ObjectKey]) -> bool | None:
        with self._lock:
            if self._closed or self._clearing:
                return None
            for key in keys:
                if key in self._busy:
                    return None
                if key not in self._entries:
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
                "l2_client": type(self._writer.client).__name__,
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

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def _fail(self) -> None:
        with self._lock:
            self._closed = True
            notify, self._on_fatal = self._on_fatal, None
        if notify is not None:
            notify()

    @contextlib.contextmanager
    def _operation(self, lane: _DiskLane) -> Generator[None, None, None]:
        try:
            with lane.lock:
                if self.closed:
                    raise RuntimeError("LMCache disk client is closed")
                yield
        finally:
            if self.closed:
                self.close()

    def _remove_temporary(self, key: ObjectKey) -> bool:
        try:
            path = self._path / encode_fs_filename(key)
            path.with_suffix(".tmp").unlink(missing_ok=True)
        except OSError:
            return False
        return True

    @staticmethod
    def _delete_batch(lane: _DiskLane, keys: list[ObjectKey]) -> tuple[bool, list[bool]]:
        ok, bits = lane.submit(lane.client.submit_batch_delete, keys)
        if bits is None or len(bits) != len(keys):
            return False, [False] * len(keys)
        return ok, bits

    def _discard(self, lane: _DiskLane, keys: list[ObjectKey], *, partial: bool = False) -> bool:
        ok, deleted = self._delete_batch(lane, keys)
        failed = {key for key, gone in zip(keys, deleted, strict=True) if not gone}
        if partial:
            failed.update(key for key in keys if not self._remove_temporary(key))
        with self._lock:
            self._quarantine.difference_update(keys)
            self._quarantine.update(failed)
            self._delete_errors += len(failed)
        return ok and not failed

    def _reclaim(self) -> None:
        with self._lock:
            retry = [key for key in self._quarantine if key not in self._pins]
        remaining = iter(retry)
        while batch := list(islice(remaining, _DELETE_BATCH)):
            self._discard(self._writer, batch, partial=True)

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
        return self._delete_entries(victims, evicting=True)

    def _delete_entries(self, keys: list[ObjectKey], *, evicting: bool) -> bool:
        ok, deleted = self._delete_batch(self._writer, keys)
        with self._lock:
            for key, gone in zip(keys, deleted, strict=True):
                if gone:
                    del self._entries[key]
                    self._removed.append(key)
                    if evicting:
                        self._evicted_pages += 1
                else:
                    self._delete_errors += 1
            if evicting:
                self._busy.difference_update(keys)
        return ok and all(deleted)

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
        with self._operation(self._writer):
            if not keys:
                return True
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
                ok, _ = self._writer.submit(self._writer.client.submit_batch_set, keys, views)
                if not ok:
                    self._discard(self._writer, keys, partial=True)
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
            ok, bits = self._reader.submit(
                self._reader.client.submit_batch_get,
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
        with self._operation(self._reader):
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
            prefix = len(keys)
            with self._lock:
                for i, (key, success) in enumerate(zip(keys, valid, strict=True)):
                    if success:
                        self._read_pages += 1
                    else:
                        prefix = min(prefix, i)
                        self._read_errors += 1
                        if key in self._entries:
                            del self._entries[key]
                            self._quarantine.add(key)
                            self._removed.append(key)
                            corrupt.append(key)
                for i in reversed(range(prefix)):
                    self._entries.move_to_end(keys[i])
            if corrupt:
                self._discard(self._reader, corrupt)
            return valid

    def delete(self, keys: list[ObjectKey]) -> None:
        with self._operation(self._writer):
            if not keys:
                return
            with self._lock:
                if any(self._pins[key] for key in keys):
                    raise RuntimeError("Cannot roll back pinned LMCache disk pages")
                for key in keys:
                    del self._entries[key]
                self._quarantine.update(keys)
                self._spill_pages -= len(keys)
                self._spill_errors += 1
            self._discard(self._writer, keys)

    def clear(self, progress: Callable[[int, int], None] | None = None) -> None:
        with self._operation(self._writer):
            with self._lock:
                if self._pins:
                    raise RuntimeError("Cannot clear pinned LMCache disk pages")
                retry = list(self._quarantine)
                total = len(retry) + len(self._entries)
                self._clearing = True
            try:
                done = 0
                while done < total:
                    if done < len(retry):
                        batch = retry[done : done + _DELETE_BATCH]
                        success = self._discard(self._writer, batch, partial=True)
                    else:
                        with self._lock:
                            batch = list(islice(self._entries, _DELETE_BATCH))
                        success = self._delete_entries(batch, evicting=False)
                    if not success:
                        raise OSError("Cannot clear LMCache disk pages")
                    done += len(batch)
                    if progress is not None:
                        progress(done, total)
            finally:
                with self._lock:
                    self._clearing = False

    def close(self) -> None:
        with self._lock:
            self._closed = True
        with self._reader.lock, self._writer.lock:
            self._resources.close()
