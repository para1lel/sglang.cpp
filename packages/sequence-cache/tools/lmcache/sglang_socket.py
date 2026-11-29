"""Serialize pathname changes for the Linux LMCache Unix socket."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import os
import socket
import socketserver
import stat
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator

LOCK_TIMEOUT_SECONDS = 2.0
PRIVATE_DIRECTORY_MODE = 0o700
PRIVATE_FILE_MODE = 0o600


@contextlib.contextmanager
def locked_directory(endpoint: str | Path) -> Generator[int, None, None]:
    parent_name, socket_name = os.path.split(endpoint)
    flags = os.O_RDONLY | os.O_DIRECTORY
    uid = os.geteuid()
    with contextlib.ExitStack() as handles:
        directory = os.open(parent_name, flags)
        handles.callback(os.close, directory)
        parent = os.fstat(directory)
        if parent.st_uid not in (0, uid) or (
            parent.st_mode & 0o022 and not parent.st_mode & stat.S_ISVTX
        ):
            raise PermissionError(f"Unsafe LMCache socket directory permissions: {endpoint}")

        name = f".sglang-lmcache-locks-{uid}"
        with contextlib.suppress(FileExistsError):
            os.mkdir(name, PRIVATE_DIRECTORY_MODE, dir_fd=directory)
        private = os.open(name, flags | os.O_NOFOLLOW, dir_fd=directory)
        handles.callback(os.close, private)
        info = os.fstat(private)
        if info.st_uid != uid or info.st_mode & 0o777 != PRIVATE_DIRECTORY_MODE:
            raise PermissionError(f"Unsafe LMCache lock directory: {name}")

        lock_name = socket_name + ".lock"
        lock = os.open(
            lock_name,
            os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK,
            PRIVATE_FILE_MODE,
            dir_fd=private,
        )
        handles.callback(os.close, lock)
        info = os.fstat(lock)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_uid != uid
            or stat.S_IMODE(info.st_mode) != PRIVATE_FILE_MODE
        ):
            raise PermissionError(f"Unsafe LMCache lock file: {lock_name}")
        deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as error:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        errno.ETIMEDOUT, "LMCache socket lock timed out", endpoint
                    ) from error
                time.sleep(min(0.02, remaining))
        yield directory


def remove_stale(
    directory: int, endpoint: str | Path, expected: tuple[int, int] | None = None
) -> None:
    """Remove only an owned inode that refused the Linux datagram liveness probe."""
    _, name = os.path.split(endpoint)
    try:
        node = os.open(name, os.O_PATH | os.O_NOFOLLOW, dir_fd=directory)
    except FileNotFoundError:
        return
    try:
        info = os.fstat(node)
        if (
            not stat.S_ISSOCK(info.st_mode)
            or info.st_uid != os.geteuid()
            or (expected is not None and (info.st_dev, info.st_ino) != expected)
        ):
            raise FileExistsError(f"LMCache endpoint is not the expected owned socket: {endpoint}")
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as probe:
            try:
                probe.connect(f"/proc/self/fd/{node}")
            except ConnectionRefusedError:
                pass
            except OSError as error:
                if error.errno != errno.EPROTOTYPE:
                    raise
                raise OSError(errno.EADDRINUSE, "LMCache socket is active", endpoint) from error
            else:
                raise OSError(errno.EADDRINUSE, "LMCache socket is active", endpoint)
        if not os.path.samestat(info, os.stat(name, dir_fd=directory, follow_symlinks=False)):
            raise FileExistsError(f"LMCache endpoint changed during recovery: {endpoint}")
        os.unlink(name, dir_fd=directory)
    finally:
        os.close(node)


class OwnedUnixStreamServer(socketserver.UnixStreamServer):
    def __init__(self, endpoint: str, handler: type[socketserver.BaseRequestHandler]) -> None:
        path = Path(endpoint)
        with locked_directory(endpoint) as directory:
            remove_stale(directory, endpoint)
            super().__init__(endpoint, handler)
            info = path.lstat()
            self.socket_identity = (info.st_dev, info.st_ino)
            try:
                path.chmod(PRIVATE_FILE_MODE, follow_symlinks=False)
            except BaseException:
                self.server_close()
                remove_stale(directory, endpoint, self.socket_identity)
                raise

    def close_endpoint(self) -> None:
        with contextlib.ExitStack() as handles:
            try:
                directory = handles.enter_context(locked_directory(self.server_address))
            finally:
                self.server_close()
            remove_stale(directory, self.server_address, self.socket_identity)


if __name__ == "__main__":
    path, identity = sys.argv[1:]
    device, inode = map(int, identity.split(":"))
    with locked_directory(path) as directory:
        remove_stale(directory, path, (device, inode))
