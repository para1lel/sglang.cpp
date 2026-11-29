import os
import socket
import struct
from pathlib import Path

VERSION = "0.5.8"
WIRE_VERSION = VERSION + "+native-v5"
MAGIC = b"SLC3"
FRAME = struct.Struct("!4sIQ")
PEER_CREDENTIALS = struct.Struct("3i")
READY = 1
PEER_START_TICKS_INDEX = 19


def ready(path: Path, pid: int, namespace: str = "sglang") -> dict[str, str | int]:
    expected = WIRE_VERSION.encode("ascii")
    before = path.lstat()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(1)
        connection.connect(str(path))
        peer, uid, _ = PEER_CREDENTIALS.unpack(
            connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, PEER_CREDENTIALS.size)
        )
        if uid != os.geteuid() or peer != pid:
            raise ValueError("LMCache Unix socket peer differs from the launched daemon")
        encoded = namespace.encode("ascii")
        body = struct.pack("!H", len(encoded)) + encoded
        connection.sendall(FRAME.pack(MAGIC, READY, len(body)) + body)
        with connection.makefile("rb") as reply:
            header = reply.read(FRAME.size)
            if len(header) != FRAME.size:
                raise ValueError("Incomplete LMCache readiness header")
            if FRAME.unpack(header) != (MAGIC, 0, len(expected)):
                raise ValueError("Unexpected LMCache readiness response")
            payload = reply.read(len(expected))
            if payload != expected or reply.read(1):
                raise ValueError("Unexpected LMCache readiness response")
    if not os.path.samestat(before, path.lstat()):
        raise ValueError("LMCache readiness endpoint was replaced")
    stat = (Path("/proc") / str(peer) / "stat").read_text(encoding="utf-8").rsplit(")", 1)[1]
    return {
        "socket": str(path),
        "version": VERSION,
        "namespace": namespace,
        "group_pid": pid,
        "peer_pid": peer,
        "peer_uid": uid,
        "peer_start_ticks": int(stat.split()[PEER_START_TICKS_INDEX]),
        "frame": (header + payload).hex(),
        "wire": MAGIC.decode("ascii"),
        "ready_version": WIRE_VERSION,
        "socket_id": f"{before.st_dev}:{before.st_ino}",
    }
