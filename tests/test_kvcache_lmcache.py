from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import re
import select
import signal
import stat
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from kvcache_probe import PROBE_C

if TYPE_CHECKING:
    import subprocess
    from collections.abc import Generator, Sequence
    from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
CORE_INC = ROOT / "core/include"
PKG_DIR = ROOT / "packages/kvcache-lmcache"
BRIDGE_SCRIPT = PKG_DIR / "tools/sglang_lmcache_v059.py"
DISK_SCRIPT = BRIDGE_SCRIPT.with_name("sglang_lmcache_disk.py")
DEFAULT_DISK_ROOT = Path("/data0/shared/dongwu.chen/tmp")
DEFAULT_PIXI = Path("/data1/shared/dongwu.chen/.pixi/envs/default/bin")
DEFAULT_LMCACHE_PYTHON = Path("/data1/shared/dongwu.chen/environments/lmcache-0.5.9/bin/python")
SESSION_ROOT = Path("/") / "tmp"
SHM_DIR = Path("/") / "dev" / "shm"

PAGE_BYTES = 227840
ALIGN_BYTES = 4096
SLOT_BYTES = (PAGE_BYTES + ALIGN_BYTES - 1) // ALIGN_BYTES * ALIGN_BYTES
GIB = 1 << 30
MAX_DISK_SLOTS = 262144
SMALL_CAP = 10 * SLOT_BYTES
SMALL_DISK_CAP = 2 * SLOT_BYTES
HIGH_PAGES = 8
LOW_PAGES = 7
SMALL_DRAM_ARGS = ("--lmcache-dram-gb", str((SMALL_CAP + ALIGN_BYTES - 1) / GIB))
SMALL_DISK_ARGS = ("--lmcache-disk-gb", str((SMALL_DISK_CAP + SLOT_BYTES - 1) / GIB))
SMALL_ARGS = (*SMALL_DRAM_ARGS, *SMALL_DISK_ARGS)
HIGH_WATERMARK = 0.8
LOW_WATERMARK = 0.7
SESSION_DIR_MODE = 0o700
PRIVATE_MODE = 0o600
DEAD_POLL_TIMEOUT_S = 8.0
COMMAND_TIMEOUT_S = 45
KVCACHE_STATUS_OK = 0
KVCACHE_STATUS_ERROR = 1
KVCACHE_STATUS_INVALID = 2
KVCACHE_STATUS_DISABLED = 3
KVCACHE_STATUS_BUSY = 4
KVCACHE_STATUS_TIMEOUT = 5
KVCACHE_STATUS_NOT_FOUND = 6
EXPECTED_CLEAR_SALT_GEN = 1


def _load_tool_process() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "sglang_tool_process_kvcache", ROOT / ".agents/checks/tool_process.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TOOL_PROCESS = _load_tool_process()


def _tool(name: str) -> str:
    candidate = DEFAULT_PIXI / name
    return str(candidate) if candidate.is_file() else name


def _run(
    cmd: Sequence[str | Path],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
    timeout: int = 90,
) -> subprocess.CompletedProcess[str]:
    result: subprocess.CompletedProcess[str] = TOOL_PROCESS.run_executable(
        [str(part) for part in cmd],
        cwd=cwd or ROOT,
        env=env,
        stdin=TOOL_PROCESS.subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=check,
        timeout=timeout,
    )
    return result


def _find_kvcache_so() -> Path | None:
    direct = os.environ.get("SGLANG_KVCACHE_LMCACHE_SO")
    if direct:
        path = Path(direct)
        assert path.is_file(), f"SGLANG_KVCACHE_LMCACHE_SO not found: {path}"
        return path
    roots: list[Path] = []
    for env_key in ("SGLANG_DEEPSEEK_BUILD_DIR", "SGLANG_BUILD_DIR"):
        val = os.environ.get(env_key)
        if val:
            roots.append(Path(val))
    for rel in (
        "build/deepseek-p4",
        "build/deepseek",
        "artifacts/test-verify/build-kvcache",
        "artifacts/build-kvcache-xmake",
    ):
        cand = ROOT / rel
        if cand.is_dir():
            roots.append(cand)
    for root in roots:
        matches = sorted(
            p
            for p in root.rglob("libsglang-kvcache-lmcache.so.1.0.0")
            if p.is_file() and ".objs" not in p.parts and ".deps" not in p.parts
        )
        if matches:
            return matches[0]
    return None


def _require_kvcache_so() -> Path:
    so = _find_kvcache_so()
    if so is None:
        pytest.skip("No built libsglang-kvcache-lmcache.so.1.0.0 found")
    return so.resolve()


def _pid_alive(pid: int) -> bool:
    if pid <= 1:
        return False
    proc_stat = Path(f"/proc/{pid}/stat")
    if proc_stat.is_file():
        try:
            text = proc_stat.read_text(encoding="utf-8", errors="ignore")
            rparen = text.rfind(")")
            if rparen != -1:
                fields = text[rparen + 2 :].split()
                if fields and fields[0] == "Z":
                    return False
        except OSError:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_pid_dead(pid: int, timeout_s: float = DEAD_POLL_TIMEOUT_S) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


@pytest.fixture
def disk_args() -> Generator[tuple[str, ...], None, None]:
    parent = DEFAULT_DISK_ROOT if DEFAULT_DISK_ROOT.is_dir() else None
    with tempfile.TemporaryDirectory(prefix="sglang-kv-test-", dir=parent) as temp:
        root = Path(temp) / "cache"
        yield "--lmcache-disk-dir", str(root)
        assert not list(root.glob("*"))


@pytest.fixture
def cache_args(disk_args: tuple[str, ...]) -> tuple[str, ...]:
    return (*disk_args, *SMALL_ARGS)


@pytest.fixture(scope="module")
def kvcache_probe_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    build_dir = tmp_path_factory.mktemp("kvcache_lmcache_probe")
    src = build_dir / "probe_kvcache.c"
    exe = build_dir / "probe_kvcache"
    src.write_text(PROBE_C, encoding="utf-8")
    _run(
        [
            _tool("gcc"),
            "-std=c11",
            "-O1",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{CORE_INC}",
            "-o",
            exe,
            src,
            "-ldl",
            "-lpthread",
        ]
    )
    return exe


def test_kvcache_abi_manifest_and_bridge_invariants(tmp_path: Path) -> None:
    kv_header = CORE_INC / "sglang/abi/kvcache.h"
    assert kv_header.is_file()
    _run(
        [
            _tool("gcc"),
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            f"-I{CORE_INC}",
            "-x",
            "c",
            "-fsyntax-only",
            kv_header,
        ]
    )
    header_text = kv_header.read_text(encoding="utf-8")
    assert '"sglang.kvcache.external"' in header_text
    assert '"1.0.0"' in header_text
    assert "SGLANG_KVCACHE_KEY_BYTES UINT32_C(32)" in header_text

    pkg_xmake = (PKG_DIR / "xmake.lua").read_text(encoding="utf-8")
    assert 'target("sglang-kvcache-lmcache")' in pkg_xmake
    assert 'add_rules("sglang.plugin.v2")' in pkg_xmake
    assert "sglang_lmcache_v059.py" in pkg_xmake

    root_xmake = (ROOT / "xmake.lua").read_text(encoding="utf-8")
    deepseek_branch = re.search(r"elseif deepseek then(.*?)else", root_xmake, re.DOTALL)
    assert deepseek_branch is not None
    assert '"kvcache-lmcache"' in deepseek_branch.group(1)
    qwen_branch = re.search(r"if qwen then(.*?)elseif deepseek then", root_xmake, re.DOTALL)
    assert qwen_branch is not None
    assert '"kvcache-lmcache"' not in qwen_branch.group(1)

    bridge_text = BRIDGE_SCRIPT.read_text(encoding="utf-8")
    assert "class SglangKvBridgeModule(DiscoverableModule):" in bridge_text
    assert "SO_PEERCRED" in bridge_text

    if DEFAULT_LMCACHE_PYTHON.is_file():
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONPATH"] = str(BRIDGE_SCRIPT.parent)
        check_py = tmp_path / "import_bridge.py"
        check_py.write_text(
            "import lmcache, sglang_lmcache_v059\n"
            "assert lmcache.__version__ == '0.5.9'\n"
            "assert sglang_lmcache_v059.SglangKvBridgeModule.module_name == 'sglang_kv_bridge'\n",
            encoding="utf-8",
        )
        _run([DEFAULT_LMCACHE_PYTHON, check_py], env=env)


class _Probe:
    def __init__(self, proc: subprocess.Popen[bytes], plugin_dir: Path) -> None:
        self.proc = proc
        self.plugin_dir = plugin_dir

    def call(self, op: str, *seeds: int, timeout: float = COMMAND_TIMEOUT_S) -> dict[str, Any]:
        assert self.proc.stdin is not None
        assert self.proc.stdout is not None
        command = " ".join([op, str(len(seeds)), *map(str, seeds)])
        self.proc.stdin.write(f"{command}\n".encode("ascii"))
        self.proc.stdin.flush()
        deadline = time.monotonic() + timeout
        line = bytearray()
        while not line.endswith(b"\n"):
            left = max(0.0, deadline - time.monotonic())
            assert select.select([self.proc.stdout], [], [], left)[0], f"Timed out in {op}"
            chunk = os.read(self.proc.stdout.fileno(), 4096)
            assert chunk, f"Probe exited during {op}"
            line.extend(chunk)
        result: dict[str, Any] = json.loads(line)
        return result

    def signal_daemon(self, pid: int, sig: signal.Signals) -> None:
        assert self.call("signal", pid, int(sig))["status"] == 0

    def wait_daemon_exit(self, pid: int) -> None:
        assert self.call("wait_exit", pid, timeout=DEAD_POLL_TIMEOUT_S)["pid"] == pid

    def store(
        self,
        *seeds: int,
        op: str = "store",
        completed: int | None = None,
        status: int = KVCACHE_STATUS_OK,
    ) -> None:
        results = self.call(op, *seeds)["results"]
        expected = len(seeds) if completed is None else completed
        counts = [1, 1] if op == "pair" else [expected]
        assert [result["completed"] for result in results] == counts, results
        for result in results:
            assert result["submit"] == KVCACHE_STATUS_OK
            assert result["status"] == status
            assert result["callbacks"] == 1
            assert result["inline"] == 0
            assert result["waits"] == int(op != "store")

    def load(self, *seeds: int, hits: int | None = None, asynchronous: bool = False) -> None:
        count = len(seeds) if hits is None else hits
        op = "async" if asynchronous else "load"
        result = self.call(op, *seeds)["results"][0]
        status = KVCACHE_STATUS_OK if count else KVCACHE_STATUS_NOT_FOUND
        assert result["submit"] == (KVCACHE_STATUS_OK if asynchronous else status)
        assert result["status"] == status
        assert result["completed"] == count
        assert result["callbacks"] == int(asynchronous)
        assert result["inline"] == 0
        assert result["exact"] == 1


@contextlib.contextmanager
def _probe(binary: Path, *args: str, activate: bool = True) -> Generator[_Probe, None, None]:
    so = _require_kvcache_so()
    if "--lmcache-disable" not in args and (activate or "--lmcache-python" not in args):
        if not DEFAULT_LMCACHE_PYTHON.is_file():
            pytest.skip(f"LMCache Python venv missing: {DEFAULT_LMCACHE_PYTHON}")
        for script in (BRIDGE_SCRIPT, DISK_SCRIPT):
            assert so.with_name(script.name).read_bytes() == script.read_bytes()
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    with TOOL_PROCESS.start_executable(
        [str(binary), str(so), *args],
        cwd=binary.parent,
        start_new_session=True,
        stdin=TOOL_PROCESS.subprocess.PIPE,
        stdout=TOOL_PROCESS.subprocess.PIPE,
        env=env,
    ) as proc:
        probe = _Probe(proc, so.parent)
        try:
            if activate:
                assert probe.call("activate")["status"] == KVCACHE_STATUS_OK
            yield probe
        finally:
            if proc.poll() is None:
                assert proc.stdin is not None
                proc.stdin.close()
                try:
                    assert proc.wait(timeout=30) == 0
                finally:
                    if proc.poll() is None:
                        proc.kill()


def _assert_empty(pid: int) -> None:
    assert not list(SESSION_ROOT.glob(f"sglang-lmcache-{pid}-*"))
    assert not list(SHM_DIR.glob(f"lmcache_l1_pool_sglang_lmcache_{pid}_*"))


def _assert_disk(data: dict[str, Any], pages: int, limit: int | None) -> None:
    stats = data["stats"]
    capacity = min(stats["startup_disk_available_bytes"] // 2, MAX_DISK_SLOTS * SLOT_BYTES)
    if limit is not None:
        capacity = min(capacity, limit)
    capacity -= capacity % SLOT_BYTES
    assert capacity >= SLOT_BYTES
    assert data["disk"] == capacity
    assert stats["disk_capacity_bytes"] == capacity
    daemon = stats["daemon"]
    assert daemon["l2_backend"] == "fs_native"
    assert daemon["l2_use_odirect"] is True
    assert daemon["l2_adapter_count"] == 1
    assert daemon["l2_used_bytes"] == pages * SLOT_BYTES
    assert daemon["l2_capacity_bytes"] == capacity
    assert daemon["l2_entries"] == pages
    assert daemon["high_watermark"] == HIGH_WATERMARK
    assert daemon["low_watermark"] == LOW_WATERMARK
    assert daemon["pending_spills"] == 0
    files = list(Path(stats["disk_dir"]).iterdir())
    assert len(files) == pages
    for file in files:
        assert file.suffix == ".data"
        assert file.stat().st_size == SLOT_BYTES


def _assert_pool(
    data: dict[str, Any],
    pages: int,
    limit: int | None = SMALL_CAP,
    *,
    disk_pages: int = 0,
    disk_limit: int | None = SMALL_DISK_CAP,
) -> int:
    assert data["enabled"] == 1
    assert data["plugin_ready"] == 1
    assert data["api_ready"] == 1
    assert data["info_ready"] == 1
    assert data["page_bytes"] == PAGE_BYTES
    stats = data["stats"]
    assert stats["storage"] == "dram_disk"
    _assert_disk(data, disk_pages, disk_limit)
    memory = stats["startup_mem_available_bytes"]
    shm = stats["startup_shm_available_bytes"]
    capacity = min(memory // 2, shm - min(GIB, shm // 20))
    if limit is not None:
        capacity = min(capacity, limit)
    capacity -= capacity % ALIGN_BYTES
    assert capacity >= SLOT_BYTES
    assert stats["dram_capacity_bytes"] == capacity
    assert stats["staging_capacity_bytes"] == capacity
    assert data["staging"] == capacity
    assert stats["directory_entries"] <= (capacity + data["disk"]) // SLOT_BYTES
    assert stats["queue_depth"] == 0
    assert stats["active_tasks"] == 0
    daemon = stats["daemon"]
    assert daemon["healthy"]
    assert daemon["l1_backend"] == "dram"
    assert daemon["l1_entries"] == pages
    assert daemon["l1_total_bytes"] == capacity
    assert daemon["l1_used_bytes"] == pages * SLOT_BYTES
    assert daemon["pending_stores"] == 0
    assert daemon["pending_loads"] == 0
    return capacity


def _assert_disk_session(owner: int, data: Path) -> None:
    assert data.is_absolute()
    assert data.name == "data"
    assert re.fullmatch(rf"sglang-lmcache-{owner}-[a-f0-9]{{12}}", data.parent.name)
    assert {p.name for p in data.parent.iterdir()} == {"pid.lock", "data"}
    assert stat.S_IMODE((data.parent / "pid.lock").stat().st_mode) == PRIVATE_MODE
    for directory in (data.parent, data):
        info = directory.stat()
        assert info.st_uid == os.getuid()
        assert stat.S_IMODE(info.st_mode) == SESSION_DIR_MODE


def _assert_live(probe: _Probe, stats: dict[str, Any], control: Path | None = None) -> Path:
    owner = probe.proc.pid
    pid = stats["daemon_pid"]
    assert pid > 1
    assert _pid_alive(pid)
    session = Path(stats["session_dir"])
    assert session.parent == SESSION_ROOT
    assert re.fullmatch(rf"sglang-lmcache-{owner}-[a-f0-9]{{12}}", session.name)
    assert stat.S_IMODE(session.stat().st_mode) == SESSION_DIR_MODE
    assert session.stat().st_uid == os.getuid()
    files = {"lmcache.log", "pid.lock"}
    if control is None:
        files.add("ctrl.sock")
    assert {p.name for p in session.iterdir()} == files
    sock = control or session / "ctrl.sock"
    socket_info = sock.lstat()
    assert stat.S_ISSOCK(socket_info.st_mode)
    assert socket_info.st_uid == os.geteuid()
    assert stat.S_IMODE(socket_info.st_mode) == PRIVATE_MODE
    name = "lmcache_l1_pool_" + session.name.replace("-", "_")
    assert stats["shm_name"] == name
    pool = SHM_DIR / name
    info = pool.stat()
    assert info.st_size == stats["dram_capacity_bytes"]
    assert info.st_uid == os.getuid()
    assert stat.S_IMODE(info.st_mode) == PRIVATE_MODE
    assert list(SHM_DIR.glob(f"lmcache_l1_pool_sglang_lmcache_{owner}_*")) == [pool]
    for process in (pid, owner):
        maps = Path(f"/proc/{process}/maps").read_text(encoding="utf-8")
        shared = [line.split() for line in maps.splitlines() if line.endswith(f" {pool}")]
        assert any(row[1] == "rw-s" and int(row[4]) == info.st_ino for row in shared)
    process_dir = Path(f"/proc/{pid}")
    argv = (process_dir / "cmdline").read_text(encoding="utf-8").split("\0")
    assert argv[0] == str(DEFAULT_LMCACHE_PYTHON)
    assert "lmcache.v1.multiprocess.server" in argv
    assert argv[argv.index("--eviction-policy") + 1] == "noop"
    assert int(float(argv[argv.index("--l1-size-gb") + 1]) * GIB) == info.st_size
    assert not any(arg.startswith("--l2-adapter") for arg in argv)
    assert all("skip_l1" not in arg for arg in argv)
    module = json.loads(argv[argv.index("--server-module") + 1])
    assert module["module_path"] == BRIDGE_SCRIPT.stem
    assert module["config"]["socket_path"] == str(sock)
    assert module["config"]["disk_dir"] == stats["disk_dir"]
    assert module["config"]["disk_capacity_bytes"] == stats["disk_capacity_bytes"]
    _assert_disk_session(owner, Path(stats["disk_dir"]))
    env = (process_dir / "environ").read_bytes().split(b"\0")
    assert b"CUDA_VISIBLE_DEVICES=" in env
    assert os.fsencode(f"PYTHONPATH={probe.plugin_dir}") in env
    return pool


@pytest.mark.parametrize(
    "args",
    [
        ("--lmcache-disk-dir",),
        ("--lmcache-disk-dir=",),
        ("--lmcache-disk-gb",),
        ("--lmcache-disk-gb=-1",),
        ("--lmcache-disk-gb", "0"),
        ("--lmcache-disk-gb=nan",),
        ("--lmcache-disk-gb=inf",),
        ("--lmcache-disk-gb=0.5GiB",),
        (f"--lmcache-disk-gb={(SLOT_BYTES - 1) / GIB}",),
        ("--lmcache-staging-gb", "1"),
        ("--lmcache-dram-gb",),
        ("--lmcache-dram-gb=-1",),
        ("--lmcache-dram-gb", "0"),
        ("--lmcache-dram-gb=nan",),
        ("--lmcache-dram-gb=inf",),
        ("--lmcache-dram-gb=0.5GiB",),
        (f"--lmcache-dram-gb={(SLOT_BYTES - 1) / GIB}",),
    ],
)
def test_reject_invalid_options(kvcache_probe_binary: Path, args: tuple[str, ...]) -> None:
    proc = _run([kvcache_probe_binary, _require_kvcache_so(), *args], check=False)
    assert proc.returncode == KVCACHE_STATUS_INVALID
    assert args[0].split("=")[0] in proc.stderr


def test_lmcache_disable_starts_cleanly_without_spawning(
    kvcache_probe_binary: Path, disk_args: tuple[str, ...]
) -> None:
    with _probe(
        kvcache_probe_binary, *disk_args, "--lmcache-disable", "--lmcache-python", "missing"
    ) as p:
        data = p.call("snapshot")
        assert data["plugin_ready"] == 1
        assert data["api_ready"] == 0
        assert data["enabled"] == 0
        assert data["info_ready"] == 0
        assert data["disk"] == 0
        assert data["staging"] == 0
        assert data["stats"]["daemon_pid"] == -1
        assert data["stats"]["session_dir"] == ""
        assert data["stats"]["shm_name"] == ""
        assert not Path(disk_args[1]).exists()
        for op in ("store", "load", "async"):
            result = p.call(op, 1)["results"][0]
            assert result["submit"] == KVCACHE_STATUS_DISABLED
            assert result["callbacks"] == 0
        assert p.call("hint", 1)["matched"] == 0
        assert p.call("clear")["status"] == KVCACHE_STATUS_OK
        _assert_empty(p.proc.pid)


def test_failed_daemon_activation_releases_session(
    kvcache_probe_binary: Path, cache_args: tuple[str, ...]
) -> None:
    with _probe(
        kvcache_probe_binary, *cache_args, "--lmcache-python", "/bin/false", activate=False
    ) as p:
        assert p.call("activate")["status"] != KVCACHE_STATUS_OK
        assert p.call("snapshot")["api_ready"] == 0
        _assert_empty(p.proc.pid)


@pytest.mark.parametrize("args", [(), ("--lmcache-dram-gb=1048576", "--lmcache-disk-gb=1048576")])
def test_half_memory_cap_and_clean_stop(
    kvcache_probe_binary: Path, disk_args: tuple[str, ...], args: tuple[str, ...]
) -> None:
    with _probe(kvcache_probe_binary, *disk_args, *args, activate=False) as p:
        inactive = p.call("snapshot")
        assert inactive["enabled"] == 1
        assert inactive["api_ready"] == 0
        assert inactive["staging"] == 0
        assert inactive["disk"] == 0
        assert not Path(disk_args[1]).exists()
        assert inactive["stats"]["daemon_pid"] == -1
        _assert_empty(p.proc.pid)
        assert p.call("activate")["status"] == KVCACHE_STATUS_OK
        before = p.call("snapshot")
        capacity = _assert_pool(before, 0, None, disk_limit=None)
        stats = before["stats"]
        disk = Path(stats["disk_dir"])
        assert disk.parent.parent == Path(disk_args[1]).resolve()
        volume = os.statvfs(disk)
        assert stats["startup_disk_available_bytes"] <= volume.f_blocks * volume.f_frsize
        space = os.statvfs(SHM_DIR)
        assert stats["startup_shm_available_bytes"] <= space.f_blocks * space.f_frsize
        assert stats["startup_mem_available_bytes"] <= os.sysconf("SC_PHYS_PAGES") * os.sysconf(
            "SC_PAGE_SIZE"
        )
        pid = stats["daemon_pid"]
        pool = _assert_live(p, stats)
        p.store(100, 101)
        after = p.call("snapshot")
        assert _assert_pool(after, 2, None, disk_limit=None) == capacity
        assert _assert_live(p, after["stats"]) == pool
        p.load(100, 101)
        loaded = p.call("snapshot")
        assert _assert_pool(loaded, 2, None, disk_limit=None) == capacity
        for field in (
            "startup_mem_available_bytes",
            "startup_shm_available_bytes",
            "startup_disk_available_bytes",
        ):
            assert after["stats"][field] == stats[field]
            assert loaded["stats"][field] == stats[field]
    assert _wait_pid_dead(pid)
    assert not pool.exists()
    assert not disk.parent.exists()
    _assert_empty(p.proc.pid)


def test_roundtrip_prefix_duplicate_and_clear(
    kvcache_probe_binary: Path, cache_args: tuple[str, ...]
) -> None:
    keys = (1, 2, 3, 4)
    repeated = (4, 5, 5, 6)
    prefix = (1, 2)
    partial = (*prefix, 99, 4)
    unique = len(set(keys + repeated))
    with _probe(kvcache_probe_binary, *cache_args) as p:
        assert p.call("hint", *keys)["matched"] == 0
        p.store(*keys, op="wait")
        assert p.call("hint", *keys)["matched"] == len(keys)
        assert p.call("hint", *partial)["matched"] == len(prefix)
        assert _assert_pool(p.call("snapshot"), len(keys)) == SMALL_CAP
        p.load(*keys)
        p.load(*keys, asynchronous=True)
        p.store(*keys)
        p.store(*repeated)
        p.load(*repeated)
        prepares = p.call("snapshot")["stats"]["load_prepares"]
        p.load(*partial, hits=len(prefix))
        p.load(*partial, hits=len(prefix), asynchronous=True)
        snapshot = p.call("snapshot")
        assert snapshot["stats"]["load_prepares"] == prepares + 2
        _assert_pool(snapshot, unique)
        assert snapshot["stats"]["pages_stored"] == unique
        assert snapshot["stats"]["directory_entries"] == unique
        assert snapshot["stats"]["pages_loaded"] == 2 * len(keys + prefix) + len(repeated)
        assert p.call("clear")["status"] == KVCACHE_STATUS_OK
        assert p.call("hint", *keys)["matched"] == 0
        p.load(*keys, hits=0)
        p.load(*keys, hits=0, asynchronous=True)
        cleared = p.call("snapshot")
        _assert_pool(cleared, 0)
        assert cleared["stats"]["directory_entries"] == 0
        assert cleared["stats"]["clears"] == 1
        assert cleared["stats"]["salt_gen"] == EXPECTED_CLEAR_SALT_GEN
        assert cleared["stats"]["daemon"]["salt_gen"] == EXPECTED_CLEAR_SALT_GEN
        p.store(*keys)
        p.load(*keys)
    _assert_empty(p.proc.pid)


def test_concurrent_writers_and_failed_source(
    kvcache_probe_binary: Path, cache_args: tuple[str, ...]
) -> None:
    with _probe(kvcache_probe_binary, *cache_args, "--lmcache-io-threads=2") as p:
        p.store(1, 2, op="pair")
        p.load(2, 1, asynchronous=True)
        p.store(3, op="fail", status=KVCACHE_STATUS_ERROR, completed=0)
        p.load(3, hits=0)
        _assert_pool(p.call("snapshot"), 2)
        p.store(3)
        p.load(1, 2, 3)
        _assert_pool(p.call("snapshot"), 3)


def test_pressure_reports_only_admitted_pages(
    kvcache_probe_binary: Path, disk_args: tuple[str, ...]
) -> None:
    limit = 3 * SLOT_BYTES
    args = (*disk_args, *SMALL_DISK_ARGS, f"--lmcache-dram-gb={limit / GIB}")
    with _probe(kvcache_probe_binary, *args) as p:
        p.store(1, 2)
        p.store(3, 4, completed=1)
        _wait_resident(p, 2, 1, limit=limit)
        p.load(1, 2, 3, 4, hits=3)
        p.store(2, 3, 4)
        _wait_resident(p, 2, 2, limit=limit)
        p.load(1, 2, 3, 4)


def _wait_resident(
    probe: _Probe,
    pages: int,
    disk_pages: int = 0,
    *,
    limit: int = SMALL_CAP,
    disk_limit: int = SMALL_DISK_CAP,
) -> dict[str, Any]:
    deadline = time.monotonic() + DEAD_POLL_TIMEOUT_S
    while True:
        data = probe.call("snapshot")
        daemon = data["stats"]["daemon"]
        if (
            daemon["l1_entries"] == pages
            and daemon["l2_entries"] == disk_pages
            and not daemon["pending_loads"]
            and not daemon["pending_spills"]
        ):
            break
        assert time.monotonic() < deadline, data
        time.sleep(0.01)
    _assert_pool(data, pages, limit, disk_pages=disk_pages, disk_limit=disk_limit)
    return data["stats"]


def test_load_timeout_releases_read_and_recovers(
    kvcache_probe_binary: Path, cache_args: tuple[str, ...]
) -> None:
    with _probe(kvcache_probe_binary, *cache_args) as p:
        p.store(42)
        stats = p.call("snapshot")["stats"]
        _assert_live(p, stats)
        pid = stats["daemon_pid"]
        p.signal_daemon(pid, signal.SIGSTOP)
        try:
            deadline = time.monotonic() + DEAD_POLL_TIMEOUT_S
            state = Path(f"/proc/{pid}/status")
            while "State:\tT" not in state.read_text(encoding="utf-8"):
                assert time.monotonic() < deadline
                time.sleep(0.01)
            start = time.monotonic()
            result = p.call("timed", 42)["results"][0]
            assert time.monotonic() - start < DEAD_POLL_TIMEOUT_S
            assert result["status"] == KVCACHE_STATUS_TIMEOUT
            assert result["completed"] == 0
            assert result["exact"] == 1
        finally:
            p.signal_daemon(pid, signal.SIGCONT)
        p.load(42)
        _wait_resident(p, 1)
        assert p.call("clear")["status"] == KVCACHE_STATUS_OK
        _assert_pool(p.call("snapshot"), 0)


def _spill_first(p: _Probe, first: int, *, disk_limit: int = SMALL_DISK_CAP) -> dict[str, Any]:
    p.store(first)
    for key in range(2, HIGH_PAGES + 1):
        p.store(key)
    return _wait_resident(p, LOW_PAGES, 1, disk_limit=disk_limit)


def test_watermark_lru_and_nonpromoting_prefix(
    kvcache_probe_binary: Path, cache_args: tuple[str, ...]
) -> None:
    with _probe(kvcache_probe_binary, *cache_args) as p:
        for key in range(1, HIGH_PAGES):
            p.store(key)
        p.load(1)
        cold = _wait_resident(p, HIGH_PAGES - 1)
        assert cold["daemon"]["spill_pages"] == 0
        assert cold["daemon"]["disk_read_pages"] == 0
        p.store(HIGH_PAGES)
        spilled = _wait_resident(p, LOW_PAGES, 1)
        assert spilled["daemon"]["spill_pages"] == 1
        assert spilled["daemon"]["spill_errors"] == 0
        (file,) = Path(spilled["disk_dir"]).iterdir()
        original = file.stat()
        p.load(1)
        assert _wait_resident(p, LOW_PAGES, 1)["daemon"]["disk_read_pages"] == 0
        p.load(1, 2, 8, 99, 3, hits=3)
        assert _wait_resident(p, LOW_PAGES, 1)["daemon"]["disk_read_pages"] == 1
        p.store(2)
        p.store(8, 2, 2, 8)
        repeated = _wait_resident(p, LOW_PAGES, 1)
        assert repeated["pages_stored"] == HIGH_PAGES
        assert repeated["directory_entries"] == HIGH_PAGES
        assert repeated["daemon"]["spill_pages"] == 1
        assert repeated["daemon"]["disk_read_pages"] == 1
        assert file.stat().st_ino == original.st_ino
        assert file.stat().st_mtime_ns == original.st_mtime_ns
        p.load(2, 1, 2, 8, 99, 7, hits=4, asynchronous=True)
        loaded = _wait_resident(p, LOW_PAGES, 1)
        assert loaded["daemon"]["disk_read_pages"] > repeated["daemon"]["disk_read_pages"]
        assert loaded["daemon"]["disk_read_errors"] == 0
        assert p.call("clear")["status"] == KVCACHE_STATUS_OK
        assert p.call("hint", 2, 1)["matched"] == 0
        p.load(2, hits=0)
        p.load(1, hits=0)
        _assert_pool(p.call("snapshot"), 0)
        p.store(2, 1)
        p.load(2, 1)


def test_shm_reuse_preserves_long_prefix_across_disk_reads(
    kvcache_probe_binary: Path, disk_args: tuple[str, ...]
) -> None:
    keys = tuple(range(1, 65))
    disk_limit = len(keys) * SLOT_BYTES
    args = (*disk_args, *SMALL_DRAM_ARGS, f"--lmcache-disk-gb={disk_limit / GIB}")
    with _probe(kvcache_probe_binary, *args) as p:
        for key in keys:
            p.store(key)
            if key >= HIGH_PAGES:
                _wait_resident(p, LOW_PAGES, key - LOW_PAGES, disk_limit=disk_limit)
        spilled = len(keys) - LOW_PAGES
        assert p.call("hint", *keys)["matched"] == len(keys)
        p.load(*keys)
        stats = _wait_resident(p, LOW_PAGES, spilled, disk_limit=disk_limit)
        assert stats["daemon"]["disk_read_pages"] == spilled
        assert stats["directory_entries"] == len(keys)
        p.load(*reversed(keys), asynchronous=True)
        assert p.call("hint", *keys)["matched"] == len(keys)
        stats = _wait_resident(p, LOW_PAGES, spilled, disk_limit=disk_limit)
        assert stats["daemon"]["disk_read_pages"] == 2 * spilled
        assert stats["daemon"]["spill_pages"] == spilled
        assert stats["daemon"]["disk_evicted_pages"] == 0


def test_saturated_stores_preserve_disk_reads_during_spill_denial(
    kvcache_probe_binary: Path, disk_args: tuple[str, ...]
) -> None:
    disk_limit = 4 * SLOT_BYTES
    args = (*disk_args, *SMALL_DRAM_ARGS, f"--lmcache-disk-gb={disk_limit / GIB}")
    with _probe(kvcache_probe_binary, *args) as p:
        stats = _spill_first(p, 1, disk_limit=disk_limit)
        data = Path(stats["disk_dir"])
        assert data.resolve().parent.parent == Path(disk_args[1]).resolve()
        data.chmod(0o500)
        try:
            if os.access(data, os.W_OK):
                pytest.skip("Spill denial requires an account subject to directory permissions")
            denied = (10, 11, 12)
            p.store(9, *denied[:-1], completed=1)
            deadline = time.monotonic() + DEAD_POLL_TIMEOUT_S
            while not p.call("snapshot")["stats"]["daemon"]["spill_errors"]:
                assert time.monotonic() < deadline
                time.sleep(0.01)
            p.store(denied[-1], completed=0, status=KVCACHE_STATUS_BUSY)
            assert p.call("hint", 9, 10)["matched"] == 1
            p.load(1)
            assert p.call("hint", 1)["matched"] == 1
            p.load(*range(2, 10))
            blocked = p.call("snapshot")["stats"]
            assert blocked["daemon"]["healthy"]
            assert blocked["daemon"]["l1_entries"] == HIGH_PAGES
            assert blocked["daemon"]["disk_read_pages"] == 1
            assert blocked["stores_partial"] == 1
            assert blocked["pages_not_admitted"] == len(denied)
        finally:
            data.chmod(SESSION_DIR_MODE)
        recovered = _wait_resident(p, LOW_PAGES, 2, disk_limit=disk_limit)
        assert recovered["daemon"]["spill_errors"] > 0
        assert recovered["daemon"]["disk_read_errors"] == 0
        assert recovered["loads_busy"] == 0
        p.load(*range(1, 12), hits=9)


@pytest.mark.parametrize("damage", ["missing", "padding"])
def test_damaged_disk_page_invalidates_only_failed_key(
    kvcache_probe_binary: Path, cache_args: tuple[str, ...], damage: str
) -> None:
    with _probe(kvcache_probe_binary, *cache_args) as p:
        stats = _spill_first(p, 1)
        (file,) = Path(stats["disk_dir"]).iterdir()
        assert file.resolve().parents[2] == Path(cache_args[1]).resolve()
        if damage == "missing":
            file.unlink()
        else:
            with file.open("r+b") as stream:
                stream.seek(-1, os.SEEK_END)
                assert stream.read(1) == b"\0"
                stream.seek(-1, os.SEEK_END)
                stream.write(b"\x01")
                stream.flush()
                os.fsync(stream.fileno())
        mixed = (8, 1, 7)
        resident = (8, 7)
        assert p.call("hint", *mixed)["matched"] == len(mixed)
        p.load(*mixed, hits=1)
        assert p.call("snapshot")["stats"]["load_prepares"] == stats["load_prepares"] + 1
        assert p.call("hint", 1)["matched"] == 0
        assert p.call("hint", *resident)["matched"] == len(resident)
        p.load(1, hits=0)
        assert _wait_resident(p, LOW_PAGES)["daemon"]["disk_read_errors"] == 1
        p.load(*resident)
        p.store(1)
        _wait_resident(p, LOW_PAGES, 1)
        p.load(1, 7, 8)


@pytest.mark.parametrize("touch", [(1,), (1, 2)])
def test_lru_touch_eviction_and_readmission(
    kvcache_probe_binary: Path, cache_args: tuple[str, ...], touch: tuple[int, ...]
) -> None:
    with _probe(kvcache_probe_binary, *cache_args) as p:
        _spill_first(p, 1)
        p.store(9)
        full = _wait_resident(p, LOW_PAGES, 2)["daemon"]
        assert full["disk_evicted_pages"] == 0
        assert full["spill_pages"] == SMALL_DISK_CAP // SLOT_BYTES
        p.load(*touch)
        p.store(10)
        evicted = _wait_resident(p, LOW_PAGES, 2)["daemon"]
        assert evicted["disk_evicted_pages"] == 1
        assert evicted["spill_pages"] == full["spill_pages"] + 1
        assert evicted["disk_read_pages"] == len(touch)
        p.load(2, hits=0)
        assert p.call("hint", 2)["matched"] == 0
        disk_keys = (1, 3)
        p.load(*disk_keys, 4, 10)
        loaded = _wait_resident(p, LOW_PAGES, 2)["daemon"]
        assert loaded["disk_read_pages"] == evicted["disk_read_pages"] + len(disk_keys)
        p.store(2)
        readmitted = _wait_resident(p, LOW_PAGES, 2)["daemon"]
        assert readmitted["disk_evicted_pages"] == evicted["disk_evicted_pages"] + 1
        p.load(2, asynchronous=True)
        p.load(4, 10, 2)


def test_no_cross_restart_reuse(kvcache_probe_binary: Path, cache_args: tuple[str, ...]) -> None:
    with _probe(kvcache_probe_binary, *cache_args) as p:
        _spill_first(p, 77)
        assert p.call("hint", 77)["matched"] == 1
        p.load(77)
        first = p.call("snapshot")["stats"]
        _assert_live(p, first)
        assert p.call("quiesce")["status"] == KVCACHE_STATUS_OK
        assert p.call("snapshot")["api_ready"] == 0
        assert p.call("activate")["status"] == KVCACHE_STATUS_OK
        assert p.call("snapshot")["stats"]["daemon_pid"] == first["daemon_pid"]
        p.load(77)
    _assert_empty(p.proc.pid)
    with _probe(kvcache_probe_binary, *cache_args) as p:
        assert p.call("hint", 77)["matched"] == 0
        p.load(77, hits=0)
        second = p.call("snapshot")["stats"]
        assert second["session_dir"] != first["session_dir"]
        assert second["shm_name"] != first["shm_name"]
        assert second["disk_dir"] != first["disk_dir"]
    _assert_empty(p.proc.pid)


def test_daemon_death_invalidates_readiness(
    kvcache_probe_binary: Path, cache_args: tuple[str, ...]
) -> None:
    with _probe(kvcache_probe_binary, *cache_args) as p:
        stats = _spill_first(p, 1)
        _assert_live(p, stats)
        pid = stats["daemon_pid"]
        p.signal_daemon(pid, signal.SIGKILL)
        p.wait_daemon_exit(pid)
        data = p.call("snapshot")
        assert data["plugin_ready"] == 0
        assert data["api_ready"] == 0
        assert p.call("hint", 1)["matched"] == 0
        result = p.call("load", 1)["results"][0]
        assert result["status"] != KVCACHE_STATUS_OK
        assert result["completed"] == 0
    _assert_empty(p.proc.pid)


def test_sigkill_crash_recovery_pdeathsig_and_orphan_sweep(
    kvcache_probe_binary: Path, cache_args: tuple[str, ...]
) -> None:
    with _probe(kvcache_probe_binary, *cache_args) as p:
        stats = _spill_first(p, 88)
        disk = Path(stats["disk_dir"]).parent
        pool = _assert_live(p, stats)
        pid = stats["daemon_pid"]
        assert os.getpgid(pid) == p.proc.pid
        p.proc.kill()
        try:
            assert _wait_pid_dead(pid), f"Child daemon {pid} survived SIGKILL"
        finally:
            if p.proc.returncode is None and _pid_alive(pid):
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.proc.pid, signal.SIGKILL)
            p.proc.wait(timeout=10)
    with _probe(kvcache_probe_binary, *cache_args) as restarted:
        assert restarted.call("hint", 88)["matched"] == 0
        restarted.load(88, hits=0)
        _assert_empty(p.proc.pid)
        assert not pool.exists()
        assert not disk.exists()
        _spill_first(restarted, 88)
        with _probe(kvcache_probe_binary, *cache_args) as parallel:
            parallel.load(88, hits=0)
            restarted.load(88)
        _assert_empty(parallel.proc.pid)
        restarted.load(88)
    _assert_empty(restarted.proc.pid)
