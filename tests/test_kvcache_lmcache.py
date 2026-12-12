from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import re
import select
import signal
import stat
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    import subprocess
    from collections.abc import Generator, Sequence
    from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
CORE_INC = ROOT / "core/include"
PKG_DIR = ROOT / "packages/kvcache-lmcache"
BRIDGE_SCRIPT = PKG_DIR / "tools/sglang_lmcache_v059.py"
DEFAULT_PIXI = Path("/data1/shared/dongwu.chen/.pixi/envs/default/bin")
DEFAULT_LMCACHE_PYTHON = Path("/data1/shared/dongwu.chen/environments/lmcache-0.5.9/bin/python")
SESSION_ROOT = Path("/") / "tmp"
SHM_DIR = Path("/") / "dev" / "shm"

PAGE_BYTES = 227840
ALIGN_BYTES = 4096
SLOT_BYTES = (PAGE_BYTES + ALIGN_BYTES - 1) // ALIGN_BYTES * ALIGN_BYTES
GIB = 1 << 30
SMALL_CAP = 14 * SLOT_BYTES
SMALL_ARGS = ("--lmcache-dram-gb", str((SMALL_CAP + ALIGN_BYTES - 1) / GIB))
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


PROBE_C = r"""
#define _POSIX_C_SOURCE 200809L
#include "sglang/abi/kvcache.h"
#include "sglang/core/plugin_api.h"
#include <dlfcn.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>

#define PAGE_BYTES 227840U
#define MAX_PAGES 8U
#define TIMEOUT_MS 15000U

typedef struct {
    int submit;
    int status;
    uint32_t completed;
    int callbacks;
    int waits;
    int inline_callback;
    int fail;
    int overlap;
    uint32_t count;
    uint32_t seeds[MAX_PAGES];
    SglangKvKeyV1 keys[MAX_PAGES];
    uint8_t pages[MAX_PAGES][PAGE_BYTES];
} Request;

static const SglangPluginV2* plugin;
static void* instance;
static const SglangKvCacheExternalV1* api;
static void* ctx;
static SglangErrorV1 err;
static pthread_t submitter;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
static int arrived;
static Request requests[2];

static int json_sink(void* unused, SglangStringV1 chunk) {
    (void)unused;
    return fwrite(chunk.data, 1, chunk.size, stdout) == chunk.size ? 0 : -1;
}

static int snapshot(void) {
    SglangKvCacheInfoV1 info = {0};
    if (api->info(ctx, &info) != 0) return -1;
    printf("{\"plugin_ready\":%d,\"api_ready\":%d,\"enabled\":%d,\"info_ready\":%d,"
           "\"page_bytes\":%u,\"disk\":%llu,\"staging\":%llu,\"stats\":",
           plugin->ready(instance), api->ready(ctx), info.enabled, info.ready, info.page_bytes,
           (unsigned long long)info.disk_capacity_bytes,
           (unsigned long long)info.staging_capacity_bytes);
    if (api->query_json(ctx, "stats", json_sink, NULL, &err) != 0) return -1;
    puts("}");
    return 0;
}

static void make_key(SglangKvKeyV1* key, uint32_t seed) {
    for (uint32_t i = 0U; i < SGLANG_KVCACHE_KEY_BYTES; ++i) {
        key->bytes[i] = (uint8_t)(seed >> (8U * (i % 4U)));
    }
}

static void fill_page(uint8_t* dst, uint32_t seed) {
    uint64_t x = ((uint64_t)seed + 1ULL) * 0x9E3779B97F4A7C15ULL;
    for (uint32_t i = 0U; i < PAGE_BYTES; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        dst[i] = (uint8_t)((x * 0x2545F4914F6CDD1DULL) >> 56);
    }
}

static void fill_request(Request* r) {
    for (uint32_t i = 0; i < r->count; ++i) fill_page(r->pages[i], r->seeds[i]);
}

static int32_t wait_ready(void* user, SglangErrorV1* error) {
    (void)error;
    Request* r = user;
    ++r->waits;
    if (r->fail || pthread_equal(pthread_self(), submitter)) return SGLANG_KVCACHE_ERROR;
    if (r->overlap) {
        struct timespec deadline;
        clock_gettime(CLOCK_REALTIME, &deadline);
        deadline.tv_sec += 5;
        pthread_mutex_lock(&mu);
        ++arrived;
        pthread_cond_broadcast(&cv);
        int rc = 0;
        while (arrived < 2 && rc == 0) rc = pthread_cond_timedwait(&cv, &mu, &deadline);
        pthread_mutex_unlock(&mu);
        if (rc != 0) return SGLANG_KVCACHE_TIMEOUT;
    }
    fill_request(r);
    return SGLANG_KVCACHE_OK;
}

static void done(void* user, int32_t status, uint32_t completed) {
    Request* r = user;
    r->inline_callback = pthread_equal(pthread_self(), submitter);
    ++r->callbacks;
    r->status = status;
    r->completed = completed;
}

static int exact_load(const Request* r) {
    uint8_t expected[PAGE_BYTES];
    if (r->completed > r->count) return 0;
    for (uint32_t i = 0; i < r->count; ++i) {
        if (i < r->completed) fill_page(expected, r->seeds[i]);
        else memset(expected, 0xa5, PAGE_BYTES);
        if (memcmp(expected, r->pages[i], PAGE_BYTES) != 0) return 0;
    }
    return 1;
}

static int unpublished(Request* r) {
    if (api->drain(ctx, 20, &err) != SGLANG_KVCACHE_TIMEOUT) return 0;
    uint32_t count = UINT32_MAX;
    if (api->lookup_prefix_hint(ctx, r->keys, 1, &count) || count != 0) return 0;
    uint8_t bytes[PAGE_BYTES];
    SglangKvLoadReqV1 req = {r->keys, bytes, 1, PAGE_BYTES, 2000, 0};
    return api->load_sync(ctx, &req, &count, &err) == SGLANG_KVCACHE_NOT_FOUND && count == 0;
}

static int transfer(const char* op, uint32_t count) {
    const int pair = strcmp(op, "pair") == 0;
    const int timed = strcmp(op, "timed") == 0;
    const int sync = timed || strcmp(op, "load") == 0;
    const int load = sync || strcmp(op, "async") == 0;
    const int wait = strcmp(op, "store") != 0;
    const int total = pair ? 2 : 1;
    if (count == 0 || count > MAX_PAGES || (pair && count != 2)) return -1;
    arrived = 0;
    for (int i = 0; i < total; ++i) {
        Request* r = &requests[i];
        r->count = pair ? 1U : count;
        r->overlap = pair;
        r->fail = strcmp(op, "fail") == 0;
        r->status = -1;
        r->completed = r->callbacks = r->waits = r->inline_callback = 0;
        for (uint32_t j = 0; j < r->count; ++j) {
            if (scanf("%u", &r->seeds[j]) != 1) return -1;
            make_key(&r->keys[j], r->seeds[j]);
        }
        if (strcmp(op, "hint") == 0) {
            uint32_t matched = UINT32_MAX;
            if (api->lookup_prefix_hint(ctx, r->keys, count, &matched) != 0) return -1;
            printf("{\"matched\":%u}\n", matched);
            return 0;
        }
        if (load || wait) memset(r->pages, 0xa5, r->count * PAGE_BYTES);
        else fill_request(r);
        if (load) {
            const uint32_t timeout_ms = timed ? 100U : TIMEOUT_MS;
            SglangKvLoadReqV1 req = {r->keys, r->pages, r->count, PAGE_BYTES, timeout_ms, 0};
            if (sync) {
                r->submit = api->load_sync(ctx, &req, &r->completed, &err);
                r->status = r->submit;
            } else {
                r->submit = api->load_async(ctx, &req, done, r, &err);
            }
        } else {
            SglangKvStoreReqV1 req = {r->keys, r->pages, r->count, PAGE_BYTES,
                                       wait ? wait_ready : NULL, r};
            r->submit = api->store_async(ctx, &req, done, r, &err);
            if (pair && (r->submit != 0 || (i == 0 && !unpublished(r)))) return -1;
        }
    }
    if (!sync && requests[0].submit == 0 && api->drain(ctx, TIMEOUT_MS, &err) != 0) return -1;
    printf("{\"results\":[");
    for (int i = 0; i < total; ++i) {
        const Request* r = &requests[i];
        printf("%s{\"submit\":%d,\"status\":%d,\"completed\":%u,\"callbacks\":%d,"
               "\"inline\":%d,\"waits\":%d,\"exact\":%d}",
               i ? "," : "", r->submit, r->status, r->completed, r->callbacks,
               r->inline_callback, r->waits, !load || exact_load(r));
    }
    puts("]}");
    return 0;
}

static int signal_daemon(uint32_t count) {
    pid_t pid;
    int sig;
    if (count != 2 || scanf("%d %d", &pid, &sig) != 2 || pid <= 1) return -1;
    if (sig != SIGSTOP && sig != SIGCONT && sig != SIGKILL) return -1;
    siginfo_t status = {0};
    if (waitid(P_PID, (id_t)pid, &status, WEXITED | WNOHANG | WNOWAIT) != 0 || status.si_pid)
        return -1;
    return kill(pid, sig);
}

static int serve(void) {
    SglangCapabilityV1 cap = {NULL, NULL};
    if (plugin->get_capability(instance, SGLANG_KVCACHE_EXTERNAL_CAPABILITY, &cap, &err)) return 1;
    api = cap.api;
    ctx = cap.context;
    char command[16];
    uint32_t count;
    while (scanf("%15s %u", command, &count) == 2) {
        if (strcmp(command, "snapshot") == 0) {
            if (snapshot()) return 1;
        } else if (strcmp(command, "activate") == 0) {
            int status = plugin->activate(instance, &err);
            if (status) fprintf(stderr, "activate failed: %s\n", err.message);
            printf("{\"status\":%d}\n", status);
        } else if (strcmp(command, "quiesce") == 0) {
            printf("{\"status\":%d}\n", plugin->quiesce(instance, &err));
        } else if (strcmp(command, "clear") == 0) {
            printf("{\"status\":%d}\n", api->clear(ctx, &err));
        } else if (strcmp(command, "signal") == 0) {
            printf("{\"status\":%d}\n", signal_daemon(count));
        } else if (transfer(command, count)) {
            return 1;
        }
        fflush(stdout);
    }
    return 0;
}

int main(int argc, const char* const* argv) {
    if (argc < 2) return 1;
    submitter = pthread_self();
    void* dl = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 1;
    }
    SglangPluginEntryV2 entry = dlsym(dl, "sglang_plugin_v2");
    if (!entry) return 1;
    plugin = entry();
    SglangPluginArgsV1 args = {argc - 2, argv + 2};
    int rc = plugin->validate_args(&args, &err);
    if (!rc) rc = plugin->start(NULL, &args, &instance, &err);
    if (!rc) rc = serve();
    if (rc) fprintf(stderr, "probe failed: %s\n", err.message);
    if (instance) {
        if (plugin->quiesce(instance, &err)) rc = 1;
        if (plugin->stop(instance, &err)) rc = 1;
    }
    dlclose(dl);
    return rc;
}
"""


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
    assert "0o600" in bridge_text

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

    def call(self, op: str, *seeds: int) -> dict[str, Any]:
        assert self.proc.stdin is not None
        assert self.proc.stdout is not None
        command = " ".join([op, str(len(seeds)), *map(str, seeds)])
        self.proc.stdin.write(f"{command}\n".encode("ascii"))
        self.proc.stdin.flush()
        deadline = time.monotonic() + COMMAND_TIMEOUT_S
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
    if "--lmcache-disable" not in args and "--lmcache-python" not in args:
        if not DEFAULT_LMCACHE_PYTHON.is_file():
            pytest.skip(f"LMCache Python venv missing: {DEFAULT_LMCACHE_PYTHON}")
        assert so.with_name(BRIDGE_SCRIPT.name).read_bytes() == BRIDGE_SCRIPT.read_bytes()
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


def _assert_pool(data: dict[str, Any], pages: int, limit: int | None = SMALL_CAP) -> int:
    assert data["enabled"] == 1
    assert data["plugin_ready"] == 1
    assert data["api_ready"] == 1
    assert data["info_ready"] == 1
    assert data["page_bytes"] == PAGE_BYTES
    assert data["disk"] == 0
    stats = data["stats"]
    assert stats["storage"] == "dram"
    assert stats["disk_capacity_bytes"] == 0
    assert "disk_dir" not in stats
    memory = stats["startup_mem_available_bytes"]
    shm = stats["startup_shm_available_bytes"]
    capacity = min(memory // 2, shm)
    if limit is not None:
        capacity = min(capacity, limit)
    capacity -= capacity % ALIGN_BYTES
    assert capacity >= SLOT_BYTES
    assert stats["dram_capacity_bytes"] == capacity
    assert stats["staging_capacity_bytes"] == capacity
    assert data["staging"] == capacity
    assert stats["directory_entries"] <= capacity // SLOT_BYTES
    assert stats["queue_depth"] == 0
    assert stats["active_tasks"] == 0
    daemon = stats["daemon"]
    assert daemon["healthy"]
    assert daemon["l1_backend"] == "dram"
    assert daemon["l2_adapter_count"] == 0
    assert daemon["l1_total_bytes"] == capacity
    assert daemon["l1_used_bytes"] == pages * SLOT_BYTES
    assert daemon["l2_used_bytes"] == 0
    assert daemon["l2_capacity_bytes"] == 0
    assert daemon["pending_stores"] == 0
    assert daemon["pending_loads"] == 0
    return capacity


def _assert_live(probe: _Probe, stats: dict[str, Any]) -> Path:
    owner = probe.proc.pid
    pid = stats["daemon_pid"]
    assert pid > 1
    assert _pid_alive(pid)
    session = Path(stats["session_dir"])
    assert session.parent == SESSION_ROOT
    assert re.fullmatch(rf"sglang-lmcache-{owner}-[a-f0-9]{{12}}", session.name)
    assert stat.S_IMODE(session.stat().st_mode) == SESSION_DIR_MODE
    assert session.stat().st_uid == os.getuid()
    assert {p.name for p in session.iterdir()} == {"ctrl.sock", "lmcache.log", "pid.lock"}
    sock = session / "ctrl.sock"
    assert sock.is_socket()
    assert stat.S_IMODE(sock.stat().st_mode) == PRIVATE_MODE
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
    assert argv[argv.index("--eviction-policy") + 1] == "LRU"
    assert int(float(argv[argv.index("--l1-size-gb") + 1]) * GIB) == info.st_size
    assert not any(arg.startswith("--l2-adapter") for arg in argv)
    assert all("skip_l1" not in arg for arg in argv)
    module = json.loads(argv[argv.index("--server-module") + 1])
    assert module["module_path"] == BRIDGE_SCRIPT.stem
    assert module["config"]["socket_path"] == str(sock)
    assert "disk_dir" not in module["config"]
    env = (process_dir / "environ").read_bytes().split(b"\0")
    assert b"CUDA_VISIBLE_DEVICES=" in env
    assert os.fsencode(f"PYTHONPATH={probe.plugin_dir}") in env
    return pool


@pytest.mark.parametrize(
    "args",
    [
        ("--lmcache-disk-dir", "."),
        ("--lmcache-disk-gb=1",),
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


def test_lmcache_disable_starts_cleanly_without_spawning(kvcache_probe_binary: Path) -> None:
    with _probe(kvcache_probe_binary, "--lmcache-disable", "--lmcache-python", "missing") as p:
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
        for op in ("store", "load", "async"):
            result = p.call(op, 1)["results"][0]
            assert result["submit"] == KVCACHE_STATUS_DISABLED
            assert result["callbacks"] == 0
        assert p.call("hint", 1)["matched"] == 0
        assert p.call("clear")["status"] == KVCACHE_STATUS_OK
        _assert_empty(p.proc.pid)


def test_failed_daemon_activation_releases_session(kvcache_probe_binary: Path) -> None:
    with _probe(
        kvcache_probe_binary, *SMALL_ARGS, "--lmcache-python", "/bin/false", activate=False
    ) as p:
        assert p.call("activate")["status"] != KVCACHE_STATUS_OK
        assert p.call("snapshot")["api_ready"] == 0
        _assert_empty(p.proc.pid)


@pytest.mark.parametrize("args", [(), ("--lmcache-dram-gb=1048576",)])
def test_half_memory_cap_and_clean_stop(kvcache_probe_binary: Path, args: tuple[str, ...]) -> None:
    with _probe(kvcache_probe_binary, *args, activate=False) as p:
        inactive = p.call("snapshot")
        assert inactive["enabled"] == 1
        assert inactive["api_ready"] == 0
        assert inactive["staging"] == 0
        assert inactive["stats"]["daemon_pid"] == -1
        _assert_empty(p.proc.pid)
        assert p.call("activate")["status"] == KVCACHE_STATUS_OK
        before = p.call("snapshot")
        capacity = _assert_pool(before, 0, None)
        stats = before["stats"]
        space = os.statvfs(SHM_DIR)
        assert stats["startup_shm_available_bytes"] <= space.f_blocks * space.f_frsize
        assert stats["startup_mem_available_bytes"] <= os.sysconf("SC_PHYS_PAGES") * os.sysconf(
            "SC_PAGE_SIZE"
        )
        pid = stats["daemon_pid"]
        pool = _assert_live(p, stats)
        p.store(100, 101)
        after = p.call("snapshot")
        assert _assert_pool(after, 2, None) == capacity
        assert _assert_live(p, after["stats"]) == pool
        p.load(100, 101)
        loaded = p.call("snapshot")
        assert _assert_pool(loaded, 2, None) == capacity
        for field in ("startup_mem_available_bytes", "startup_shm_available_bytes"):
            assert after["stats"][field] == stats[field]
            assert loaded["stats"][field] == stats[field]
    assert _wait_pid_dead(pid)
    assert not pool.exists()
    _assert_empty(p.proc.pid)


def test_roundtrip_prefix_duplicate_and_clear(kvcache_probe_binary: Path) -> None:
    keys = (1, 2, 3, 4)
    repeated = (4, 5, 5, 6)
    prefix = (1, 2)
    partial = (*prefix, 99, 4)
    unique = len(set(keys + repeated))
    with _probe(kvcache_probe_binary, *SMALL_ARGS) as p:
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
        p.load(*partial, hits=len(prefix))
        p.load(*partial, hits=len(prefix), asynchronous=True)
        snapshot = p.call("snapshot")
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


def test_concurrent_writers_and_failed_source(kvcache_probe_binary: Path) -> None:
    with _probe(kvcache_probe_binary, *SMALL_ARGS, "--lmcache-io-threads=2") as p:
        p.store(1, 2, op="pair")
        p.load(2, 1, asynchronous=True)
        p.store(3, op="fail", status=KVCACHE_STATUS_ERROR, completed=0)
        p.load(3, hits=0)
        _assert_pool(p.call("snapshot"), 2)
        p.store(3)
        p.load(1, 2, 3)
        _assert_pool(p.call("snapshot"), 3)


def test_pressure_reports_only_admitted_pages(kvcache_probe_binary: Path) -> None:
    limit = 3 * SLOT_BYTES
    with _probe(kvcache_probe_binary, f"--lmcache-dram-gb={limit / GIB}") as p:
        p.store(1, 2)
        p.store(3, 4, completed=0, status=KVCACHE_STATUS_BUSY)
        p.store(2, 3, 4, completed=1)
        p.load(1, 2, 3, 4, hits=2)
        assert _assert_pool(p.call("snapshot"), 2, limit) == limit


def _wait_resident(probe: _Probe, pages: int) -> None:
    deadline = time.monotonic() + DEAD_POLL_TIMEOUT_S
    while True:
        data = probe.call("snapshot")
        daemon = data["stats"]["daemon"]
        if daemon["l1_used_bytes"] == pages * SLOT_BYTES and not daemon["pending_loads"]:
            break
        assert time.monotonic() < deadline, data
        time.sleep(0.05)
    _assert_pool(data, pages)


def test_load_timeout_releases_read_and_recovers(kvcache_probe_binary: Path) -> None:
    with _probe(kvcache_probe_binary, *SMALL_ARGS) as p:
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


def test_lru_touch_eviction_and_readmission(kvcache_probe_binary: Path) -> None:
    with _probe(kvcache_probe_binary, *SMALL_ARGS) as p:
        for key in range(1, 12):
            p.store(key)
        _assert_pool(p.call("snapshot"), 11)
        p.load(1)
        p.store(12)
        _wait_resident(p, 10)
        p.store(2)
        _assert_pool(p.call("snapshot"), 11)
        p.load(3, hits=0)
        assert p.call("hint", 3)["matched"] == 0
        p.load(1, 2, 11, 12)
        p.load(2, asynchronous=True)
        _assert_pool(p.call("snapshot"), 11)
        for key in (13, 15, 17):
            p.store(key)
            _wait_resident(p, 10)
            p.store(key + 1)
            p.load(key, key + 1)
            _assert_pool(p.call("snapshot"), 11)


def test_no_cross_restart_reuse(kvcache_probe_binary: Path) -> None:
    with _probe(kvcache_probe_binary, *SMALL_ARGS) as p:
        p.store(77)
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
    with _probe(kvcache_probe_binary, *SMALL_ARGS) as p:
        assert p.call("hint", 77)["matched"] == 0
        p.load(77, hits=0)
        second = p.call("snapshot")["stats"]
        assert second["session_dir"] != first["session_dir"]
        assert second["shm_name"] != first["shm_name"]
    _assert_empty(p.proc.pid)


def test_daemon_death_invalidates_readiness(kvcache_probe_binary: Path) -> None:
    with _probe(kvcache_probe_binary, *SMALL_ARGS) as p:
        p.store(1)
        stats = p.call("snapshot")["stats"]
        _assert_live(p, stats)
        pid = stats["daemon_pid"]
        p.signal_daemon(pid, signal.SIGKILL)
        assert _wait_pid_dead(pid)
        data = p.call("snapshot")
        assert data["plugin_ready"] == 0
        assert data["api_ready"] == 0
        assert p.call("hint", 1)["matched"] == 0
        result = p.call("load", 1)["results"][0]
        assert result["status"] != KVCACHE_STATUS_OK
        assert result["completed"] == 0
    _assert_empty(p.proc.pid)


def test_sigkill_crash_recovery_pdeathsig_and_orphan_sweep(kvcache_probe_binary: Path) -> None:
    with _probe(kvcache_probe_binary, *SMALL_ARGS) as p:
        p.store(88)
        stats = p.call("snapshot")["stats"]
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
    with _probe(kvcache_probe_binary, *SMALL_ARGS) as restarted:
        assert restarted.call("hint", 88)["matched"] == 0
        restarted.load(88, hits=0)
        _assert_empty(p.proc.pid)
        assert not pool.exists()
        restarted.store(88)
        with _probe(kvcache_probe_binary, *SMALL_ARGS) as parallel:
            parallel.load(88, hits=0)
            restarted.load(88)
        _assert_empty(parallel.proc.pid)
        restarted.load(88)
    _assert_empty(restarted.proc.pid)
