from __future__ import annotations

import os
import runpy
import signal
import stat
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import FrameType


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
#define MAX_PAGES 64U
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
static int released;
static int retired;
static int late_callbacks;
static Request requests[2];

static int json_sink(void* unused, SglangStringV1 chunk) {
    (void)unused;
    return fwrite(chunk.data, 1, chunk.size, stdout) == chunk.size ? 0 : -1;
}

static int snapshot(int include_stats) {
    SglangKvCacheInfoV1 info = {0};
    if (api->info(ctx, &info) != 0) return -1;
    printf("{\"plugin_ready\":%d,\"api_ready\":%d,\"enabled\":%d,\"info_ready\":%d,"
           "\"page_bytes\":%u,\"disk\":%llu,\"staging\":%llu",
           plugin->ready(instance), api->ready(ctx), info.enabled, info.ready, info.page_bytes,
           (unsigned long long)info.disk_capacity_bytes,
           (unsigned long long)info.staging_capacity_bytes);
    if (include_stats) {
        printf(",\"stats\":");
        if (api->query_json(ctx, "stats", json_sink, NULL, &err) != 0) return -1;
    }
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

static int await_flag(int* flag) {
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += TIMEOUT_MS / 1000;
    int rc = 0;
    while (!*flag && rc == 0) rc = pthread_cond_timedwait(&cv, &mu, &deadline);
    return rc;
}

static void held_done(void* user, int32_t status, uint32_t completed) {
    pthread_mutex_lock(&mu);
    if (retired) {
        ++late_callbacks;
        pthread_mutex_unlock(&mu);
        return;
    }
    arrived = 1;
    pthread_cond_broadcast(&cv);
    if (await_flag(&released)) status = SGLANG_KVCACHE_TIMEOUT;
    done(user, status, completed);
    pthread_mutex_unlock(&mu);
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
    const int hold = strcmp(op, "hold") == 0;
    const int timed = strcmp(op, "timed") == 0;
    const int sync = timed || strcmp(op, "load") == 0;
    const int load = sync || hold || strcmp(op, "async") == 0;
    const int wait = strcmp(op, "store") != 0;
    const int total = pair || hold ? 2 : 1;
    if (count == 0 || count > MAX_PAGES || (total == 2 && count != 2)) return -1;
    arrived = 0;
    if (hold) released = retired = 0;
    for (int i = 0; i < total; ++i) {
        Request* r = &requests[i];
        r->count = total == 2 ? 1U : count;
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
                r->submit = api->load_async(ctx, &req, hold ? held_done : done, r, &err);
                if (hold && r->submit != SGLANG_KVCACHE_OK) return -1;
            }
        } else {
            SglangKvStoreReqV1 req = {r->keys, r->pages, r->count, PAGE_BYTES,
                                       wait ? wait_ready : NULL, r};
            r->submit = api->store_async(ctx, &req, done, r, &err);
            if (pair && (r->submit != 0 || (i == 0 && !unpublished(r)))) return -1;
        }
    }
    if (hold) {
        pthread_mutex_lock(&mu);
        int rc = await_flag(&arrived);
        pthread_mutex_unlock(&mu);
        printf("{\"status\":%d}\n", rc);
        return 0;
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

typedef struct {
    int status;
    int callbacks[2];
} Recovery;

static void* clear_on_request_thread(void* user) {
    Recovery* result = user;
    result->status = api->clear(ctx, NULL);
    pthread_mutex_lock(&mu);
    retired = 1;
    for (int i = 0; i < 2; ++i) result->callbacks[i] = requests[i].callbacks;
    pthread_mutex_unlock(&mu);
    return NULL;
}

static int await_clear(void) {
    uint8_t dst[PAGE_BYTES];
    SglangKvLoadReqV1 req = {requests[0].keys, dst, 1, PAGE_BYTES, 100, 0};
    const struct timespec delay = {0, 1000000};
    for (int i = 0; i < 5000; ++i) {
        uint32_t count;
        int rc = api->load_sync(ctx, &req, &count, NULL);
        if (rc != SGLANG_KVCACHE_ERROR) return rc;
        nanosleep(&delay, NULL);
    }
    return SGLANG_KVCACHE_TIMEOUT;
}

static int recover(void) {
    Recovery result = {0};
    pthread_t thread;
    if (pthread_create(&thread, NULL, clear_on_request_thread, &result)) return -1;
    int admission = await_clear();
    int concurrent = admission == SGLANG_KVCACHE_BUSY ? api->clear(ctx, NULL) : -1;
    int drain = api->drain(ctx, 20, NULL);
    pthread_mutex_lock(&mu);
    released = 1;
    pthread_cond_broadcast(&cv);
    pthread_mutex_unlock(&mu);
    if (pthread_join(thread, NULL)) return -1;
    printf("{\"status\":%d,\"admission\":%d,\"concurrent\":%d,\"drain\":%d,\"results\":[",
           result.status, admission, concurrent, drain);
    pthread_mutex_lock(&mu);
    for (int i = 0; i < 2; ++i) {
        const Request* r = &requests[i];
        printf("%s{\"callbacks\":%d,\"status\":%d,\"completed\":%u,\"exact\":%d}",
               i ? "," : "", result.callbacks[i], r->status, r->completed,
               r->callbacks == 1 && exact_load(r));
    }
    pthread_mutex_unlock(&mu);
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
        if (strcmp(command, "snapshot") == 0 || strcmp(command, "ready") == 0) {
            if (snapshot(strcmp(command, "snapshot") == 0)) return 1;
        } else if (strcmp(command, "activate") == 0) {
            int status = plugin->activate(instance, &err);
            if (status) fprintf(stderr, "activate failed: %s\n", err.message);
            printf("{\"status\":%d}\n", status);
        } else if (strcmp(command, "quiesce") == 0) {
            printf("{\"status\":%d}\n", plugin->quiesce(instance, &err));
        } else if (strcmp(command, "clear") == 0) {
            printf("{\"status\":%d}\n", api->clear(ctx, &err));
        } else if (strcmp(command, "recover") == 0) {
            if (recover()) return 1;
        } else if (strcmp(command, "signal") == 0) {
            printf("{\"status\":%d}\n", signal_daemon(count));
        } else if (strcmp(command, "wait_exit") == 0) {
            pid_t pid;
            siginfo_t status = {0};
            if (count != 1 || scanf("%d", &pid) != 1 || pid <= 1) return 1;
            if (waitid(P_PID, (id_t)pid, &status, WEXITED | WNOWAIT) != 0) return 1;
            printf("{\"pid\":%d}\n", status.si_pid);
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
        if (late_callbacks) {
            fprintf(stderr, "%d callbacks after CLEAR returned\n", late_callbacks);
            rc = 1;
        }
    }
    dlclose(dl);
    return rc;
}
"""


def wait_for_marker(path: Path) -> None:
    deadline = time.monotonic() + 10.0
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Missing spill barrier {path}")
        time.sleep(0.01)


class _SpillBarrier:
    def __init__(self, script: Path) -> None:
        self.mode = script.name
        self.root = script.parent
        self.finished = False

    def _pin(self, name: str, event: str, arg: object) -> None:
        if name == "_evict" and event == "call":
            (self.root / "paused").touch()
            wait_for_marker(self.root / "pinning")
        elif name == "_evict" and event == "return" and self.mode == "evicted":
            (self.root / "deleted").touch()
        elif name == "poll" and self.mode == "busy":
            (self.root / "deleting").touch()
            wait_for_marker(self.root / "release")
        elif name == "pin" and event == "call":
            (self.root / "pinning").touch()
            wait_for_marker(self.root / ("deleted" if self.mode == "evicted" else "deleting"))
        elif name == "pin" and event == "return":
            (self.root / "pin-result").write_text(str(arg), encoding="ascii")
            self.finished = True

    def _operation(self, frame: FrameType, event: str, arg: object) -> str | None:
        code = frame.f_code
        if not code.co_filename.endswith(("sglang_lmcache_disk.py", "sglang_lmcache_v059.py")):
            return None
        name = code.co_name
        if event == "c_return" and getattr(arg, "__name__", None) == "poll":
            name = "poll"
        elif name not in {"_spill", "_evict", "pin"} or event not in {"call", "return"}:
            return None
        lane = "sglang-kv-client" if self.mode == "reader" else "sglang-kv-spill"
        if name != "pin" and threading.current_thread().name != lane:
            return None
        return name

    def _interrupt_reply(self, frame: FrameType, event: str) -> None:
        if event != "call" or frame.f_code.co_name != "_send_frame":
            return
        target = "OP_CLEAR" if self.mode == "lost" else "OP_HELLO"
        if (
            not frame.f_code.co_filename.endswith("sglang_lmcache_v059.py")
            or frame.f_locals["op"] != frame.f_globals[target]
            or frame.f_locals["status"] != frame.f_globals["STATUS_OK"]
            or not (self.root / "armed").exists()
        ):
            return
        self.finished = True
        if self.mode == "lost":
            (self.root / "generation").write_bytes(frame.f_locals["payload"])
            raise ConnectionResetError("Interrupted LMCache CLEAR acknowledgement")
        control = Path((self.root / "armed").read_text(encoding="utf-8"))
        info = control.lstat()
        if (
            not stat.S_ISSOCK(info.st_mode)
            or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != stat.S_IRUSR | stat.S_IWUSR
        ):
            raise RuntimeError("Expected private LMCache socket before HELLO")
        foreign = control.with_name("foreign.sock")
        if foreign.is_socket():
            foreign.replace(control)
        (self.root / "hello.bin").write_bytes(frame.f_locals["payload"])
        os.kill(os.getpid(), signal.SIGKILL)

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if self.finished:
            return
        if self.mode in {"lost", "hello"}:
            self._interrupt_reply(frame, event)
            return
        name = self._operation(frame, event, arg)
        if name is None or not (self.root / "armed").exists():
            return
        if self.mode in {"evicted", "busy"}:
            self._pin(name, event, arg)
            return
        if self.mode == "worker":
            if name != "_spill" or event != "call":
                return
        elif name != "poll":
            return
        self.finished = True
        (self.root / "paused").touch()
        wait_for_marker(self.root / "release")
        if self.mode in {"worker", "completion", "reader"}:
            raise RuntimeError(f"Interrupted LMCache {self.mode}")


def run_observed_daemon() -> None:
    script = Path(sys.argv[0])
    (script.parent / "pid").write_text(str(os.getpid()), encoding="ascii")
    if (script.parent / "deny").exists():
        sys.exit("Interrupted LMCache startup")
    threading.setprofile(_SpillBarrier(script))
    sys.argv = sys.argv[sys.argv.index("-m") + 1 :]
    runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
