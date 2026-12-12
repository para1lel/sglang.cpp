from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import re
import signal
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    import subprocess
    from collections.abc import Sequence
    from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
CORE_INC = ROOT / "core/include"
PKG_DIR = ROOT / "packages/kvcache-lmcache"
BRIDGE_SCRIPT = PKG_DIR / "tools/sglang_lmcache_v059.py"
DEFAULT_PIXI = Path("/data1/shared/dongwu.chen/.pixi/envs/default/bin")
DEFAULT_LMCACHE_PYTHON = Path("/data1/shared/dongwu.chen/environments/lmcache-0.5.9/bin/python")
DEFAULT_DISK_ROOT = Path("/data0/shared/dongwu.chen/tmp")
SHM_DIR = Path("/") / "dev" / "shm"

PAGE_BYTES = 227840
DEFAULT_CAP_PAGES = 2
ROUNDTRIP_PAGES = 4
LRU_STORE_PAGES = 16
LRU_DISK_GB = "0.002"
LRU_CAP_MAX_BYTES = 2_300_000
STAGING_GB = "0.064"
DEFAULT_CAP_REL_TOL = 0.02
DEFAULT_CAP_ABS_TOL = 512 * 1024 * 1024
ALIGN_BYTES = 4096
SESSION_DIR_MODE = 0o700
DEAD_POLL_TIMEOUT_S = 8.0
KVCACHE_STATUS_OK = 0
KVCACHE_STATUS_DISABLED = 3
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
    if not DEFAULT_LMCACHE_PYTHON.is_file():
        pytest.skip(f"LMCache Python venv missing: {DEFAULT_LMCACHE_PYTHON}")
    return so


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


def _session_shm_path(session_dir: str) -> Path:
    name = Path(session_dir).name.replace("-", "_")
    return SHM_DIR / name


def _short_disk_dir() -> tempfile.TemporaryDirectory[str]:
    parent = DEFAULT_DISK_ROOT if DEFAULT_DISK_ROOT.is_dir() else None
    return tempfile.TemporaryDirectory(prefix="t-", dir=parent)


PROBE_C_PART1 = r"""
#define _POSIX_C_SOURCE 200809L
#include "sglang/abi/kvcache.h"
#include "sglang/core/plugin_api.h"
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define PAGE_BYTES 227840U

typedef struct {
    char* data;
    size_t len;
    size_t cap;
} JsonBuf;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int done;
    int32_t status;
    uint32_t completed;
    int wait_called;
} AsyncSync;

static int json_sink(void* ctx, SglangStringV1 chunk) {
    JsonBuf* b = (JsonBuf*)ctx;
    if (b->len + chunk.size + 1U > b->cap) {
        size_t ncap = (b->cap == 0U) ? 4096U : b->cap * 2U;
        while (ncap < b->len + chunk.size + 1U) ncap *= 2U;
        char* p = (char*)realloc(b->data, ncap);
        if (p == NULL) return -1;
        b->data = p;
        b->cap = ncap;
    }
    if (chunk.size > 0U) memcpy(b->data + b->len, chunk.data, chunk.size);
    b->len += chunk.size;
    b->data[b->len] = '\0';
    return 0;
}

static char* query_stats(const SglangKvCacheExternalV1* api, void* ctx) {
    JsonBuf buf = {NULL, 0U, 0U};
    SglangErrorV1 err = {{0}};
    if (api->query_json(ctx, "stats", json_sink, &buf, &err) != SGLANG_KVCACHE_OK) {
        free(buf.data);
        return strdup("null");
    }
    return buf.data != NULL ? buf.data : strdup("null");
}

static int32_t test_wait_cb(void* ctx, SglangErrorV1* err) {
    AsyncSync* s = (AsyncSync*)ctx;
    (void)err;
    pthread_mutex_lock(&s->mu);
    s->wait_called += 1;
    pthread_mutex_unlock(&s->mu);
    return SGLANG_KVCACHE_OK;
}

static void test_done_cb(void* ctx, int32_t status, uint32_t completed) {
    AsyncSync* s = (AsyncSync*)ctx;
    pthread_mutex_lock(&s->mu);
    s->status = status;
    s->completed = completed;
    s->done = 1;
    pthread_cond_broadcast(&s->cv);
    pthread_mutex_unlock(&s->mu);
}

static void make_key(SglangKvKeyV1* key, uint32_t seed) {
    for (uint32_t i = 0U; i < SGLANG_KVCACHE_KEY_BYTES; ++i) {
        key->bytes[i] = (uint8_t)(((seed * 131U) + (i * 17U) + 0x5AU) & 0xFFU);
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

static int store_pages(const SglangKvCacheExternalV1* api, void* ctx, const SglangKvKeyV1* keys,
                       const uint8_t* buf, uint32_t count, int use_wait, int* wait_hits) {
    AsyncSync sync = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, 0, -1, 0U, 0};
    SglangKvStoreReqV1 req = {
        keys, buf, count, PAGE_BYTES, use_wait ? test_wait_cb : NULL, use_wait ? &sync : NULL,
    };
    SglangErrorV1 err = {{0}};
    int32_t rc = api->store_async(ctx, &req, test_done_cb, &sync, &err);
    if (rc != SGLANG_KVCACHE_OK) {
        fprintf(stderr, "store_async rc=%d err=%s\n", rc, err.message);
        return -1;
    }
    rc = api->drain(ctx, 30000U, &err);
    if (rc != SGLANG_KVCACHE_OK) {
        fprintf(stderr, "drain rc=%d err=%s\n", rc, err.message);
        return -1;
    }
    pthread_mutex_lock(&sync.mu);
    while (!sync.done) pthread_cond_wait(&sync.cv, &sync.mu);
    int32_t st = sync.status;
    int wh = sync.wait_called;
    pthread_mutex_unlock(&sync.mu);
    if (wait_hits != NULL) *wait_hits = wh;
    return st == SGLANG_KVCACHE_OK ? 0 : -1;
}

typedef struct {
    void* dl;
    const SglangPluginV2* desc;
    void* inst;
    const SglangKvCacheExternalV1* api;
    void* ctx;
} LoadedPlugin;

static int open_plugin(const char* so_path, int argc, const char* const* argv, LoadedPlugin* out) {
    memset(out, 0, sizeof(*out));
    out->dl = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (out->dl == NULL) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return -1;
    }
    const SglangPluginV2* (*entry)(void) = NULL;
    *(void**)(&entry) = dlsym(out->dl, "sglang_plugin_v2");
    if (entry == NULL) {
        fprintf(stderr, "dlsym failed: %s\n", dlerror());
        return -1;
    }
    out->desc = entry();
    SglangPluginArgsV1 pargs = {argc, argv};
    SglangErrorV1 err = {{0}};
    if (out->desc->validate_args(&pargs, &err) != 0) {
        fprintf(stderr, "validate_args failed: %s\n", err.message);
        return -1;
    }
    if (out->desc->start(NULL, &pargs, &out->inst, &err) != 0) {
        fprintf(stderr, "start failed: %s\n", err.message);
        return -1;
    }
    if (out->desc->activate(out->inst, &err) != 0) {
        fprintf(stderr, "activate failed: %s\n", err.message);
        return -1;
    }
    SglangCapabilityV1 cap = {NULL, NULL};
    if (out->desc->get_capability(out->inst, SGLANG_KVCACHE_EXTERNAL_CAPABILITY, &cap, &err) != 0) {
        fprintf(stderr, "get_capability failed: %s\n", err.message);
        return -1;
    }
    out->api = (const SglangKvCacheExternalV1*)cap.api;
    out->ctx = cap.context;
    return 0;
}

static int close_plugin(LoadedPlugin* p) {
    SglangErrorV1 err = {{0}};
    if (p->desc != NULL && p->inst != NULL) {
        p->desc->quiesce(p->inst, &err);
        p->desc->stop(p->inst, &err);
    }
    if (p->dl != NULL) dlclose(p->dl);
    return 0;
}
"""

PROBE_C_PART2 = r"""
static int cmd_disabled(LoadedPlugin* p) {
    SglangKvCacheInfoV1 info = {0};
    p->api->info(p->ctx, &info);
    SglangKvKeyV1 key;
    make_key(&key, 1U);
    uint8_t dummy[16] = {0};
    SglangKvStoreReqV1 sreq = {&key, dummy, 1U, 16U, NULL, NULL};
    SglangKvLoadReqV1 lreq = {&key, dummy, 1U, 16U, 1000U, 0U};
    uint32_t loaded = 99U;
    uint32_t hint = 99U;
    SglangErrorV1 err = {{0}};
    int32_t rc_store = p->api->store_async(p->ctx, &sreq, NULL, NULL, &err);
    int32_t rc_load = p->api->load_sync(p->ctx, &lreq, &loaded, &err);
    int32_t rc_clear = p->api->clear(p->ctx, &err);
    p->api->lookup_prefix_hint(p->ctx, &key, 1U, &hint);
    char* stats = query_stats(p->api, p->ctx);
    printf("{\"plugin_ready\":%d,\"api_ready\":%d,\"enabled\":%d,\"info_ready\":%d,"
           "\"rc_store\":%d,\"rc_load\":%d,\"rc_clear\":%d,\"hint\":%u,\"loaded\":%u,"
           "\"stats\":%s}\n",
           p->desc->ready(p->inst), p->api->ready(p->ctx), info.enabled, info.ready,
           rc_store, rc_load, rc_clear, hint, loaded, stats);
    free(stats);
    return 0;
}

static char* wait_l1_empty(const SglangKvCacheExternalV1* api, void* ctx, int max_ms) {
    char* st = NULL;
    struct timespec ts = {0, 10000000L};
    for (int elapsed = 0; elapsed <= max_ms; elapsed += 10) {
        free(st);
        st = query_stats(api, ctx);
        if (st != NULL && strstr(st, "\"l1_used_bytes\":0") != NULL) return st;
        nanosleep(&ts, NULL);
    }
    return st != NULL ? st : strdup("null");
}

static int cmd_default_cap(LoadedPlugin* p) {
    SglangKvCacheInfoV1 info = {0};
    p->api->info(p->ctx, &info);
    char* st0 = query_stats(p->api, p->ctx);
    SglangKvKeyV1 keys[2];
    uint8_t* src = (uint8_t*)malloc(2U * PAGE_BYTES);
    uint8_t* dst = (uint8_t*)calloc(2U, PAGE_BYTES);
    for (uint32_t i = 0U; i < 2U; ++i) {
        make_key(&keys[i], 100U + i);
        fill_page(src + ((size_t)i * PAGE_BYTES), 100U + i);
    }
    if (store_pages(p->api, p->ctx, keys, src, 2U, 0, NULL) != 0) return 2;
    char* st1 = wait_l1_empty(p->api, p->ctx, 5000);
    uint32_t loaded = 0U;
    SglangKvLoadReqV1 lreq = {keys, dst, 2U, PAGE_BYTES, 15000U, 0U};
    SglangErrorV1 err = {{0}};
    int32_t rc = p->api->load_sync(p->ctx, &lreq, &loaded, &err);
    int exact = (rc == SGLANG_KVCACHE_OK && loaded == 2U && memcmp(src, dst, 2U * PAGE_BYTES) == 0);
    char* st2 = query_stats(p->api, p->ctx);
    printf("{\"enabled\":%d,\"ready\":%d,\"page_bytes\":%u,"
           "\"disk_capacity_bytes\":%llu,\"staging_capacity_bytes\":%llu,"
           "\"exact\":%d,\"loaded\":%u,\"before\":%s,\"after_store\":%s,\"after_load\":%s}\n",
           info.enabled, info.ready, info.page_bytes,
           (unsigned long long)info.disk_capacity_bytes,
           (unsigned long long)info.staging_capacity_bytes,
           exact, loaded, st0, st1, st2);
    free(st0); free(st1); free(st2); free(src); free(dst);
    return 0;
}

static int cmd_roundtrip_clear(LoadedPlugin* p) {
    const uint32_t n = 4U;
    SglangKvKeyV1 keys[4];
    uint8_t* src = (uint8_t*)malloc((size_t)n * PAGE_BYTES);
    uint8_t* dst_sync = (uint8_t*)calloc((size_t)n, PAGE_BYTES);
    uint8_t* dst_async = (uint8_t*)calloc((size_t)n, PAGE_BYTES);
    for (uint32_t i = 0U; i < n; ++i) {
        make_key(&keys[i], 200U + i);
        fill_page(src + ((size_t)i * PAGE_BYTES), 200U + i);
    }
    uint32_t hint_before = 99U;
    p->api->lookup_prefix_hint(p->ctx, keys, n, &hint_before);
    int wait_hits = 0;
    if (store_pages(p->api, p->ctx, keys, src, n, 1, &wait_hits) != 0) return 2;
    uint32_t hint_after = 0U;
    p->api->lookup_prefix_hint(p->ctx, keys, n, &hint_after);
    char* st_store = wait_l1_empty(p->api, p->ctx, 5000);
    uint32_t loaded_sync = 0U;
    SglangKvLoadReqV1 lreq = {keys, dst_sync, n, PAGE_BYTES, 15000U, 0U};
    SglangErrorV1 err = {{0}};
    int32_t rc_sync = p->api->load_sync(p->ctx, &lreq, &loaded_sync, &err);
    int exact_sync = (rc_sync == SGLANG_KVCACHE_OK && loaded_sync == n &&
                      memcmp(src, dst_sync, (size_t)n * PAGE_BYTES) == 0);
    AsyncSync async_s = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, 0, -1, 0U, 0};
    SglangKvLoadReqV1 areq = {keys, dst_async, n, PAGE_BYTES, 15000U, 0U};
    int32_t rc_asub = p->api->load_async(p->ctx, &areq, test_done_cb, &async_s, &err);
    p->api->drain(p->ctx, 15000U, &err);
    pthread_mutex_lock(&async_s.mu);
    while (rc_asub == SGLANG_KVCACHE_OK && !async_s.done) {
        pthread_cond_wait(&async_s.cv, &async_s.mu);
    }
    int exact_async = (rc_asub == SGLANG_KVCACHE_OK && async_s.status == SGLANG_KVCACHE_OK &&
                       async_s.completed == n &&
                       memcmp(src, dst_async, (size_t)n * PAGE_BYTES) == 0);
    pthread_mutex_unlock(&async_s.mu);
    char* st_load = query_stats(p->api, p->ctx);
    int32_t rc_clear = p->api->clear(p->ctx, &err);
    uint32_t hint_cleared = 99U;
    p->api->lookup_prefix_hint(p->ctx, keys, n, &hint_cleared);
    uint32_t loaded_cleared = 99U;
    int32_t rc_load_cleared = p->api->load_sync(p->ctx, &lreq, &loaded_cleared, &err);
    char* st_clear = query_stats(p->api, p->ctx);
    printf("{\"hint_before\":%u,\"wait_hits\":%d,\"hint_after\":%u,"
           "\"exact_sync\":%d,\"exact_async\":%d,\"rc_clear\":%d,"
           "\"hint_cleared\":%u,\"rc_load_cleared\":%d,\"loaded_cleared\":%u,"
           "\"st_store\":%s,\"st_load\":%s,\"st_clear\":%s}\n",
           hint_before, wait_hits, hint_after, exact_sync, exact_async, rc_clear,
           hint_cleared, rc_load_cleared, loaded_cleared, st_store, st_load, st_clear);
    free(st_store); free(st_load); free(st_clear);
    free(src); free(dst_sync); free(dst_async);
    return 0;
}

static long long parse_json_ll(const char* json, const char* key) {
    const char* p = strstr(json, key);
    if (p == NULL) return -1;
    p += strlen(key);
    return strtoll(p, NULL, 10);
}

static char* wait_l2_bounded(const SglangKvCacheExternalV1* api, void* ctx, long long max_bytes,
                             int max_ms) {
    char* st = NULL;
    struct timespec ts = {0, 100000000L};
    for (int elapsed = 0; elapsed <= max_ms; elapsed += 100) {
        free(st);
        st = query_stats(api, ctx);
        if (st != NULL) {
            long long l1 = parse_json_ll(st, "\"l1_used_bytes\":");
            long long l2 = parse_json_ll(st, "\"l2_used_bytes\":");
            if (l1 == 0 && l2 > 0 && l2 <= max_bytes) return st;
        }
        nanosleep(&ts, NULL);
    }
    return st != NULL ? st : strdup("null");
}

static int cmd_lru(LoadedPlugin* p) {
    const uint32_t n = 16U;
    SglangKvKeyV1 keys[16];
    uint8_t* src = (uint8_t*)malloc((size_t)n * PAGE_BYTES);
    uint8_t* dst = (uint8_t*)calloc(1U, PAGE_BYTES);
    for (uint32_t i = 0U; i < n; ++i) {
        make_key(&keys[i], 400U + i);
        fill_page(src + ((size_t)i * PAGE_BYTES), 400U + i);
        if (store_pages(p->api, p->ctx, &keys[i], src + ((size_t)i * PAGE_BYTES), 1U, 0, NULL) != 0)
            return 2;
        free(wait_l1_empty(p->api, p->ctx, 5000));
    }
    char* st = wait_l2_bounded(p->api, p->ctx, 2300000LL, 8000);
    SglangErrorV1 err = {{0}};
    int32_t oldest_rc[2] = {0, 0};
    for (uint32_t i = 0U; i < 2U; ++i) {
        uint32_t loaded = 0U;
        SglangKvLoadReqV1 lreq = {&keys[i], dst, 1U, PAGE_BYTES, 15000U, 0U};
        oldest_rc[i] = p->api->load_sync(p->ctx, &lreq, &loaded, &err);
    }
    int newest_exact[2] = {0, 0};
    for (uint32_t i = 0U; i < 2U; ++i) {
        uint32_t idx = n - 2U + i;
        uint32_t loaded = 0U;
        memset(dst, 0, PAGE_BYTES);
        SglangKvLoadReqV1 lreq = {&keys[idx], dst, 1U, PAGE_BYTES, 15000U, 0U};
        int32_t rc = p->api->load_sync(p->ctx, &lreq, &loaded, &err);
        newest_exact[i] = (rc == SGLANG_KVCACHE_OK && loaded == 1U &&
                           memcmp(src + ((size_t)idx * PAGE_BYTES), dst, PAGE_BYTES) == 0);
    }
    char* st_after = query_stats(p->api, p->ctx);
    printf("{\"oldest_rc\":[%d,%d],\"newest_exact\":[%d,%d],"
           "\"after_writes\":%s,\"after_reads\":%s}\n",
           oldest_rc[0], oldest_rc[1], newest_exact[0], newest_exact[1], st, st_after);
    free(st); free(st_after); free(src); free(dst);
    return 0;
}

static int cmd_write_one(LoadedPlugin* p) {
    SglangKvKeyV1 key;
    make_key(&key, 777U);
    uint8_t* src = (uint8_t*)malloc(PAGE_BYTES);
    uint8_t* dst = (uint8_t*)calloc(1U, PAGE_BYTES);
    fill_page(src, 777U);
    if (store_pages(p->api, p->ctx, &key, src, 1U, 0, NULL) != 0) return 2;
    uint32_t hint = 0U;
    p->api->lookup_prefix_hint(p->ctx, &key, 1U, &hint);
    uint32_t loaded = 0U;
    SglangKvLoadReqV1 lreq = {&key, dst, 1U, PAGE_BYTES, 15000U, 0U};
    SglangErrorV1 err = {{0}};
    int32_t rc = p->api->load_sync(p->ctx, &lreq, &loaded, &err);
    int exact = (rc == SGLANG_KVCACHE_OK && loaded == 1U && memcmp(src, dst, PAGE_BYTES) == 0);
    char* st = query_stats(p->api, p->ctx);
    printf("{\"hint\":%u,\"exact\":%d,\"stats\":%s}\n", hint, exact, st);
    free(st); free(src); free(dst);
    return 0;
}

static int cmd_check_one(LoadedPlugin* p) {
    SglangKvKeyV1 key;
    make_key(&key, 777U);
    uint8_t* dst = (uint8_t*)calloc(1U, PAGE_BYTES);
    uint32_t hint = 99U;
    p->api->lookup_prefix_hint(p->ctx, &key, 1U, &hint);
    uint32_t loaded = 99U;
    SglangKvLoadReqV1 lreq = {&key, dst, 1U, PAGE_BYTES, 15000U, 0U};
    SglangErrorV1 err = {{0}};
    int32_t rc = p->api->load_sync(p->ctx, &lreq, &loaded, &err);
    char* st = query_stats(p->api, p->ctx);
    printf("{\"hint\":%u,\"rc\":%d,\"loaded\":%u,\"stats\":%s}\n", hint, rc, loaded, st);
    free(st); free(dst);
    return 0;
}

static int cmd_hold(LoadedPlugin* p) {
    SglangKvKeyV1 key;
    make_key(&key, 888U);
    uint8_t* src = (uint8_t*)malloc(PAGE_BYTES);
    fill_page(src, 888U);
    if (store_pages(p->api, p->ctx, &key, src, 1U, 0, NULL) != 0) return 2;
    free(src);
    char* st = query_stats(p->api, p->ctx);
    printf("{\"owner_pid\":%ld,\"stats\":%s}\n", (long)getpid(), st);
    fflush(stdout);
    free(st);
    for (;;) pause();
}

int main(int argc, const char* const* argv) {
    if (argc < 3) return 1;
    const char* so_path = argv[1];
    const char* mode = argv[2];
    LoadedPlugin p;
    if (open_plugin(so_path, argc - 3, argv + 3, &p) != 0) return 10;
    int rc = 1;
    if (strcmp(mode, "disabled") == 0) rc = cmd_disabled(&p);
    else if (strcmp(mode, "default_cap") == 0) rc = cmd_default_cap(&p);
    else if (strcmp(mode, "roundtrip_clear") == 0) rc = cmd_roundtrip_clear(&p);
    else if (strcmp(mode, "lru") == 0) rc = cmd_lru(&p);
    else if (strcmp(mode, "write_one") == 0) rc = cmd_write_one(&p);
    else if (strcmp(mode, "check_one") == 0) rc = cmd_check_one(&p);
    else if (strcmp(mode, "hold") == 0) rc = cmd_hold(&p);
    close_plugin(&p);
    return rc;
}
"""


@pytest.fixture(scope="module")
def kvcache_probe_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    build_dir = tmp_path_factory.mktemp("kvcache_lmcache_probe")
    src = build_dir / "probe_kvcache.c"
    exe = build_dir / "probe_kvcache"
    src.write_text(PROBE_C_PART1 + PROBE_C_PART2, encoding="utf-8")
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
    assert "delete_l1_keys" in bridge_text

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


def test_lmcache_disable_starts_cleanly_without_spawning(kvcache_probe_binary: Path) -> None:
    so = _require_kvcache_so()
    with _short_disk_dir() as disk_root:
        proc = _run(
            [
                kvcache_probe_binary,
                so,
                "disabled",
                "--lmcache-disable",
                "--lmcache-disk-dir",
                disk_root,
            ]
        )
        data: dict[str, Any] = json.loads(proc.stdout.strip())
        assert data["plugin_ready"] == 1
        assert data["api_ready"] == 0
        assert data["enabled"] == 0
        assert data["info_ready"] == 0
        assert data["rc_store"] == KVCACHE_STATUS_DISABLED
        assert data["rc_load"] == KVCACHE_STATUS_DISABLED
        assert data["rc_clear"] == KVCACHE_STATUS_OK
        assert data["hint"] == 0
        assert data["stats"]["daemon_pid"] == -1
        assert data["stats"]["session_dir"] == ""
        assert list(Path(disk_root).glob("sglang-lmcache-*")) == []


def test_default_disk_cap_zero_dram_and_clean_stop_teardown(kvcache_probe_binary: Path) -> None:
    so = _require_kvcache_so()
    if not DEFAULT_DISK_ROOT.is_dir():
        pytest.skip(f"Default disk root missing: {DEFAULT_DISK_ROOT}")
    st_before = os.statvfs(DEFAULT_DISK_ROOT)
    expected_half = (st_before.f_bavail * st_before.f_frsize // 2) // ALIGN_BYTES * ALIGN_BYTES
    proc = _run(
        [
            kvcache_probe_binary,
            so,
            "default_cap",
            "--lmcache-staging-gb",
            STAGING_GB,
        ]
    )
    data: dict[str, Any] = json.loads(proc.stdout.strip())
    assert data["enabled"] == 1
    assert data["ready"] == 1
    assert data["page_bytes"] == PAGE_BYTES
    assert data["exact"] == 1
    assert data["loaded"] == DEFAULT_CAP_PAGES

    disk_cap = int(data["disk_capacity_bytes"])
    tol = max(int(expected_half * DEFAULT_CAP_REL_TOL), DEFAULT_CAP_ABS_TOL)
    assert abs(disk_cap - expected_half) <= tol, (
        f"disk_cap={disk_cap} vs expected_half={expected_half} (tol={tol})"
    )

    session_dir = str(data["before"]["session_dir"])
    assert session_dir.startswith(f"{DEFAULT_DISK_ROOT}/sglang-lmcache-")
    daemon_pid = int(data["before"]["daemon_pid"])
    assert daemon_pid > 1

    assert data["after_store"]["daemon"]["l1_used_bytes"] == 0
    assert data["after_store"]["daemon"]["l2_used_bytes"] >= 2 * PAGE_BYTES
    assert data["after_load"]["daemon"]["l1_used_bytes"] == 0

    assert _wait_pid_dead(daemon_pid)
    assert not Path(session_dir).exists()
    assert not _session_shm_path(session_dir).exists()


def test_roundtrip_odirect_lookup_and_clear_invalidation(kvcache_probe_binary: Path) -> None:
    so = _require_kvcache_so()
    with _short_disk_dir() as disk_root:
        proc = _run(
            [
                kvcache_probe_binary,
                so,
                "roundtrip_clear",
                "--lmcache-disk-dir",
                disk_root,
                "--lmcache-staging-gb",
                STAGING_GB,
            ]
        )
        data: dict[str, Any] = json.loads(proc.stdout.strip())
        assert data["hint_before"] == 0
        assert data["wait_hits"] == 1
        assert data["hint_after"] == ROUNDTRIP_PAGES
        assert data["exact_sync"] == 1
        assert data["exact_async"] == 1
        assert data["st_store"]["daemon"]["l1_used_bytes"] == 0
        assert data["st_store"]["daemon"]["l2_used_bytes"] >= ROUNDTRIP_PAGES * PAGE_BYTES
        assert data["st_load"]["daemon"]["l1_used_bytes"] == 0

        assert data["rc_clear"] == KVCACHE_STATUS_OK
        assert data["hint_cleared"] == 0
        assert data["rc_load_cleared"] == KVCACHE_STATUS_NOT_FOUND
        assert data["loaded_cleared"] == 0
        assert data["st_clear"]["salt_gen"] == EXPECTED_CLEAR_SALT_GEN
        assert data["st_clear"]["daemon"]["salt_gen"] == EXPECTED_CLEAR_SALT_GEN
        assert data["st_clear"]["daemon"]["l1_used_bytes"] == 0

        session_dir = str(data["st_store"]["session_dir"])
        assert not Path(session_dir).exists()
        assert not _session_shm_path(session_dir).exists()


def test_l2_lru_eviction_under_small_disk_cap(kvcache_probe_binary: Path) -> None:
    so = _require_kvcache_so()
    with _short_disk_dir() as disk_root:
        proc = _run(
            [
                kvcache_probe_binary,
                so,
                "lru",
                "--lmcache-disk-dir",
                disk_root,
                "--lmcache-disk-gb",
                LRU_DISK_GB,
                "--lmcache-staging-gb",
                STAGING_GB,
            ]
        )
        data: dict[str, Any] = json.loads(proc.stdout.strip())
        l2_used = int(data["after_writes"]["daemon"]["l2_used_bytes"])
        assert data["after_writes"]["daemon"]["l1_used_bytes"] == 0
        assert data["after_reads"]["daemon"]["l1_used_bytes"] == 0
        assert 0 < l2_used <= LRU_CAP_MAX_BYTES, f"L2 usage exceeded cap: {l2_used}"
        assert l2_used < LRU_STORE_PAGES * PAGE_BYTES
        assert data["oldest_rc"] == [KVCACHE_STATUS_NOT_FOUND, KVCACHE_STATUS_NOT_FOUND]
        assert data["newest_exact"] == [1, 1]


def test_no_cross_restart_reuse(kvcache_probe_binary: Path) -> None:
    so = _require_kvcache_so()
    with _short_disk_dir() as disk_root:
        args = [
            "--lmcache-disk-dir",
            disk_root,
            "--lmcache-staging-gb",
            STAGING_GB,
        ]
        p1 = _run([kvcache_probe_binary, so, "write_one", *args])
        d1: dict[str, Any] = json.loads(p1.stdout.strip())
        assert d1["hint"] == 1
        assert d1["exact"] == 1
        s1 = str(d1["stats"]["session_dir"])
        assert not Path(s1).exists()

        p2 = _run([kvcache_probe_binary, so, "check_one", *args])
        d2: dict[str, Any] = json.loads(p2.stdout.strip())
        assert d2["hint"] == 0
        assert d2["rc"] == KVCACHE_STATUS_NOT_FOUND
        assert d2["loaded"] == 0
        assert d2["stats"]["session_dir"] != s1
        assert not Path(str(d2["stats"]["session_dir"])).exists()


def test_sigkill_crash_recovery_pdeathsig_and_orphan_sweep(kvcache_probe_binary: Path) -> None:
    so = _require_kvcache_so()
    with _short_disk_dir() as disk_root:
        args = [
            "--lmcache-disk-dir",
            disk_root,
            "--lmcache-staging-gb",
            STAGING_GB,
        ]
        proc = TOOL_PROCESS.start_executable(
            [str(kvcache_probe_binary), str(so), "hold", *args],
            cwd=ROOT,
            stdout=TOOL_PROCESS.subprocess.PIPE,
            stderr=TOOL_PROCESS.subprocess.PIPE,
            text=True,
        )
        daemon_pid = -1
        session_dir = ""
        try:
            assert proc.stdout is not None
            line = proc.stdout.readline()
            assert line, f"hold exited early: stderr={proc.stderr.read() if proc.stderr else ''}"
            info: dict[str, Any] = json.loads(line.strip())
            daemon_pid = int(info["stats"]["daemon_pid"])
            session_dir = str(info["stats"]["session_dir"])
            assert daemon_pid > 1
            assert Path(session_dir).is_dir()
            assert (Path(session_dir).stat().st_mode & 0o777) == SESSION_DIR_MODE
            assert _pid_alive(daemon_pid)

            proc.send_signal(signal.SIGKILL)
            proc.wait(timeout=10)
            assert _wait_pid_dead(daemon_pid), f"Child daemon {daemon_pid} survived SIGKILL"
            assert Path(session_dir).is_dir()

            p2 = _run([kvcache_probe_binary, so, "check_one", *args])
            d2: dict[str, Any] = json.loads(p2.stdout.strip())
            assert d2["hint"] == 0
            assert d2["rc"] == KVCACHE_STATUS_NOT_FOUND
            assert not Path(session_dir).exists(), f"Orphan dir not swept: {session_dir}"
            assert not _session_shm_path(session_dir).exists()
            assert list(Path(disk_root).glob("sglang-lmcache-*")) == []
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            if daemon_pid > 1 and _pid_alive(daemon_pid):
                with contextlib.suppress(ProcessLookupError):
                    os.kill(daemon_pid, signal.SIGKILL)
