from __future__ import annotations

import importlib.util
import json
import os
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import subprocess
    from collections.abc import Sequence
    from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
CORE_INC = ROOT / "core/include"
CORE_SOURCES = [
    ROOT / "core/src/json.cpp",
    ROOT / "core/src/utf8.cpp",
    ROOT / "core/src/plugin_sha256.cpp",
    ROOT / "core/src/plugin_runtime.cpp",
    ROOT / "core/src/plugin_lifecycle.cpp",
    ROOT / "core/src/host_runner.cpp",
]
ABI_HEADERS = [
    CORE_INC / "sglang/core/plugin_api.h",
    CORE_INC / "sglang/abi/gpu_runtime.h",
    CORE_INC / "sglang/abi/kvcache.h",
    CORE_INC / "sglang/abi/tokenizer.h",
    CORE_INC / "sglang/abi/model.h",
    CORE_INC / "sglang/abi/engine.h",
]
DEFAULT_PIXI = Path("/data1/shared/dongwu.chen/.pixi/envs/default/bin")
EXPECTED_PLUG_UNPLUG_EPOCH = 3
CYCLE_COUNT = 10
EXPECTED_DIRTY_RESET_COUNT = 2


@dataclass(frozen=True)
class PluginSpec:
    name: str
    version: str = "1.0.0"
    provides: tuple[tuple[str, str], ...] = ()
    deps: tuple[tuple[str, str, int], ...] = ()
    flags: str = "SGLANG_PLUGIN_FLAG_NONE"
    extra_struct_bytes: int = 0
    fail_validate: bool = False
    fail_start: bool = False
    fail_stop: bool = False
    fail_second_cap: bool = False
    resolve_opt_cap: str | None = None
    write_ready_file: bool = False
    check_host_in_activate: bool = False


def _load_tool_process() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "sglang_tool_process", ROOT / ".agents/checks/tool_process.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TOOL_PROCESS = _load_tool_process()


def _compiler(name: str) -> str:
    candidate = DEFAULT_PIXI / name
    return str(candidate) if candidate.is_file() else name


def _run(
    cmd: Sequence[str | Path], *, cwd: Path | None = None, check: bool = True
) -> subprocess.CompletedProcess[str]:
    result: subprocess.CompletedProcess[str] = TOOL_PROCESS.run_executable(
        [str(part) for part in cmd],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=check,
        timeout=60,
    )
    return result


def _compile_plugin(
    build_dir: Path,
    stem: str,
    source: str,
    *,
    cpp: bool = False,
    export_symbol: str = "sglang_plugin_v2",
) -> Path:
    src_path = build_dir / f"{stem}{'.cpp' if cpp else '.c'}"
    so_path = build_dir / f"lib{stem}.so"
    map_path = build_dir / f"{stem}.map"
    src_path.write_text(source, encoding="utf-8")
    map_path.write_text(f"{{ global: {export_symbol}; local: *; }};\n", encoding="utf-8")
    compiler = _compiler("g++") if cpp else _compiler("gcc")
    std_flags = ["-std=c++23", "-fno-gnu-unique"] if cpp else ["-std=c11"]
    _run(
        [
            compiler,
            *std_flags,
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{CORE_INC}",
            f"-Wl,--version-script={map_path}",
            "-Wl,--no-undefined",
            "-o",
            so_path,
            src_path,
        ]
    )
    return so_path


def _plugin_preamble(spec: PluginSpec) -> str:
    return f"""
#include "sglang/core/plugin_api.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct State {{ int id; const SglangHostV2* host; }} State;
typedef int (*ProbeFn)(void* ctx, const char* op, const char* payload);
static int g_counter = 0;
static void trace_line(const char* ev, const char* extra) {{
    const char* path = getenv("SGLANG_TEST_TRACE");
    if (path == NULL) return;
    FILE* f = fopen(path, "a");
    if (f == NULL) return;
    if (extra != NULL && extra[0] != '\\0') fprintf(f, "%s:{spec.name}:%s\\n", ev, extra);
    else fprintf(f, "%s:{spec.name}\\n", ev);
    fclose(f);
}}
static void trace_int(const char* ev, int v) {{
    char buf[32]; snprintf(buf, sizeof(buf), "%d", v); trace_line(ev, buf);
}}
static void trace_ptr(const char* ev, const void* ptr) {{
    char buf[64]; snprintf(buf, sizeof(buf), "%p", ptr); trace_line(ev, buf);
}}
static int probe_ctrl(void* ctx, const char* op, const char* payload) {{
    State* st = (State*)ctx;
    SglangErrorV1 err = {{{{0}}}};
    SglangStringV1 pl = {{payload, payload != NULL ? strlen(payload) : 0U}};
    return st->host->control(st->host->ctx, op, pl, NULL, NULL, &err);
}}
static const ProbeFn kProbeApi = probe_ctrl;
__attribute__((destructor)) static void on_unload(void) {{ trace_line("dlclose", NULL); }}
"""


def _make_standard_v2_source(spec: PluginSpec) -> str:
    prov_items = ", ".join(f'{{"{cap}", "{ver}"}}' for cap, ver in spec.provides)
    dep_items = ", ".join(f'{{"{cap}", "{rng}", {flg}U}}' for cap, rng, flg in spec.deps)
    prov_decl = (
        f"static const SglangCapabilitySpecV1 kProvides[] = {{{prov_items}}};"
        if spec.provides
        else ""
    )
    dep_decl = f"static const SglangDepV2 kDeps[] = {{{dep_items}}};" if spec.deps else ""
    validate_body = (
        "(void)args; snprintf(err->message, sizeof(err->message), "
        f'"validate rejected {spec.name}"); return -1;'
        if spec.fail_validate
        else "(void)args; (void)err; return 0;"
    )
    start_fail = (
        '(void)host; (void)inst; snprintf(err->message, sizeof(err->message), "start failed");'
        " return -1;"
        if spec.fail_start
        else ""
    )
    stop_tail = (
        'snprintf(err->message, sizeof(err->message), "stop failed"); return -1;'
        if spec.fail_stop
        else "(void)err; return 0;"
    )
    cap_fail = (
        'if (strcmp(cap_name, "test.cap2") == 0) {'
        ' snprintf(err->message, sizeof(err->message), "cap2 failed"); return -1; }'
        if spec.fail_second_cap
        else ""
    )
    opt_resolve = (
        f"SglangCapabilityV1 oc = {{0}}; "
        f'int orc = host->resolve(host->ctx, "{spec.resolve_opt_cap}", &oc, err); '
        f'trace_line("opt_resolve", orc == SGLANG_RESOLVE_FOUND ? "found" : "absent");'
        if spec.resolve_opt_cap is not None
        else ""
    )
    host_check = (
        "if (st->host->abi_version != SGLANG_PLUGIN_ABI_V2) return -1; "
        'trace_int("act_state", st->host->state(st->host->ctx)); '
        'SglangErrorV1 ce = {{0}}; SglangStringV1 em = {"", 0}; '
        'int cr = st->host->control(st->host->ctx, "status", em, NULL, NULL, &ce); '
        'trace_int("act_reent", cr);'
        if spec.check_host_in_activate
        else ""
    )
    ready_code = (
        'const char* rf = getenv("SGLANG_TEST_READY_FILE"); '
        'if (rf != NULL) { FILE* f = fopen(rf, "w"); '
        f'if (f != NULL) {{ fprintf(f, "{spec.name}:{spec.version}:%p\\n", st); fclose(f); }} }}'
        if spec.write_ready_file
        else ""
    )
    struct_size = (
        f"sizeof(SglangPluginV2) + {spec.extra_struct_bytes}U"
        if spec.extra_struct_bytes > 0
        else "sizeof(SglangPluginV2)"
    )
    return (
        _plugin_preamble(spec)
        + f"""
static int p_validate(const SglangPluginArgsV1* args, SglangErrorV1* err) {{ {validate_body} }}
static int p_start(const SglangHostV2* host, const SglangPluginArgsV1* args,
                   void** inst, SglangErrorV1* err) {{
    (void)args; (void)err; {start_fail} {opt_resolve}
    State* st = (State*)calloc(1, sizeof(State));
    if (st == NULL) return -1;
    st->id = ++g_counter; st->host = host; *inst = st;
    trace_ptr("start", st); trace_int("counter", st->id); return 0;
}}
static int p_activate(void* inst, SglangErrorV1* err) {{
    State* st = (State*)inst; (void)st; (void)err;
    trace_line("activate", NULL); {host_check} {ready_code} return 0;
}}
static int p_quiesce(void* inst, SglangErrorV1* err) {{
    (void)inst; (void)err; trace_line("quiesce", NULL); return 0;
}}
static int p_stop(void* inst, SglangErrorV1* err) {{
    trace_line("stop", NULL); free(inst); {stop_tail}
}}
static int p_ready(void* inst) {{ return inst != NULL ? 1 : 0; }}
static int p_get_cap(void* inst, const char* cap_name, SglangCapabilityV1* out,
                     SglangErrorV1* err) {{
    (void)cap_name; (void)err; {cap_fail}
    out->api = &kProbeApi; out->context = inst; return 0;
}}
{prov_decl}
{dep_decl}
static const SglangPluginV2 kDesc = {{
    SGLANG_PLUGIN_ABI_V2, (uint32_t)({struct_size}), "{spec.name}", "{spec.version}",
    {spec.flags}, {"kDeps" if spec.deps else "NULL"}, {len(spec.deps)}U,
    {"kProvides" if spec.provides else "NULL"}, {len(spec.provides)}U,
    "usage:{spec.name}\\n", p_validate, p_start, p_activate, p_quiesce, p_stop, p_ready, p_get_cap,
}};
const SglangPluginV2* sglang_plugin_v2(void) {{ return &kDesc; }}
"""
    )


def _std(tmp_path: Path, stem: str, spec: PluginSpec) -> Path:
    return _compile_plugin(tmp_path, stem, _make_standard_v2_source(spec))


DRIVER_CPP = r"""
#include "sglang/core/plugin_runtime.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <poll.h>
#include <string>
namespace {
using ProbeFn = int (*)(void*, const char*, const char*);
std::size_t count_open_fds() {
    std::size_t n = 0;
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
        (void)entry;
        ++n;
    }
    return n;
}
void mark_trace(const char* marker) {
    if (const char* path = std::getenv("SGLANG_TEST_TRACE"); path != nullptr) {
        std::ofstream f(path, std::ios::app);
        f << marker << "\n";
    }
}
int run_load_stop(const std::string& manifest) {
    sglang::core::PluginRuntime rt;
    rt.load(manifest, {});
    std::cout << rt.status_json() << "\n";
    rt.quiesce();
    rt.stop();
    mark_trace("AFTER_STOP");
    pollfd pfd{rt.failure_fd(), POLLIN, 0};
    const int has_fail = poll(&pfd, 1, 0) > 0 ? 1 : 0;
    std::cout << "FAIL_FD=" << has_fail << " MSG=" << rt.failure_message().value_or("") << "\n";
    return 0;
}
int run_plug_unplug(const std::string& base_so, const std::string& mid_so) {
    sglang::core::PluginRuntime rt;
    sglang::core::ControlResult res;
    if (rt.control({"plug", std::string(R"({"path":")") + base_so + R"("})"}, res) != 0) return 2;
    if (rt.control({"plug", std::string(R"({"path":")") + mid_so + R"("})"}, res) != 0) return 3;
    if (rt.control({"unplug", R"({"name":"base","cascade":false})"}, res) != SGLANG_CONTROL_BUSY)
        return 4;
    if (rt.control({"unplug", R"({"name":"base","cascade":true})"}, res) != 0) return 5;
    std::cout << res.response << "\n";
    return 0;
}
int run_reload_flow(const std::string& m1, const std::string& m2, const std::string& m_bad_val,
                    const std::string& m_bad_start) {
    sglang::core::PluginRuntime rt;
    rt.load(m1, {});
    std::cout << "E1=" << rt.epoch() << " READY=" << rt.ready() << "\n";
    rt.reload_manifest(m2);
    std::cout << "E2=" << rt.epoch() << " JSON2=" << rt.status_json() << "\n";
    bool val_failed = false;
    try { rt.reload_manifest(m_bad_val); } catch (const std::exception&) { val_failed = true; }
    if (!val_failed || rt.epoch() != 2 || !rt.ready()) return 10;
    bool start_failed = false;
    try { rt.reload_manifest(m_bad_start); } catch (const std::exception&) { start_failed = true; }
    if (!start_failed || rt.epoch() != 2 || !rt.ready()) return 11;
    std::cout << "AFTER_RB=" << rt.status_json() << "\n";
    rt.quiesce(); rt.stop();
    return 0;
}
int run_two_step_reload(const std::string& m1, const std::string& m2, int expect_fail) {
    sglang::core::PluginRuntime rt;
    rt.load(m1, {});
    bool failed = false;
    try { rt.reload_manifest(m2); } catch (const std::exception&) { failed = true; }
    if (static_cast<int>(failed) != expect_fail) return 30;
    std::cout << "CAP1=" << (rt.resolve("test.cap1").has_value() ? 1 : 0)
              << " STATUS=" << rt.status_json() << "\n";
    rt.quiesce(); rt.stop();
    return 0;
}
int run_inplace_replace_reload(const std::string& manifest, const std::string& target_so,
                               const std::string& replacement_so, int expect_fail) {
    sglang::core::PluginRuntime rt;
    rt.load(manifest, {});
    std::filesystem::rename(replacement_so, target_so);
    bool failed = false;
    try { rt.reload_manifest(); } catch (const std::exception&) { failed = true; }
    if (static_cast<int>(failed) != expect_fail) return 31;
    std::cout << "BASE_CAP=" << (rt.resolve("test.base").has_value() ? 1 : 0)
              << " STATUS=" << rt.status_json() << "\n";
    rt.quiesce(); rt.stop();
    mark_trace("AFTER_STOP");
    return 0;
}
int run_host_safety(const std::string& m1, const std::string& m2) {
    sglang::core::PluginRuntime rt;
    rt.load(m1, {});
    const auto cap = rt.resolve("test.self");
    if (!cap) return 40;
    const auto fn = *static_cast<const ProbeFn*>(cap->api);
    if (fn(cap->context, "status", "") != SGLANG_CONTROL_OK) return 41;
    if (fn(cap->context, "unplug", R"({"name":"self","cascade":true})") != SGLANG_CONTROL_BUSY)
        return 42;
    const std::string pl = std::string(R"({"manifest":")") + m2 + R"("})";
    if (fn(cap->context, "reload", pl.c_str()) != SGLANG_CONTROL_BUSY) return 43;
    const std::string apl = std::string(R"({"manifest":")") + m2 + R"(","async":true})";
    if (fn(cap->context, "reload", apl.c_str()) != SGLANG_CONTROL_OK) return 44;
    rt.drain_control_queue();
    std::cout << "AFTER_ASYNC=" << rt.status_json() << "\n";
    rt.quiesce(); rt.stop();
    return 0;
}
int run_cycles(const std::string& manifest, int count) {
    sglang::core::PluginRuntime rt;
    const auto before = count_open_fds();
    for (int i = 0; i < count; ++i) {
        rt.load(manifest, {});
        if (!rt.ready()) return 20;
        rt.quiesce(); rt.stop();
    }
    const auto after = count_open_fds();
    std::cout << "FD_BEFORE=" << before << " FD_AFTER=" << after << "\n";
    return before == after ? 0 : 21;
}
}
int main(int argc, const char* const* argv) {
    if (argc < 2) return 1;
    const std::string mode = argv[1];
    try {
        if (mode == "host") return sglang::core::run_dynamic_host(argc - 1, argv + 1);
        if (mode == "load_stop" && argc == 3) return run_load_stop(argv[2]);
        if (mode == "plug_unplug" && argc == 4) return run_plug_unplug(argv[2], argv[3]);
        if (mode == "reload" && argc == 6)
            return run_reload_flow(argv[2], argv[3], argv[4], argv[5]);
        if (mode == "two_reload" && argc == 5)
            return run_two_step_reload(argv[2], argv[3], std::stoi(argv[4]));
        if (mode == "inplace_replace" && argc == 6)
            return run_inplace_replace_reload(argv[2], argv[3], argv[4], std::stoi(argv[5]));
        if (mode == "host_safety" && argc == 4) return run_host_safety(argv[2], argv[3]);
        if (mode == "cycles" && argc == 4) return run_cycles(argv[2], std::stoi(argv[3]));
    } catch (const std::exception& e) {
        std::cerr << "ERR:" << e.what() << "\n";
        return 99;
    }
    return 1;
}
"""


@pytest.fixture(scope="module")
def driver_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    build_dir = tmp_path_factory.mktemp("v2_runtime_driver")
    src = build_dir / "driver.cpp"
    exe = build_dir / "v2_driver"
    src.write_text(DRIVER_CPP, encoding="utf-8")
    _run(
        [
            _compiler("g++"),
            "-std=c++23",
            "-O1",
            "-fPIC",
            "-fno-gnu-unique",
            f"-I{CORE_INC}",
            "-o",
            exe,
            src,
            *CORE_SOURCES,
            "-ldl",
            "-lpthread",
        ]
    )
    return exe


def _manifest(path: Path, paths: Sequence[Path]) -> Path:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"plugins": [{"path": str(p)} for p in paths]}), encoding="utf-8")
    tmp.replace(path)
    return path


def _read_trace(trace_path: Path) -> list[str]:
    if not trace_path.exists():
        return []
    return [line for line in trace_path.read_text(encoding="utf-8").splitlines() if line]


def test_c11_abi_headers_compile_cleanly(tmp_path: Path) -> None:
    gcc = _compiler("gcc")
    for header in ABI_HEADERS:
        _run(
            [
                gcc,
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pedantic",
                f"-I{CORE_INC}",
                "-x",
                "c",
                "-fsyntax-only",
                header,
            ]
        )
    probe = tmp_path / "abi_probe.c"
    probe.write_text(
        """
#include "sglang/abi/engine.h"
#include "sglang/abi/gpu_runtime.h"
#include "sglang/abi/kvcache.h"
#include "sglang/abi/model.h"
#include "sglang/abi/tokenizer.h"
#include "sglang/core/plugin_api.h"
size_t abi_probe_sizes(void) {
    SglangPluginV2 p = {0}; SglangHostV2 h = {0}; SglangGpuRuntimeV2 g = {0};
    SglangGpuCommV2 c = {0}; SglangTokenizerV2 t = {0}; SglangModelV2 m = {0};
    SglangEngineV2 e = {0}; SglangKvCacheExternalV1 k = {0}; SglangKvCacheInfoV1 ki = {0};
    SglangKvKeyV1 kk = {{0}}; SglangKvStoreReqV1 ks = {0}; SglangKvLoadReqV1 kl = {0};
    SglangModelKvStagingV2 ms = {0};
    uint32_t flags = SGLANG_GPU_AR_FORCE_NCCL | SGLANG_GPU_GRAPH_FLAG_FUSED
                     | SGLANG_MODEL_REQ_FLAG_EAGER | SGLANG_MODEL_CHAT_FLAG_WITH_RETENTION;
    return sizeof(p) + sizeof(h) + sizeof(g) + sizeof(c) + sizeof(t) + sizeof(m) + sizeof(e)
           + sizeof(k) + sizeof(ki) + sizeof(kk) + sizeof(ks) + sizeof(kl) + sizeof(ms)
           + (size_t)SGLANG_GPU_ARENA_ALIGNMENT + (size_t)flags
           + (size_t)SGLANG_KVCACHE_KEY_BYTES + (size_t)SGLANG_KVCACHE_NOT_FOUND
           + (size_t)(m.constraint_release != NULL)
           + (size_t)(m.kv_staging_acquire != NULL)
           + (size_t)(m.kv_transfer_wait != NULL)
           + (size_t)(k.lookup_prefix_hint != NULL);
}
""",
        encoding="utf-8",
    )
    _run(
        [
            gcc,
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            f"-I{CORE_INC}",
            "-c",
            probe,
            "-o",
            tmp_path / "abi_probe.o",
        ]
    )


def test_topo_start_and_strict_reverse_dlclose_order(
    driver_binary: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _std(tmp_path, "base", PluginSpec("base", "1.2.0", provides=(("test.base", "1.2.0"),)))
    mid = _std(
        tmp_path,
        "mid",
        PluginSpec(
            "mid", "2.0.0", provides=(("test.mid", "2.0.0"),), deps=(("test.base", "^1.0.0", 0),)
        ),
    )
    top = _std(
        tmp_path,
        "top",
        PluginSpec(
            "top",
            "1.0.0",
            provides=(("test.top", "1.0.0"),),
            deps=(("test.mid", ">=2.0.0 <3.0.0", 0),),
        ),
    )
    trace = tmp_path / "trace.log"
    monkeypatch.setenv("SGLANG_TEST_TRACE", str(trace))
    proc = _run([driver_binary, "load_stop", _manifest(tmp_path / "rt.json", [top, base, mid])])
    status = json.loads(proc.stdout.splitlines()[0])
    assert [p["name"] for p in status["plugins"]] == ["base", "mid", "top"]
    assert status["epoch"] == 1
    events = [
        f"{parts[0]}:{parts[1]}"
        for line in _read_trace(trace)
        if line != "AFTER_STOP" and not line.startswith("counter:")
        for parts in [line.split(":")]
    ]
    assert events == [
        "start:base",
        "start:mid",
        "start:top",
        "activate:base",
        "activate:mid",
        "activate:top",
        "quiesce:top",
        "quiesce:mid",
        "quiesce:base",
        "stop:top",
        "stop:mid",
        "stop:base",
        "dlclose:top",
        "dlclose:mid",
        "dlclose:base",
    ]


def test_semver_optional_and_graph_rejections(
    driver_binary: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    optp = _std(tmp_path, "optp", PluginSpec("optp", "1.4.2", provides=(("test.opt", "1.4.2"),)))
    optc = _std(
        tmp_path,
        "optc",
        PluginSpec(
            "optc",
            provides=(("test.optc", "1.0.0"),),
            deps=(("test.opt", "~1.4.0", 1),),
            resolve_opt_cap="test.opt",
        ),
    )
    t1 = tmp_path / "oa.log"
    monkeypatch.setenv("SGLANG_TEST_TRACE", str(t1))
    _run([driver_binary, "load_stop", _manifest(tmp_path / "oa.json", [optc])])
    assert any("opt_resolve:optc:absent" in line for line in _read_trace(t1))

    t2 = tmp_path / "op.log"
    monkeypatch.setenv("SGLANG_TEST_TRACE", str(t2))
    _run([driver_binary, "load_stop", _manifest(tmp_path / "op.json", [optc, optp])])
    assert any("opt_resolve:optc:found" in line for line in _read_trace(t2))

    dup = _std(tmp_path, "dup", PluginSpec("dup", provides=(("test.opt", "1.0.0"),)))
    m_dup = _manifest(tmp_path / "dup.json", [optp, dup])
    assert _run([driver_binary, "load_stop", m_dup], check=False).returncode != 0

    ca = _std(
        tmp_path, "ca", PluginSpec("ca", provides=(("c.a", "1.0.0"),), deps=(("c.b", "*", 0),))
    )
    cb = _std(
        tmp_path, "cb", PluginSpec("cb", provides=(("c.b", "1.0.0"),), deps=(("c.a", "*", 0),))
    )
    res_cyc = _run(
        [driver_binary, "load_stop", _manifest(tmp_path / "cyc.json", [ca, cb])], check=False
    )
    assert res_cyc.returncode != 0
    assert "Cyclic" in res_cyc.stderr


def test_dynamic_plug_and_unplug_ebusy_and_cascade(
    driver_binary: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _std(tmp_path, "base", PluginSpec("base", provides=(("test.base", "1.0.0"),)))
    mid = _std(
        tmp_path,
        "mid",
        PluginSpec("mid", provides=(("test.mid", "1.0.0"),), deps=(("test.base", "^1.0.0", 0),)),
    )
    trace = tmp_path / "plug_unplug.log"
    monkeypatch.setenv("SGLANG_TEST_TRACE", str(trace))
    proc = _run([driver_binary, "plug_unplug", base, mid])
    status = json.loads(proc.stdout.strip())
    assert status["plugins"] == []
    assert status["epoch"] == EXPECTED_PLUG_UNPLUG_EPOCH
    events = [
        f"{p[0]}:{p[1]}"
        for line in _read_trace(trace)
        if not line.startswith("counter:")
        for p in [line.split(":")]
    ]
    assert events[-6:] == [
        "quiesce:mid",
        "quiesce:base",
        "stop:mid",
        "stop:base",
        "dlclose:mid",
        "dlclose:base",
    ]


def test_incremental_reload_preserves_base_and_rolls_back(
    driver_binary: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _std(tmp_path, "base", PluginSpec("base", provides=(("test.base", "1.0.0"),)))
    dep = (("test.base", "^1.0.0", 0),)
    u1 = _std(
        tmp_path, "u1", PluginSpec("upper", "1.0.0", provides=(("test.u", "1.0.0"),), deps=dep)
    )
    u2 = _std(
        tmp_path, "u2", PluginSpec("upper", "2.0.0", provides=(("test.u", "2.0.0"),), deps=dep)
    )
    ubv = _std(
        tmp_path,
        "ubv",
        PluginSpec("upper", "3.0.0", provides=(("test.u", "3.0.0"),), deps=dep, fail_validate=True),
    )
    ubs = _std(
        tmp_path,
        "ubs",
        PluginSpec("upper", "4.0.0", provides=(("test.u", "4.0.0"),), deps=dep, fail_start=True),
    )
    m1, m2 = (
        _manifest(tmp_path / "m1.json", [base, u1]),
        _manifest(tmp_path / "m2.json", [base, u2]),
    )
    mbv, mbs = (
        _manifest(tmp_path / "mbv.json", [base, ubv]),
        _manifest(tmp_path / "mbs.json", [base, ubs]),
    )
    trace = tmp_path / "reload.log"
    monkeypatch.setenv("SGLANG_TEST_TRACE", str(trace))
    proc = _run([driver_binary, "reload", m1, m2, mbv, mbs])
    assert "E1=1 READY=1" in proc.stdout
    assert "E2=2" in proc.stdout
    rb_line = next(line for line in proc.stdout.splitlines() if line.startswith("AFTER_RB="))
    rb_status = json.loads(rb_line.removeprefix("AFTER_RB="))
    assert {p["name"]: p["version"] for p in rb_status["plugins"]} == {
        "base": "1.0.0",
        "upper": "2.0.0",
    }
    assert sum(1 for line in _read_trace(trace) if line.startswith("start:base:")) == 1


def test_dirty_dependent_unloads_and_resets_static_state(
    driver_binary: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b1 = _std(tmp_path, "b1", PluginSpec("base", "1.0.0", provides=(("test.base", "1.0.0"),)))
    b2 = _std(tmp_path, "b2", PluginSpec("base", "1.1.0", provides=(("test.base", "1.1.0"),)))
    up = _std(
        tmp_path,
        "upper_same",
        PluginSpec(
            "upper",
            "1.0.0",
            provides=(("test.upper", "1.0.0"),),
            deps=(("test.base", "^1.0.0", 0),),
        ),
    )
    m1 = _manifest(tmp_path / "dm1.json", [b1, up])
    m2 = _manifest(tmp_path / "dm2.json", [b2, up])
    trace = tmp_path / "dirty_reset.log"
    monkeypatch.setenv("SGLANG_TEST_TRACE", str(trace))
    _run([driver_binary, "two_reload", m1, m2, "0"])
    lines = _read_trace(trace)
    assert [line for line in lines if line.startswith("counter:upper:")] == [
        "counter:upper:1",
        "counter:upper:1",
    ]
    assert sum(1 for line in lines if line == "dlclose:upper") == EXPECTED_DIRTY_RESET_COUNT


def test_partial_get_capability_failure_rolls_back_cleanly(
    driver_binary: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _std(tmp_path, "base", PluginSpec("base", provides=(("test.base", "1.0.0"),)))
    dep = (("test.base", "^1.0.0", 0),)
    u1 = _std(
        tmp_path, "u1", PluginSpec("upper", "1.0.0", provides=(("test.u", "1.0.0"),), deps=dep)
    )
    bad = _std(
        tmp_path,
        "badcap",
        PluginSpec(
            "upper",
            "2.0.0",
            provides=(("test.cap1", "1.0.0"), ("test.cap2", "1.0.0")),
            deps=dep,
            fail_second_cap=True,
        ),
    )
    trace = tmp_path / "partial_cap.log"
    monkeypatch.setenv("SGLANG_TEST_TRACE", str(trace))
    proc = _run(
        [
            driver_binary,
            "two_reload",
            _manifest(tmp_path / "pm1.json", [base, u1]),
            _manifest(tmp_path / "pm2.json", [base, bad]),
            "1",
        ]
    )
    assert "CAP1=0" in proc.stdout
    status_str = proc.stdout.split("STATUS=", 1)[1].strip()
    assert {p["name"]: p["version"] for p in json.loads(status_str)["plugins"]} == {
        "base": "1.0.0",
        "upper": "1.0.0",
    }
    assert any(line == "stop:upper" for line in _read_trace(trace))


def test_host_binding_lifetime_reentrancy_and_async_self_reload(
    driver_binary: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s1 = _std(
        tmp_path,
        "s1",
        PluginSpec(
            "self", "1.0.0", provides=(("test.self", "1.0.0"),), check_host_in_activate=True
        ),
    )
    s2 = _std(
        tmp_path,
        "s2",
        PluginSpec(
            "self", "2.0.0", provides=(("test.self", "2.0.0"),), check_host_in_activate=True
        ),
    )
    trace = tmp_path / "host_safety.log"
    monkeypatch.setenv("SGLANG_TEST_TRACE", str(trace))
    proc = _run(
        [
            driver_binary,
            "host_safety",
            _manifest(tmp_path / "sm1.json", [s1]),
            _manifest(tmp_path / "sm2.json", [s2]),
        ]
    )
    lines = _read_trace(trace)
    assert "act_state:self:0" in lines or "act_state:self:2" in lines
    assert f"act_reent:self:{-2}" in lines
    after_line = next(line for line in proc.stdout.splitlines() if line.startswith("AFTER_ASYNC="))
    assert json.loads(after_line.removeprefix("AFTER_ASYNC="))["plugins"][0]["version"] == "2.0.0"


def test_failed_stop_skips_dlclose_and_signals_failure_fd(
    driver_binary: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fs = _std(
        tmp_path, "fs", PluginSpec("failstop", provides=(("test.fs", "1.0.0"),), fail_stop=True)
    )
    trace = tmp_path / "failstop.log"
    monkeypatch.setenv("SGLANG_TEST_TRACE", str(trace))
    proc = _run([driver_binary, "load_stop", _manifest(tmp_path / "fs.json", [fs])])
    assert "FAIL_FD=1" in proc.stdout
    assert "stop failed" in proc.stdout
    events = _read_trace(trace)
    after_idx = events.index("AFTER_STOP")
    assert "stop:failstop" in events[:after_idx]
    assert "dlclose:failstop" not in events[:after_idx]


def test_ten_load_unload_cycles_without_fd_leak(
    driver_binary: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    leaf = _std(tmp_path, "leaf", PluginSpec("leaf", provides=(("test.leaf", "1.0.0"),)))
    trace = tmp_path / "cycles.log"
    monkeypatch.setenv("SGLANG_TEST_TRACE", str(trace))
    proc = _run([driver_binary, "cycles", _manifest(tmp_path / "c.json", [leaf]), str(CYCLE_COUNT)])
    assert proc.returncode == 0
    assert sum(1 for line in _read_trace(trace) if line == "dlclose:leaf") == CYCLE_COUNT


def _negative_plugin_source(abi_ver: str, struct_sz: str, start_cb: str) -> str:
    return f"""
#include "sglang/core/plugin_api.h"
static int ok_s(const SglangHostV2* h, const SglangPluginArgsV1* a, void** i, SglangErrorV1* e) {{
    (void)h; (void)a; (void)i; (void)e; return 0;
}}
static int ok_e(void* i, SglangErrorV1* e) {{ (void)i; (void)e; return 0; }}
static int ok_c(void* i, const char* n, SglangCapabilityV1* c, SglangErrorV1* e) {{
    (void)i; (void)n; (void)c; (void)e; return 0;
}}
static const SglangPluginV2 kD = {{
    {abi_ver}, {struct_sz}, "neg", "1.0.0", 0, NULL, 0, NULL, 0, NULL,
    NULL, {start_cb}, NULL, NULL, ok_e, NULL, ok_c,
}};
const SglangPluginV2* sglang_plugin_v2(void) {{ (void)ok_s; return &kD; }}
"""


def test_abi_negative_controls_forward_compat_and_cpp_exception(
    driver_binary: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fwd = _std(
        tmp_path, "fwd", PluginSpec("fwd", provides=(("test.fwd", "1.0.0"),), extra_struct_bytes=64)
    )
    _run([driver_binary, "load_stop", _manifest(tmp_path / "fwd.json", [fwd])])
    for stem, abi_v, sz, start_cb in [
        ("bad_abi", "99U", "sizeof(SglangPluginV2)", "ok_s"),
        ("trunc", "SGLANG_PLUGIN_ABI_V2", "16U", "ok_s"),
        ("null_start", "SGLANG_PLUGIN_ABI_V2", "sizeof(SglangPluginV2)", "NULL"),
    ]:
        bad = _compile_plugin(tmp_path, stem, _negative_plugin_source(abi_v, sz, start_cb))
        assert (
            _run(
                [driver_binary, "load_stop", _manifest(tmp_path / f"{stem}.json", [bad])],
                check=False,
            ).returncode
            != 0
        )
    cpp_throw = _compile_plugin(
        tmp_path,
        "cpp_throw",
        """
#include "sglang/core/plugin_api.h"
#include <cstring>
#include <stdexcept>
namespace {
int start_fn(const SglangHostV2*, const SglangPluginArgsV1*, void**, SglangErrorV1* err) noexcept {
    try { throw std::runtime_error("contained cpp exception"); }
    catch (const std::exception& e) {
        if (err != nullptr) std::strncpy(err->message, e.what(), sizeof(err->message) - 1);
        return -1;
    }
}
int stop_fn(void*, SglangErrorV1*) noexcept { return 0; }
int cap_fn(void*, const char*, SglangCapabilityV1*, SglangErrorV1*) noexcept { return 0; }
constexpr SglangPluginV2 kDesc{
    SGLANG_PLUGIN_ABI_V2, sizeof(SglangPluginV2), "cpp_throw", "1.0.0", 0, nullptr, 0, nullptr, 0,
    nullptr, nullptr, start_fn, nullptr, nullptr, stop_fn, nullptr, cap_fn,
};
}
extern "C" const SglangPluginV2* sglang_plugin_v2() { return &kDesc; }
""",
        cpp=True,
    )
    res_cpp = _run(
        [driver_binary, "load_stop", _manifest(tmp_path / "ct.json", [cpp_throw])], check=False
    )
    assert res_cpp.returncode != 0
    assert "contained cpp exception" in res_cpp.stderr
    nodl = _std(
        tmp_path,
        "nodl",
        PluginSpec(
            "nodl", provides=(("test.nodl", "1.0.0"),), flags="SGLANG_PLUGIN_FLAG_NO_DLCLOSE"
        ),
    )
    trace = tmp_path / "nodl.log"
    monkeypatch.setenv("SGLANG_TEST_TRACE", str(trace))
    _run([driver_binary, "load_stop", _manifest(tmp_path / "nd.json", [nodl])])
    events = _read_trace(trace)
    after_idx = events.index("AFTER_STOP")
    assert "stop:nodl" in events[:after_idx]
    assert "dlclose:nodl" not in events[:after_idx]


def test_sighup_incremental_reload_in_dynamic_host(driver_binary: Path, tmp_path: Path) -> None:
    base = _std(tmp_path, "base", PluginSpec("base", provides=(("test.base", "1.0.0"),)))
    dep = (("test.base", "^1.0.0", 0),)
    u1 = _std(
        tmp_path,
        "s1",
        PluginSpec(
            "upper", "1.0.0", provides=(("test.u", "1.0.0"),), deps=dep, write_ready_file=True
        ),
    )
    u2 = _std(
        tmp_path,
        "s2",
        PluginSpec(
            "upper", "2.0.0", provides=(("test.u", "2.0.0"),), deps=dep, write_ready_file=True
        ),
    )
    manifest = _manifest(tmp_path / "live.json", [base, u1])
    trace, ready_file = tmp_path / "sighup.log", tmp_path / "ready.txt"
    env = os.environ.copy()
    env["SGLANG_TEST_TRACE"], env["SGLANG_TEST_READY_FILE"] = str(trace), str(ready_file)
    proc = TOOL_PROCESS.start_executable(
        [str(driver_binary), "host", "--plugin-manifest", str(manifest)],
        env=env,
        stdout=TOOL_PROCESS.subprocess.PIPE,
        stderr=TOOL_PROCESS.subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if ready_file.exists() and ready_file.read_text(encoding="utf-8").startswith(
                "upper:1.0.0:"
            ):
                break
            time.sleep(0.05)
        assert ready_file.read_text(encoding="utf-8").startswith("upper:1.0.0:")
        _manifest(manifest, [base, u2])
        proc.send_signal(signal.SIGHUP)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if ready_file.read_text(encoding="utf-8").startswith("upper:2.0.0:"):
                break
            time.sleep(0.05)
        assert ready_file.read_text(encoding="utf-8").startswith("upper:2.0.0:")
        proc.send_signal(signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=10)
        assert proc.returncode == 0, f"stdout={stdout!r} stderr={stderr!r}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    lines = _read_trace(trace)
    assert sum(1 for line in lines if line.startswith("start:base:")) == 1
    assert "dlclose:upper" in lines
    assert "dlclose:base" in lines


def test_inplace_invalid_so_replacement_preserves_base(
    driver_binary: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _std(tmp_path, "base", PluginSpec("base", provides=(("test.base", "1.0.0"),)))
    dep = (("test.base", "^1.0.0", 0),)
    upper = _std(
        tmp_path, "upper", PluginSpec("upper", "1.0.0", provides=(("test.u", "1.0.0"),), deps=dep)
    )
    bad = _compile_plugin(
        tmp_path, "bad_upper", _negative_plugin_source("999U", "sizeof(SglangPluginV2)", "ok_s")
    )
    manifest = _manifest(tmp_path / "order_ub.json", [upper, base])
    trace = tmp_path / "inplace_bad.log"
    monkeypatch.setenv("SGLANG_TEST_TRACE", str(trace))
    proc = _run([driver_binary, "inplace_replace", manifest, upper, bad, "1"])
    assert "BASE_CAP=1" in proc.stdout
    status = json.loads(proc.stdout.split("STATUS=", 1)[1].strip())
    assert [p["name"] for p in status["plugins"]] == ["base"]
    events = _read_trace(trace)
    after_idx = events.index("AFTER_STOP")
    assert sum(1 for e in events if e.startswith("start:base:")) == 1
    assert "stop:base" in events[:after_idx]
    assert "dlclose:base" in events[:after_idx]
