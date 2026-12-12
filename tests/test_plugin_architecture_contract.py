from __future__ import annotations

import http.client
import importlib.util
import json
import os
import re
import shutil
import signal
import socket
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    import subprocess
    from collections.abc import Callable, Sequence
    from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
CORE_INC = ROOT / "core/include"
DEFAULT_PIXI = Path("/data1/shared/dongwu.chen/.pixi/envs/default/bin")
EXPECTED_PACKAGES = {
    "inference-engine",
    "kvcache-lmcache",
    "model-deepseek-v41",
    "model-qwen",
    "ops-deepseek-v41",
    "ops-qwen",
    "runtime-cuda",
    "serving-http",
    "tokenizer-codec",
}
FORBIDDEN_HOST_LIBS = ("libsglang-", "libcudart", "libcuda", "libnccl", "libicu", "libcrypto")
HTTP_OK = 200
HTTP_ACCEPTED = 202
MIN_EPOCH_AFTER_PLUG = 2
MIN_EPOCH_AFTER_UNPLUG = 3
MIN_EPOCH_AFTER_SIGHUP = 4
MIN_EPOCH_AFTER_RELOAD = 5
CONCURRENT_POLLERS = 8
SELF_RELOAD_TARGET_EPOCH = 2
NM_SYMBOL_FIELDS = 3


def _load_tool_process() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "sglang_tool_process_arch", ROOT / ".agents/checks/tool_process.py"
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


def _run(cmd: Sequence[str | Path], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    result: subprocess.CompletedProcess[str] = TOOL_PROCESS.run_executable(
        [str(part) for part in cmd],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=check,
        timeout=60,
    )
    return result


def _find_build_roots() -> list[Path]:
    env_dir = os.environ.get("SGLANG_BUILD_DIR")
    if env_dir:
        base = Path(env_dir)
        assert base.is_dir(), f"SGLANG_BUILD_DIR does not exist: {base}"
        return [base]
    found: list[Path] = []
    for name in ("cpu-p4", "qwen-p4", "deepseek-p4"):
        candidate = ROOT / "build" / name
        if candidate.is_dir():
            found.append(candidate)
    return found


def _find_server_and_http() -> tuple[Path, Path] | None:
    env_server = os.environ.get("SGLANG_SERVER_BIN")
    env_http = os.environ.get("SGLANG_SERVING_HTTP_SO")
    if env_server and env_http:
        srv, so = Path(env_server), Path(env_http)
        assert srv.is_file(), f"Missing {srv}"
        assert so.is_file(), f"Missing {so}"
        return srv, so
    for root in _find_build_roots():
        servers = sorted(root.rglob("bin/sglang-server"))
        https = sorted(root.rglob("libsglang-serving-http.so.1.0.0"))
        if servers and https:
            return servers[0], https[0]
    return None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_req(
    port: int, method: str, path: str, payload: dict[str, Any] | None = None
) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = (
        {"Content-Type": "application/json", "Content-Length": str(len(body))}
        if body is not None
        else {}
    )
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
    try:
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, json.loads(raw)
    finally:
        conn.close()


def _wait_runtime(
    port: int, pred: Callable[[dict[str, Any]], bool], timeout: float = 10.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        try:
            code, data = _http_req(port, "GET", "/_runtime")
            if code == HTTP_OK:
                last = data
                if pred(data):
                    return data
        except OSError:
            pass
        time.sleep(0.05)
    raise AssertionError(f"Condition not met before timeout; last /_runtime={last!r}")


def _compile_dummy_v2(tmp_path: Path) -> Path:
    src = tmp_path / "dummy_v2.c"
    so = tmp_path / "libsglang-dummy-v2.so.1.0.0"
    ver = tmp_path / "dummy.map"
    src.write_text(
        """
#include "sglang/core/plugin_api.h"
static int p_start(const SglangHostV2* h, const SglangPluginArgsV1* a, void** i, SglangErrorV1* e) {
    (void)h; (void)a; (void)e; *i = (void*)1; return 0;
}
static int p_stop(void* i, SglangErrorV1* e) { (void)i; (void)e; return 0; }
static int p_cap(void* i, const char* n, SglangCapabilityV1* c, SglangErrorV1* e) {
    (void)n; (void)e; c->api = (const void*)1; c->context = i; return 0;
}
static const SglangCapabilitySpecV1 kProv[] = {{"test.dummy", "1.0.0"}};
static const SglangPluginV2 kDesc = {
    SGLANG_PLUGIN_ABI_V2, (uint32_t)sizeof(SglangPluginV2), "dummy-v2", "1.0.0",
    SGLANG_PLUGIN_FLAG_NONE, NULL, 0U, kProv, 1U, NULL,
    NULL, p_start, NULL, NULL, p_stop, NULL, p_cap,
};
const SglangPluginV2* sglang_plugin_v2(void) { return &kDesc; }
""",
        encoding="utf-8",
    )
    ver.write_text("{ global: sglang_plugin_v2; local: *; };\n", encoding="utf-8")
    _run(
        [
            _tool("gcc"),
            "-std=c11",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{CORE_INC}",
            f"-Wl,--version-script={ver}",
            "-Wl,--no-undefined",
            "-o",
            so,
            src,
        ]
    )
    return so


def _assert_no_forbidden_patterns(pkgs_dir: Path) -> None:
    http_dir = pkgs_dir / "serving-http"
    for src in http_dir.rglob("*"):
        if src.is_file() and src.suffix in {".h", ".hpp", ".cpp", ".lua"}:
            text = src.read_text(encoding="utf-8")
            assert "SGLANG_HTTP_STANDALONE" not in text, str(src)
            assert "SGLANG_HTTP_DEEPSEEK_V41" not in text, str(src)
    v1_pattern = re.compile(r"\b(?:sglang_plugin_v1|SglangPluginV1|SglangHostV1)\b")
    for base in (ROOT / "core", pkgs_dir):
        for src in base.rglob("*"):
            if src.is_file() and src.suffix in {".h", ".hpp", ".cpp", ".cu", ".c", ".lua"}:
                text = src.read_text(encoding="utf-8", errors="ignore")
                assert not v1_pattern.search(text), f"Legacy V1 reference in {src}"


def _assert_no_cross_package_detail_includes(pkgs_dir: Path) -> None:
    inc_re = re.compile(r'#include\s+"([^"]+/detail/[^"]+)"')
    for pkg in sorted(EXPECTED_PACKAGES):
        pkg_root = pkgs_dir / pkg
        own_inc = pkg_root / "include"
        for src in pkg_root.rglob("*"):
            if not src.is_file() or src.suffix not in {".h", ".hpp", ".cpp", ".cu", ".cuh"}:
                continue
            for match in inc_re.finditer(src.read_text(encoding="utf-8", errors="ignore")):
                hdr = match.group(1)
                if not (own_inc / hdr).is_file() and not (CORE_INC / hdr).is_file():
                    raise AssertionError(f"Cross-package detail include {hdr!r} in {src}")


def test_static_all_dynamic_v2_repository_invariants() -> None:
    pkgs_dir = ROOT / "packages"
    actual = {p.name for p in pkgs_dir.iterdir() if p.is_dir() and not p.name.startswith(".")}
    assert actual == EXPECTED_PACKAGES
    for name in sorted(EXPECTED_PACKAGES):
        recipe = (pkgs_dir / name / "xmake.lua").read_text(encoding="utf-8")
        assert 'set_kind("shared")' in recipe, f"{name} must build a shared plugin"
        assert 'add_rules("sglang.plugin")' in recipe or 'add_rules("sglang.plugin.v2")' in recipe
    cu_symlinks = [p for p in pkgs_dir.rglob("*.cu") if p.is_symlink()]
    assert cu_symlinks == [], f"Unexpected .cu symlinks: {cu_symlinks}"
    _assert_no_forbidden_patterns(pkgs_dir)
    _assert_no_cross_package_detail_includes(pkgs_dir)


def test_live_cpu_standalone_serving_http_lifecycle(tmp_path: Path) -> None:
    found = _find_server_and_http()
    if found is None:
        pytest.skip("No built sglang-server + libsglang-serving-http.so.1.0.0 found")
    server_bin, http_so = found
    dummy_so = _compile_dummy_v2(tmp_path)
    port = _pick_free_port()
    manifest = tmp_path / "runtime.json"
    manifest.write_text(json.dumps({"plugins": [{"path": str(http_so)}]}), encoding="utf-8")
    proc = TOOL_PROCESS.start_executable(
        [str(server_bin), "--plugin-manifest", str(manifest), "--port", str(port)],
        stdout=TOOL_PROCESS.subprocess.PIPE,
        stderr=TOOL_PROCESS.subprocess.PIPE,
        text=True,
    )
    try:
        rt1 = _wait_runtime(port, lambda d: d.get("state") == "active" and d.get("epoch") == 1)
        assert [p["name"] for p in rt1["plugins"]] == ["serving-http"]
        assert isinstance(rt1["active_requests"], int)
        assert any(ep.get("epoch") == 1 for ep in rt1["epochs"])
        r_code, r_body = _http_req(port, "GET", "/ready")
        assert r_code == HTTP_OK
        assert r_body["ready"] is True
        h_code, _ = _http_req(port, "GET", "/health")
        assert h_code == HTTP_OK
        p_code, p_body = _http_req(port, "POST", "/_runtime/plug", {"path": str(dummy_so)})
        assert p_code == HTTP_OK
        assert p_body["epoch"] == MIN_EPOCH_AFTER_PLUG
        assert any(p["name"] == "dummy-v2" for p in p_body["plugins"])
        u_code, u_body = _http_req(
            port, "POST", "/_runtime/unplug", {"name": "dummy-v2", "cascade": False}
        )
        assert u_code == HTTP_OK
        assert u_body["epoch"] == MIN_EPOCH_AFTER_UNPLUG
        assert all(p["name"] != "dummy-v2" for p in u_body["plugins"])
        manifest.write_text(
            json.dumps({"plugins": [{"path": str(http_so)}, {"path": str(dummy_so)}]}),
            encoding="utf-8",
        )
        proc.send_signal(signal.SIGHUP)
        rt4 = _wait_runtime(port, lambda d: d.get("epoch", 0) >= MIN_EPOCH_AFTER_SIGHUP)
        assert any(p["name"] == "dummy-v2" for p in rt4["plugins"])
        m2 = tmp_path / "runtime_reload.json"
        m2.write_text(json.dumps({"plugins": [{"path": str(http_so)}]}), encoding="utf-8")
        rl_code, rl_body = _http_req(port, "POST", "/_runtime/reload", {"manifest": str(m2)})
        assert rl_code == HTTP_ACCEPTED
        assert rl_body.get("accepted") is True
        rt5 = _wait_runtime(port, lambda d: d.get("epoch", 0) >= MIN_EPOCH_AFTER_RELOAD)
        assert [p["name"] for p in rt5["plugins"]] == ["serving-http"]
        proc.send_signal(signal.SIGTERM)
        out, err = proc.communicate(timeout=15)
        assert proc.returncode == 0, f"stdout={out!r} stderr={err!r}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_live_serving_http_self_reload_under_concurrent_runtime_polling(tmp_path: Path) -> None:
    found = _find_server_and_http()
    if found is None:
        pytest.skip("No built sglang-server + libsglang-serving-http.so.1.0.0 found")
    server_bin, http_so = found
    so_a = tmp_path / "libsglang-serving-http-a.so.1.0.0"
    so_b = tmp_path / "libsglang-serving-http-b.so.1.0.0"
    shutil.copy2(http_so, so_a)
    shutil.copy2(http_so, so_b)
    port = _pick_free_port()
    m_a = tmp_path / "manifest_a.json"
    m_b = tmp_path / "manifest_b.json"
    m_a.write_text(json.dumps({"plugins": [{"path": str(so_a)}]}), encoding="utf-8")
    m_b.write_text(json.dumps({"plugins": [{"path": str(so_b)}]}), encoding="utf-8")
    proc = TOOL_PROCESS.start_executable(
        [str(server_bin), "--plugin-manifest", str(m_a), "--port", str(port)],
        stdout=TOOL_PROCESS.subprocess.PIPE,
        stderr=TOOL_PROCESS.subprocess.PIPE,
        text=True,
    )
    stop_ev = threading.Event()
    poll_hits = [0] * CONCURRENT_POLLERS

    def _poller(idx: int) -> None:
        while not stop_ev.is_set():
            try:
                code, _ = _http_req(port, "GET", "/_runtime")
                if code == HTTP_OK:
                    poll_hits[idx] += 1
            except (OSError, http.client.HTTPException, json.JSONDecodeError):
                pass
            time.sleep(0.005)

    threads = [
        threading.Thread(target=_poller, args=(i,), daemon=True) for i in range(CONCURRENT_POLLERS)
    ]
    try:
        rt1 = _wait_runtime(port, lambda d: d.get("state") == "active" and d.get("epoch") == 1)
        assert rt1["plugins"][0]["path"] == str(so_a.resolve())
        for th in threads:
            th.start()
        time.sleep(0.1)
        code, body = _http_req(port, "POST", "/_runtime/reload", {"manifest": str(m_b)})
        assert code == HTTP_ACCEPTED
        assert body.get("accepted") is True
        rt2 = _wait_runtime(
            port,
            lambda d: (
                d.get("state") == "active"
                and d.get("epoch", 0) >= SELF_RELOAD_TARGET_EPOCH
                and bool(d.get("plugins"))
                and d["plugins"][0].get("path") == str(so_b.resolve())
            ),
            timeout=15.0,
        )
        assert rt2["plugins"][0]["name"] == "serving-http"
        stop_ev.set()
        for th in threads:
            th.join(timeout=5.0)
        assert sum(poll_hits) > 0
        proc.send_signal(signal.SIGTERM)
        out, err = proc.communicate(timeout=15)
        assert proc.returncode == 0, f"stdout={out!r} stderr={err!r}"
    finally:
        stop_ev.set()
        for th in threads:
            th.join(timeout=2.0)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_binary_audit_host_and_plugins() -> None:
    roots = _find_build_roots()
    if not roots:
        pytest.skip("No built phase 4 artifacts found under build/*-p4")
    servers = sorted({p.resolve() for r in roots for p in r.rglob("bin/sglang-server")})
    plugin_re = re.compile(r"^libsglang-[a-z0-9-]+\.so\.\d+\.\d+\.\d+$")
    plugins = sorted(
        {
            p.resolve()
            for r in roots
            for p in r.rglob("libsglang-*.so.*")
            if p.is_file()
            and plugin_re.match(p.name)
            and ".objs" not in p.parts
            and ".deps" not in p.parts
        }
    )
    assert servers, "Expected at least one built sglang-server"
    assert plugins, "Expected at least one built V2 plugin .so"
    for srv in servers:
        ldd_out = _run(["ldd", srv]).stdout
        for forbidden in FORBIDDEN_HOST_LIBS:
            assert forbidden not in ldd_out, (
                f"Host {srv} unexpectedly links {forbidden}:\n{ldd_out}"
            )
    for so in plugins:
        nm_def = _run([_tool("nm"), "-D", "--defined-only", so]).stdout
        exported = [
            parts[-1]
            for line in nm_def.splitlines()
            if (parts := line.split()) and len(parts) >= NM_SYMBOL_FIELDS and parts[1] == "T"
        ]
        assert exported == ["sglang_plugin_v2"], f"Unexpected exports in {so}: {exported}"
        readelf_out = _run([_tool("readelf"), "-sW", so]).stdout
        unique = [line for line in readelf_out.splitlines() if " UNIQUE " in line]
        assert unique == [], f"STB_GNU_UNIQUE found in {so}: {unique}"
        nm_undef = _run([_tool("nm"), "-D", "--undefined-only", so]).stdout
        undef_syms = {
            parts[-1].split("@")[0] for line in nm_undef.splitlines() if (parts := line.split())
        }
        assert "__cxa_thread_atexit" not in undef_syms, f"__cxa_thread_atexit in {so}"
        assert "atexit" not in undef_syms, f"atexit in {so}"
