from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import subprocess
    from collections.abc import Sequence
    from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
CORE_INC = ROOT / "core/include"
TOK_INC = ROOT / "packages/tokenizer-codec/include"
DEFAULT_PIXI = Path("/data1/shared/dongwu.chen/.pixi/envs/default")
QWEN_TOKENIZER = Path("/data0/shared/Qwen3.8-27B-FP8/tokenizer.json")
CYCLE_COUNT = 10

CORE_SOURCES = [
    ROOT / "core/src/json.cpp",
    ROOT / "core/src/utf8.cpp",
    ROOT / "core/src/sha256.cpp",
    ROOT / "core/src/plugin_sha256.cpp",
    ROOT / "core/src/plugin_runtime.cpp",
    ROOT / "core/src/plugin_lifecycle.cpp",
    ROOT / "core/src/host_runner.cpp",
]

DRIVER_CPP = r"""
#include "sglang/abi/tokenizer.h"
#include "sglang/core/plugin_runtime.h"
#include <array>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
namespace {
std::size_t count_open_fds() {
    std::size_t n = 0;
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
        (void)entry;
        ++n;
    }
    return n;
}
int on_tokens(void* ctx, SglangTokenSpanV2 toks) {
    auto* dst = static_cast<std::vector<int32_t>*>(ctx);
    dst->assign(toks.data, toks.data + toks.size);
    return 0;
}
int on_mask(void* ctx, const SglangConstraintNodeV2* node) {
    auto* dst = static_cast<std::vector<int32_t>*>(ctx);
    dst->assign(node->allowed_tokens, node->allowed_tokens + node->allowed_count);
    return 0;
}
int on_media(void* ctx, const SglangMediaPartV2* part) {
    auto* out = static_cast<std::size_t*>(ctx);
    *out = part->patch_count;
    return 0;
}
int exercise_tokenizer(const SglangTokenizerV2& api, void* ctx, const std::string& tok_path) {
    SglangTokenizerHandleV2* h = nullptr;
    SglangErrorV1 err{};
    const SglangStringV1 p{tok_path.data(), tok_path.size()};
    if (api.open(ctx, p, SGLANG_TOKENIZER_PROFILE_QWEN, &h, &err) != SGLANG_TOKENIZER_OK || !h)
        return 30;
    if (api.vocab_size(h) != 248320)
        return api.close(h), 31;
    std::vector<int32_t> toks;
    const SglangStringV1 txt{"hello world", 11};
    if (api.encode(h, SGLANG_TOKENIZE_NONE, txt, std::numeric_limits<std::size_t>::max(), nullptr,
                   0, on_tokens, &toks, &err) != SGLANG_TOKENIZER_OK ||
        toks.empty())
        return api.close(h), 32;
    SglangStringV1 piece{};
    if (api.decode_piece(h, toks.front(), 0, &piece, &err) != SGLANG_TOKENIZER_OK ||
        piece.size == 0)
        return api.close(h), 33;
    SglangConstraintHandleV2* ch = nullptr;
    SglangConstraintInfoV2 info{};
    const SglangStringV1 ebnf{"root ::= \"yes\" | \"no\"", 21};
    if (api.constraint_compile(h, SGLANG_CONSTRAINT_EBNF, ebnf, &ch, &info, &err) !=
            SGLANG_TOKENIZER_OK ||
        !ch || info.minimum_tokens < 1)
        return api.close(h), 34;
    std::vector<int32_t> allowed;
    if (api.constraint_mask(ch, 0, 4, 0, on_mask, &allowed, &err) != SGLANG_TOKENIZER_OK ||
        allowed.empty())
        return api.constraint_release(ch), api.close(h), 35;
    int32_t next_state = -1;
    int32_t finished = 0;
    if (api.constraint_advance(ch, 0, allowed.front(), 3, &next_state, &finished, &err) !=
        SGLANG_TOKENIZER_OK)
        return api.constraint_release(ch), api.close(h), 36;
    api.constraint_release(ch);
    std::vector<std::uint8_t> rgb(32U * 32U * 3U, 128U);
    const SglangMediaRgbV2 img{SGLANG_MEDIA_KIND_IMAGE, 32, 32, rgb.data(), rgb.size(), 0, 0.0, {}};
    std::size_t patch_count = 0;
    if (api.preprocess_media(h, &img, on_media, &patch_count, &err) != SGLANG_TOKENIZER_OK ||
        patch_count == 0)
        return api.close(h), 37;
    api.close(h);
    return 0;
}
}
int main(int argc, const char* const* argv) {
    if (argc < 3)
        return 1;
    try {
        const std::string manifest = argv[1];
        const int count = std::stoi(argv[2]);
        const std::string tok_path = argc >= 4 ? argv[3] : "";
        sglang::core::PluginRuntime rt;
        const auto before = count_open_fds();
        for (int i = 0; i < count; ++i) {
            rt.load(manifest, {});
            if (!rt.ready())
                return 20;
            const auto cap = rt.resolve(SGLANG_TOKENIZER_CAPABILITY);
            if (!cap || cap->api == nullptr)
                return 21;
            const auto* api = static_cast<const SglangTokenizerV2*>(cap->api);
            if (api->struct_size < sizeof(SglangTokenizerV2))
                return 22;
            if (i == 0 && !tok_path.empty()) {
                if (const int rc = exercise_tokenizer(*api, cap->context, tok_path); rc != 0)
                    return rc;
            }
            rt.quiesce();
            rt.stop();
        }
        const auto after = count_open_fds();
        std::cout << "FD_BEFORE=" << before << " FD_AFTER=" << after << "\n";
        return before == after ? 0 : 23;
    } catch (const std::exception& e) {
        std::cerr << "ERR:" << e.what() << "\n";
        return 99;
    }
}
"""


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


def _tool(name: str) -> str:
    candidate = DEFAULT_PIXI / "bin" / name
    return str(candidate) if candidate.is_file() else name


def _run(cmd: Sequence[str | Path], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    result: subprocess.CompletedProcess[str] = TOOL_PROCESS.run_executable(
        [str(part) for part in cmd],
        capture_output=True,
        text=True,
        check=check,
        timeout=120,
    )
    return result


@pytest.fixture(scope="module")
def tokenizer_codec_so(tmp_path_factory: pytest.TempPathFactory) -> Path:
    env_so = os.environ.get("SGLANG_TOKENIZER_CODEC_SO")
    if env_so:
        path = Path(env_so).resolve()
        assert path.is_file()
        return path
    build_dir = tmp_path_factory.mktemp("tokenizer_codec_so")
    exports = build_dir / "plugin_v2.exports"
    exports.write_text("{ global: sglang_plugin_v2; local: *; };\n", encoding="utf-8")
    gxx = _tool("g++")
    inc_flags = [
        f"-I{TOK_INC}",
        f"-I{CORE_INC}",
        f"-isystem{DEFAULT_PIXI / 'include'}",
    ]
    objs: list[Path] = []
    sources = [
        (ROOT / "core/src/json.cpp", []),
        (ROOT / "core/src/utf8.cpp", []),
        (ROOT / "core/src/sha256.cpp", []),
        (ROOT / "packages/tokenizer-codec/src/tokenizer.cpp", []),
        (ROOT / "packages/tokenizer-codec/src/constraint.cpp", []),
        (ROOT / "packages/tokenizer-codec/src/media_preprocess.cpp", ["-ffp-contract=off"]),
        (ROOT / "packages/tokenizer-codec/src/plugin.cpp", []),
    ]
    for idx, (src, extra) in enumerate(sources):
        obj = build_dir / f"obj_{idx}_{src.stem}.o"
        _run(
            [
                gxx,
                "-std=c++23",
                "-O2",
                "-fPIC",
                "-fno-gnu-unique",
                *extra,
                *inc_flags,
                "-c",
                src,
                "-o",
                obj,
            ]
        )
        objs.append(obj)
    so_path = build_dir / "libsglang-tokenizer-codec.so.1.0.0"
    lib_dir = DEFAULT_PIXI / "lib"
    _run(
        [
            gxx,
            "-shared",
            "-fPIC",
            "-fno-gnu-unique",
            f"-Wl,-soname,{so_path.name}",
            "-Wl,--no-undefined",
            f"-Wl,--version-script={exports}",
            f"-L{lib_dir}",
            f"-Wl,-rpath,{lib_dir}",
            "-o",
            so_path,
            *objs,
            "-licuuc",
            "-licudata",
            "-lcrypto",
        ]
    )
    return so_path


@pytest.fixture(scope="module")
def driver_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    build_dir = tmp_path_factory.mktemp("tokenizer_codec_driver")
    src = build_dir / "driver.cpp"
    exe = build_dir / "tok_driver"
    src.write_text(DRIVER_CPP, encoding="utf-8")
    _run(
        [
            _tool("g++"),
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


def test_tokenizer_codec_binary_audit(tokenizer_codec_so: Path) -> None:
    nm_def = _run(["nm", "-D", "--defined-only", tokenizer_codec_so])
    defined_syms = [parts[-1] for line in nm_def.stdout.splitlines() if (parts := line.split())]
    assert defined_syms == ["sglang_plugin_v2"]

    readelf = _run(["readelf", "-sW", tokenizer_codec_so])
    unique_lines = [line for line in readelf.stdout.splitlines() if "UNIQUE" in line]
    assert unique_lines == []

    nm_undef = _run(["nm", "-D", "-u", tokenizer_codec_so])
    bad_undef = [
        line
        for line in nm_undef.stdout.splitlines()
        if "__cxa_thread_atexit" in line or " atexit" in line or "\tatexit" in line
    ]
    assert bad_undef == []

    ldd = _run(["ldd", tokenizer_codec_so])
    for forbidden in ("libcuda", "libcudart", "libnccl", "libcublas"):
        assert forbidden not in ldd.stdout


def test_tokenizer_codec_ten_dlclose_cycles(
    tokenizer_codec_so: Path, driver_binary: Path, tmp_path: Path
) -> None:
    manifest = tmp_path / "runtime.json"
    manifest.write_text(
        json.dumps({"plugins": [{"path": str(tokenizer_codec_so)}]}),
        encoding="utf-8",
    )
    args: list[str | Path] = [driver_binary, manifest, str(CYCLE_COUNT)]
    if QWEN_TOKENIZER.is_file():
        args.append(QWEN_TOKENIZER)
    proc = _run(args)
    assert proc.returncode == 0
    assert "FD_BEFORE=" in proc.stdout
