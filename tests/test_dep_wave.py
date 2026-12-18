from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
PIXI = Path("/data1/shared/dongwu.chen/.pixi/envs/default")
ENGINE = ROOT / "packages/inference-engine"


def _load_tools() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "sglang_tool_process", ROOT / ".agents/checks/tool_process.py"
    )
    assert spec is not None
    assert spec.loader is not None
    tools = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tools)
    return tools


@pytest.mark.parametrize("source_name", ["dep_wave.cpp", "dep_cadence.cpp"])
def test_dep_wave(tmp_path: Path, source_name: str) -> None:
    tools = _load_tools()
    binary = tmp_path / Path(source_name).stem
    tools.run_executable(
        [
            PIXI / "bin/g++",
            "-std=c++23",
            "-pthread",
            f"-I{ROOT}/core/include",
            f"-I{ENGINE}/include",
            ENGINE / "tests" / source_name,
            ENGINE / "src/dep_state.cpp",
            ENGINE / "src/dep_page_cache.cpp",
            f"-Wl,-rpath,{PIXI}/lib",
            "-o",
            binary,
        ],
        cwd=ROOT,
        timeout=60,
        check=True,
    )
    tools.run_executable([binary], cwd=ROOT, timeout=10, check=True)


def test_dep_overlap(tmp_path: Path) -> None:
    tools = _load_tools()
    binary = tmp_path / "dep_overlap"
    tools.run_executable(
        [
            PIXI / "bin/g++",
            "-std=c++23",
            "-pthread",
            f"-I{ROOT}/core/include",
            f"-I{ENGINE}/include",
            ENGINE / "tests/dep_overlap.cpp",
            ENGINE / "src/dep_engine.cpp",
            ENGINE / "src/dep_overlap.cpp",
            ENGINE / "src/dep_state.cpp",
            ENGINE / "src/dep_page_cache.cpp",
            ENGINE / "src/dep_lmcache.cpp",
            ENGINE / "src/model_adapter.cpp",
            ENGINE / "src/batch_engine.cpp",
            ENGINE / "src/engine_service.cpp",
            ROOT / "core/src/json.cpp",
            ROOT / "core/src/utf8.cpp",
            f"-Wl,-rpath,{PIXI}/lib",
            "-o",
            binary,
        ],
        cwd=ROOT,
        timeout=90,
        check=True,
    )
    tools.run_executable([binary], cwd=ROOT, timeout=30, check=True)
