from __future__ import annotations

import importlib.util
import os
import shlex
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
PIXI = Path("/data1/shared/dongwu.chen/.pixi/envs/default")
CUDA = PIXI / "targets/x86_64-linux"
MODEL = ROOT / "packages/model-deepseek-v41"
OPS = ROOT / "packages/ops-deepseek-v41"
CXX = [
    str(PIXI / "bin/g++"),
    "-std=c++23",
    "-O2",
    "-pthread",
    "-fno-gnu-unique",
    "-ffunction-sections",
    "-fdata-sections",
    f"-I{ROOT}/core/include",
    f"-I{MODEL}/include",
    f"-I{OPS}/include",
    "-isystem",
    f"{CUDA}/include",
    "-isystem",
    f"{CUDA}/include/cccl",
    "-isystem",
    f"{PIXI}/include",
]
LINK = [
    "-Wl,--gc-sections",
    f"-L{CUDA}/lib",
    f"-L{CUDA}/lib/stubs",
    f"-L{PIXI}/lib",
    f"-Wl,-rpath,{CUDA}/lib:{PIXI}/lib",
    "-lcudart",
    "-lcuda",
    "-ldl",
]
WRAPPED = (
    "cuDeviceGetAttribute",
    "cuMemGetAllocationGranularity",
    "cuMemAddressReserve",
    "cuMemMap",
    "cuMemSetAccess",
    "cuMemUnmap",
    "cuMemRelease",
    "cuMemAddressFree",
    "cudaHostRegister",
    "cudaHostGetDevicePointer",
    "cudaHostUnregister",
    "_ZNSt13basic_filebufIcSt11char_traitsIcEE4openEPKcSt13_Ios_Openmode",
    "mmap",
    "madvise",
    "munmap",
)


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


def _run(command: list[str]) -> None:
    print(shlex.join(command), flush=True)
    TOOL_PROCESS.run_executable(command, cwd=ROOT, timeout=180, check=True)


@pytest.fixture(scope="module")
def ops_plugin() -> Path:
    path = os.environ.get("SGLANG_OPS_DEEPSEEK_V41_SO")
    if not path:
        pytest.skip("Set SGLANG_OPS_DEEPSEEK_V41_SO to the installed DeepSeek ops plugin on 4 GPUs")
    plugin = Path(path).resolve(strict=True)
    assert plugin.is_file()
    return plugin


@pytest.fixture(scope="module")
def probe_dir(tmp_path_factory: pytest.TempPathFactory, ops_plugin: Path) -> Path:
    output = os.environ.get("SGLANG_ENGRAM_PROBE_DIR")
    directory = Path(output).resolve() if output else tmp_path_factory.mktemp("engram")
    directory.mkdir(parents=True, exist_ok=True)
    print(f"Testing {ops_plugin}")
    for source in (MODEL / "src/engram/host_table.cpp", MODEL / "src/checkpoint.cpp"):
        _run([*CXX, "-c", str(source), "-o", str(directory / source.with_suffix(".o").name)])
    return directory


@pytest.mark.parametrize("name", ["engram_host_mapping", "engram_host_parity"])
def test_engram_host_offload(name: str, probe_dir: Path, ops_plugin: Path) -> None:
    binary = str(probe_dir / name)
    arguments = [binary, "--lmcache-disable"]
    if name == "engram_host_mapping":
        extra = [f"-Wl,--wrap={symbol}" for symbol in WRAPPED]
    else:
        extra = [
            str(MODEL / "src/target_cleanup.cpp"),
            str(ops_plugin),
            f"-Wl,-rpath,{ops_plugin.parent}",
        ]
        arguments.append(str(ops_plugin))
    _run(
        [
            *CXX,
            str(MODEL / "tests" / f"{name}.cpp"),
            str(probe_dir / "host_table.o"),
            str(probe_dir / "checkpoint.o"),
            *extra,
            *LINK,
            "-o",
            binary,
        ]
    )
    _run(arguments)
