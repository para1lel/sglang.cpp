from __future__ import annotations

import json
import os
import sys
from typing import TYPE_CHECKING

import pytest
from test_engram_host_offload import ROOT, TOOL_PROCESS

if TYPE_CHECKING:
    from pathlib import Path

LAUNCHER = ROOT / "benchmarks/agentx/serve-deepseek-v41.sh"
PLUGINS = (
    "model-deepseek-v41",
    "runtime-cuda",
    "tokenizer-codec",
    "inference-engine",
    "serving-http",
)
BOOL_VALUES = ("false", "off", "0", "true", "on", "1")
OFFLOAD = "--engram-host-offload"
DISABLE = "--no-engram-host-offload"
TOPOLOGY_ERROR = "Unsupported topology invalid"
USAGE_EXIT = 2
SERVER = (sys.executable, "runtime.json")


@pytest.mark.parametrize(
    ("arguments", "diagnostic"),
    [
        (["8000", OFFLOAD, *SERVER], TOPOLOGY_ERROR),
        ([OFFLOAD, *SERVER], TOPOLOGY_ERROR),
        ([DISABLE, OFFLOAD, *SERVER], TOPOLOGY_ERROR),
        ([OFFLOAD, "off", *SERVER], TOPOLOGY_ERROR),
        (["8000", *SERVER, f"{OFFLOAD}=0", OFFLOAD], TOPOLOGY_ERROR),
        ([*SERVER, DISABLE, f"{OFFLOAD}=false", OFFLOAD], TOPOLOGY_ERROR),
        ([*SERVER, OFFLOAD, DISABLE], TOPOLOGY_ERROR),
        *(([*SERVER, OFFLOAD, value], TOPOLOGY_ERROR) for value in BOOL_VALUES),
        ([OFFLOAD, "maybe", *SERVER], "Usage:"),
        ([f"{OFFLOAD}=", *SERVER], "Usage:"),
        ([DISABLE, "true", *SERVER], "Usage:"),
        (["8000", *SERVER, OFFLOAD, *SERVER], "Usage:"),
        ([*SERVER, OFFLOAD, ""], "Usage:"),
        ([*SERVER, OFFLOAD, "-1"], "Usage:"),
        ([*SERVER, OFFLOAD, "maybe"], "Usage:"),
        ([*SERVER, f"{OFFLOAD}=maybe"], "Usage:"),
        ([*SERVER, DISABLE, "true"], "Usage:"),
        ([*SERVER, f"{DISABLE}=false"], "Usage:"),
    ],
)
def test_native_engram_options(tmp_path: Path, arguments: list[str], diagnostic: str) -> None:
    manifest = tmp_path / SERVER[1]
    plugins = [{"name": name, "path": f"libsglang-{name}.so"} for name in PLUGINS]
    manifest.write_text(json.dumps({"plugins": plugins}), encoding="utf-8")
    result = TOOL_PROCESS.run_executable(
        [
            "bash",
            LAUNCHER,
            "native-deepseek-v41",
            *arguments,
            "--lmcache-disable",
            "--topology",
            "invalid",
        ],
        cwd=tmp_path,
        env={**os.environ, "SGLANG_HOST_ROOT": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == USAGE_EXIT, result.stderr
    assert diagnostic in result.stderr
