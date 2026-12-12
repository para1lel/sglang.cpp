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


@pytest.mark.parametrize(
    ("options", "diagnostic"),
    [
        *(([OFFLOAD, value], TOPOLOGY_ERROR) for value in BOOL_VALUES),
        ([DISABLE, f"{OFFLOAD}=false", OFFLOAD], TOPOLOGY_ERROR),
        ([OFFLOAD, ""], "Usage:"),
        ([OFFLOAD, "-1"], "Usage:"),
        ([OFFLOAD, "maybe"], "Usage:"),
        ([f"{OFFLOAD}=maybe"], "Usage:"),
        ([DISABLE, "true"], "Usage:"),
        ([f"{DISABLE}=false"], "Usage:"),
    ],
)
def test_native_engram_options(tmp_path: Path, options: list[str], diagnostic: str) -> None:
    manifest = tmp_path / "runtime.json"
    plugins = [{"name": name, "path": f"libsglang-{name}.so"} for name in PLUGINS]
    manifest.write_text(json.dumps({"plugins": plugins}), encoding="utf-8")
    result = TOOL_PROCESS.run_executable(
        [
            "bash",
            LAUNCHER,
            "native-deepseek-v41",
            "8000",
            sys.executable,
            manifest,
            "--lmcache-disable",
            *options,
            "--topology",
            "invalid",
        ],
        env={**os.environ, "SGLANG_HOST_ROOT": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == USAGE_EXIT, result.stderr
    assert diagnostic in result.stderr
