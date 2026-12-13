from __future__ import annotations

import importlib.util
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Mapping
    from types import ModuleType

AGENTX = Path(__file__).resolve().parents[1] / "benchmarks/agentx"


def _load(monkeypatch: pytest.MonkeyPatch, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, AGENTX / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def _gateway_cpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, siblings: Mapping[int, str | None]
) -> dict[str, str]:
    _load(monkeypatch, "llmd_config")
    gateway = _load(monkeypatch, "llmd_gateway")
    monkeypatch.setattr(gateway, "CPU_ROOT", tmp_path)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(siblings))
    for cpu, entry in siblings.items():
        if entry is not None:
            topology = tmp_path / f"cpu{cpu}" / "topology"
            topology.mkdir(parents=True)
            (topology / "thread_siblings_list").write_text(f"{entry}\n", encoding="ascii")
    with ExitStack() as stack:
        return gateway.Gateway(8000, tmp_path, tmp_path, tmp_path, stack).cpus


def test_gateway_single_thread_cores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    siblings = {cpu: str(cpu) for cpu in range(48)}
    assert _gateway_cpus(tmp_path, monkeypatch, siblings) == {
        "native": ",".join(map(str, range(44))),
        "envoy": "44,45",
        "epp": "46,47",
    }
    assert "cpu_sharing=" not in capsys.readouterr().out


def test_gateway_sparse_affinity_keeps_allowed_siblings_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    siblings = {
        2: "2,34",
        4: "4,36",
        6: "6-7",
        7: "6-7",
        8: "8,40",
        10: "10,42",
        12: "12,44",
        14: "14,46",
        33: "1,33",
        34: "2,34",
        36: "4,36",
        42: "10,42",
        44: "12,44",
        46: "14,46",
    }
    assert _gateway_cpus(tmp_path, monkeypatch, siblings) == {
        "native": "2,4,6,7,8,34,36",
        "envoy": "10,12,42,44",
        "epp": "14,33,46",
    }
    assert "cpu_sharing=" not in capsys.readouterr().out


def test_gateway_seven_physical_cores_share_affinity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    siblings = {cpu: f"{core},{core + 7}" for core in range(7) for cpu in (core, core + 7)}
    assert _gateway_cpus(tmp_path, monkeypatch, siblings) == dict.fromkeys(
        ("native", "envoy", "epp"), "0,1,2,3,4,5,6,7,8,9,10,11,12,13"
    )
    assert "cpu_sharing=insufficient_cores" in capsys.readouterr().out.splitlines()


@pytest.mark.parametrize(
    "entry", [None, "invalid", "14,16"], ids=["missing", "invalid", "asymmetric"]
)
def test_gateway_unavailable_topology_shares_affinity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    entry: str | None,
) -> None:
    siblings: dict[int, str | None] = {cpu: str(cpu) for cpu in range(0, 16, 2)}
    siblings[16] = entry
    assert _gateway_cpus(tmp_path, monkeypatch, siblings) == dict.fromkeys(
        ("native", "envoy", "epp"), "0,2,4,6,8,10,12,14,16"
    )
    assert "cpu_sharing=topology_unavailable" in capsys.readouterr().out.splitlines()
