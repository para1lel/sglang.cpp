from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Mapping
    from types import ModuleType

AGENTX = Path(__file__).resolve().parents[1] / "benchmarks/agentx"
ENVOY_BIN = Path("/data1/shared/dongwu.chen/bin/envoy-1.40.2")
CIRCUIT_BREAKER_LIMIT = 2048
DEP4_CONCURRENCY = 256
DEP8_CONCURRENCY = 512


@dataclass(frozen=True)
class GatewayCase:
    ranks: int
    weight: float
    concurrency: str
    body_limit: str
    max_port: int


def _load(monkeypatch: pytest.MonkeyPatch, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, AGENTX / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def _gateway_cpus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    siblings: Mapping[int, str | None],
    ranks: int = 4,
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
        return gateway.Gateway(8000, tmp_path, tmp_path, tmp_path, stack, ranks=ranks).cpus


def test_gateway_single_thread_cores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    siblings = {cpu: str(cpu) for cpu in range(48)}
    assert _gateway_cpus(tmp_path, monkeypatch, siblings) == {
        "native": ",".join(map(str, range(40))),
        "envoy": "40,41,42,43",
        "epp": "44,45,46,47",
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
        16: "16,48",
        18: "18,50",
        20: "20,52",
        22: "22,54",
        33: "1,33",
        34: "2,34",
        36: "4,36",
        42: "10,42",
        44: "12,44",
        46: "14,46",
        48: "16,48",
        50: "18,50",
        52: "20,52",
        54: "22,54",
    }
    assert _gateway_cpus(tmp_path, monkeypatch, siblings) == {
        "native": "2,4,6,7,8,34,36",
        "envoy": "10,12,14,16,42,44,46,48",
        "epp": "18,20,22,33,50,52,54",
    }
    assert "cpu_sharing=" not in capsys.readouterr().out


def test_gateway_eleven_physical_cores_share_affinity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    siblings = {cpu: f"{core},{core + 11}" for core in range(11) for cpu in (core, core + 11)}
    assert _gateway_cpus(tmp_path, monkeypatch, siblings) == dict.fromkeys(
        ("native", "envoy", "epp"), ",".join(map(str, range(22)))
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


def test_gateway_dep8_cpu_pinning_and_insufficient_cores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    server_cpus = (*range(32), *range(48, 80))
    siblings = {cpu: str(cpu) for cpu in server_cpus}
    assert _gateway_cpus(tmp_path / "ok", monkeypatch, siblings, ranks=8) == {
        "native": ",".join(map(str, (*range(32), *range(48, 72)))),
        "envoy": "72,73,74,75",
        "epp": "76,77,78,79",
    }
    assert "cpu_sharing=" not in capsys.readouterr().out
    small = {cpu: str(cpu) for cpu in range(15)}
    assert _gateway_cpus(tmp_path / "small", monkeypatch, small, ranks=8) == dict.fromkeys(
        ("native", "envoy", "epp"), ",".join(map(str, range(15)))
    )
    assert "cpu_sharing=insufficient_cores" in capsys.readouterr().out.splitlines()


@pytest.mark.parametrize(
    "case",
    [
        GatewayCase(4, 0.015625, "4", "1GiB", 65528),
        GatewayCase(8, 0.015625, "4", "2GiB", 65524),
    ],
    ids=["dep4", "dep8"],
)
def test_gateway_config_and_commands_for_dep4_and_dep8(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: GatewayCase,
) -> None:
    config = _load(monkeypatch, "llmd_config")
    gateway = _load(monkeypatch, "llmd_gateway")
    with tempfile.TemporaryDirectory(prefix="llmd-") as short_dir:
        runtime = Path(short_dir)
        gateway.issue_certificates(runtime)
        config.write_configs(runtime, 17384, runtime, ranks=case.ranks)

        endpoints = json.loads((runtime / "endpoints.yaml").read_text(encoding="utf-8"))[
            "endpoints"
        ]
        assert [(item["rankIndex"], int(item["port"])) for item in endpoints] == [
            (rank, 17385 + rank) for rank in range(case.ranks)
        ]

        epp_cfg = json.loads((runtime / "epp.yaml").read_text(encoding="utf-8"))
        profile_plugins = epp_cfg["schedulingProfiles"][0]["plugins"]
        scorer = next(p for p in profile_plugins if p["pluginRef"] == "endpoint-attribute-scorer")
        assert scorer["weight"] == case.weight

        envoy_cfg = json.loads((runtime / "envoy.yaml").read_text(encoding="utf-8"))
        clusters = {c["name"]: c for c in envoy_cfg["static_resources"]["clusters"]}
        assert (
            clusters["epp"]["load_assignment"]["endpoints"][0]["lb_endpoints"][0]["endpoint"][
                "address"
            ]["socket_address"]["port_value"]
            == 17385 + case.ranks
        )
        epp_http2 = clusters["epp"]["typed_extension_protocol_options"][
            "envoy.extensions.upstreams.http.v3.HttpProtocolOptions"
        ]["explicit_http_config"]["http2_protocol_options"]
        assert epp_http2["max_concurrent_streams"] == CIRCUIT_BREAKER_LIMIT
        for cluster in clusters.values():
            threshold = cluster["circuit_breakers"]["thresholds"][0]
            assert threshold["max_connections"] == CIRCUIT_BREAKER_LIMIT
            assert threshold["max_pending_requests"] == CIRCUIT_BREAKER_LIMIT
            assert threshold["max_requests"] == CIRCUIT_BREAKER_LIMIT

        if ENVOY_BIN.is_file():
            gateway.run_tool(
                runtime, [str(ENVOY_BIN), "--mode", "validate", "-c", str(runtime / "envoy.yaml")]
            )

        epp_cmd = gateway.epp_command(tmp_path, runtime, 17384, ranks=case.ranks)
        assert f"--grpc-port={17385 + case.ranks}" in epp_cmd
        assert f"--grpc-health-port={17386 + case.ranks}" in epp_cmd
        assert f"--metrics-port={17387 + case.ranks}" in epp_cmd
        assert f"--request-body-memory-limit={case.body_limit}" in epp_cmd

        envoy_cmd = gateway.envoy_command(tmp_path, runtime, ranks=case.ranks)
        assert envoy_cmd[envoy_cmd.index("--concurrency") + 1] == case.concurrency

    assert gateway.max_port_for(case.ranks) == case.max_port
    with pytest.raises(ValueError, match=f"1\\.\\.{case.max_port}"):
        gateway.check_ports(case.max_port + 1, ranks=case.ranks)

    parsed_explicit = gateway.parse_cli(
        ["--ranks", str(case.ranks), "17384", str(tmp_path), "server"]
    )
    assert parsed_explicit == (case.ranks, 17384, tmp_path, ["server"])
    parsed_inferred = gateway.parse_cli(
        ["17384", str(tmp_path), "server", "--dp", str(case.ranks), "--port", "17385"]
    )
    assert parsed_inferred[0] == case.ranks


def test_agentx_topology_metadata_and_scoring_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    capture_mod = _load(monkeypatch, "capture-deepseek-v41-memory")
    assert capture_mod.resolve_topology("topology=tp2\ntp_size=2\ndp_size=1\n", None) == (
        "tp2",
        1,
        2,
    )
    assert capture_mod.resolve_topology("topology=tep2\ntp_size=2\ndp_size=1\n", "tep2") == (
        "tep2",
        1,
        2,
    )
    assert capture_mod.resolve_topology("topology=dep8\ntp_size=1\ndp_size=8\n", "dep8") == (
        "dep8",
        8,
        8,
    )

    score_mod = _load(monkeypatch, "score")
    assert score_mod.DEEPSEEK_CONCURRENCY == DEP4_CONCURRENCY
    assert {64, 128, DEP4_CONCURRENCY, DEP8_CONCURRENCY}.issubset(score_mod.ALLOWED_CONCURRENCIES)
    assert score_mod.DEEPSEEK_CHIP_COUNTS == (2, 4, 8)
    ds_agg = {"metadata": {"dataset": {"loader": score_mod.DEEPSEEK_TRACE}}}
    qwen_agg = {"metadata": {"dataset": {"loader": "semianalysis_cc_traces_weka_062126_256k"}}}
    default_policy = score_mod.DeepseekPolicy()
    assert score_mod.is_deepseek_run(ds_agg, 2, default_policy) is True
    assert score_mod.is_deepseek_run(qwen_agg, 2, default_policy) is False
    assert score_mod.is_deepseek_run(ds_agg, 8, default_policy) is True

    report_mod = _load(monkeypatch, "report_data")
    assert report_mod.TOPOLOGY_META["tp2"] == (2, 1, 1)
    assert report_mod.TOPOLOGY_META["tep2"] == (2, 1, 2)
    assert report_mod.TOPOLOGY_META["dep8"] == (1, 8, 8)
    spec = report_mod.parse_run_spec("topology=tp2 concurrency=8 dir=/tmp/run", 0)
    assert spec.chips is None
