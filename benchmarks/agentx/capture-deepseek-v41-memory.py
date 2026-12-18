from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar
from urllib.request import ProxyHandler, build_opener

if TYPE_CHECKING:
    from collections.abc import Iterable

PROXY_CPUS = 4
DEP8_RANKS = 8
DEP8_PROXY_CPUS = 4
CPU_ROOT = Path("/sys/devices/system/cpu")
MAX_PORT = 65535
DEFAULT_FRACTION = 0.92
DEFAULT_CONCURRENCY = 256
TOPOLOGY_SHAPES: dict[str, tuple[int, int, int]] = {
    "tp2": (2, 1, 1),
    "tep2": (2, 1, 2),
    "tp4": (4, 1, 1),
    "tep4": (4, 1, 4),
    "dep4": (1, 4, 4),
    "dep8": (1, 8, 8),
}
TOPOLOGIES = tuple(TOPOLOGY_SHAPES)
MODEL = "DeepSeek-V4.1-Flash"
CONTEXT = 1_048_576
T = TypeVar("T")
NATIVE_PLAN = re.compile(rf"^{re.escape(MODEL)} rank=(\d+) phase=cache-plan (.+)$", re.MULTILINE)
WORKER = r"^\(Worker_(?:DP|TP)(\d+)(?:_EP\d+)? pid=\d+\)[^\n]*?"
VLLM_FIT = re.compile(
    WORKER + r"(\d+) KV cache blocks \([\d.]+ GiB\) fit within the requested ([\d.]+) GiB\.",
    re.MULTILINE,
)
VLLM_COMMIT = re.compile(
    WORKER + r"Extended KV cache to (\d+) blocks \(([\d.]+) GiB\)\.", re.MULTILINE
)
VLLM_CACHE_LABEL = re.compile(r'(\w+)="([^"\\]*)"')


def require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def unique_field(log: str, name: str) -> str:
    values = re.findall(rf"^{name}=(.+)$", log, re.MULTILINE)
    require(len(values) == 1, f"Expected exactly one {name} in the launch log")
    return values[0]


def optional_field(log: str, name: str) -> str | None:
    values = re.findall(rf"^{name}=(.+)$", log, re.MULTILINE)
    if not values:
        return None
    require(len(values) == 1, f"Expected at most one {name} in the launch log")
    return values[0]


def by_expected_ranks(
    entries: Iterable[tuple[int, T]], expected: range, description: str
) -> dict[int, T]:
    pairs = list(entries)
    ranks = dict(pairs)
    require(len(pairs) == len(expected) and ranks.keys() == set(expected), description)
    return ranks


def request(url: str, path: str) -> str:
    opener = build_opener(ProxyHandler({}))
    with opener.open(url + path, timeout=10) as response:
        return response.read().decode()


def resolve_topology(log: str, requested: str | None) -> tuple[str, int, int]:
    logged_topology = optional_field(log, "topology")
    topology = requested or logged_topology or "dep4"
    require(topology in TOPOLOGY_SHAPES, f"Unsupported topology {topology}")
    if requested and logged_topology:
        require(requested == logged_topology, "Requested topology differs from launch log")
    expected_tp, expected_dp, _ = TOPOLOGY_SHAPES[topology]
    logged_dp = optional_field(log, "dp_size")
    if logged_dp is not None:
        require(int(logged_dp) == expected_dp, "Launch log dp_size disagrees with topology")
    logged_tp = optional_field(log, "tp_size")
    if logged_tp is not None:
        require(int(logged_tp) == expected_tp, "Launch log tp_size disagrees with topology")
    return topology, expected_dp, expected_tp * expected_dp


def _process(log: str, name: str, launcher: int, cpus: list[int]) -> dict[str, Any]:
    pid = int(unique_field(log, f"{name}_pid"))
    proc = Path(f"/proc/{pid}")
    status = (proc / "status").read_text(encoding="ascii")
    require(
        re.search(rf"^PPid:\s+{launcher}$", status, re.MULTILINE) and os.getpgid(pid) == pid,
        f"Unexpected {name} parent or process group",
    )
    allowed = set(cpus)
    require(
        unique_field(log, f"{name}_cpus") == ",".join(map(str, cpus))
        and os.sched_getaffinity(pid) == allowed,
        f"Unexpected {name} CPU allocation, expected {cpus}",
    )
    for task in (proc / "task").iterdir():
        with contextlib.suppress(ProcessLookupError):
            require(
                os.sched_getaffinity(int(task.name)) <= allowed,
                f"{name} thread {task.name} outside CPU allocation {cpus}",
            )
    digest = hashlib.sha256()
    with (proc / "exe").open("rb") as executable:
        while block := executable.read(1 << 20):
            digest.update(block)
    sha = digest.hexdigest()
    require(sha == unique_field(log, f"{name}_sha256"), f"Unexpected live {name} executable")
    return {"pid": pid, "sha256": sha, "cpus": cpus}


def _core_groups(cpus: list[int]) -> list[list[int]]:
    allowed = set(cpus)
    groups: dict[frozenset[int], list[int]] = {}
    for cpu in cpus:
        path = CPU_ROOT / f"cpu{cpu}/topology/thread_siblings_list"
        mask: set[int] = set()
        for item in path.read_text(encoding="ascii").split(","):
            match = re.fullmatch(r"(\d+)(?:-(\d+))?", item.strip())
            if match is None:
                raise ValueError(f"Invalid sibling list in {path}")
            first = int(match[1])
            last = int(match[2] or match[1])
            require(first <= last, f"Invalid sibling range in {path}")
            mask.update(range(first, min(last, cpus[-1]) + 1))
        groups.setdefault(frozenset(mask & allowed), []).append(cpu)
    for siblings, members in groups.items():
        require(siblings == set(members), f"Inconsistent sibling lists for CPUs {members}")
    return list(groups.values())


def _processes(log: str, launcher: int, dp_size: int) -> dict[str, dict[str, Any]]:
    cpus = sorted(os.sched_getaffinity(launcher))
    per_proxy = DEP8_PROXY_CPUS if dp_size >= DEP8_RANKS else PROXY_CPUS
    reserved = 2 * per_proxy
    try:
        cores = _core_groups(cpus)
    except (OSError, ValueError):
        sharing = "topology_unavailable"
    else:
        sharing = "insufficient_cores" if len(cores) < dp_size + reserved else None
    require(optional_field(log, "cpu_sharing") == sharing, "Unexpected gateway CPU sharing")
    if sharing:
        return {name: _process(log, name, launcher, cpus) for name in ("native", "envoy", "epp")}
    allocations = {
        "native": cores[:-reserved],
        "envoy": cores[-reserved:-per_proxy],
        "epp": cores[-per_proxy:],
    }
    return {
        name: _process(log, name, launcher, sorted(cpu for core in group for cpu in core))
        for name, group in allocations.items()
    }


def _argv(pid: int) -> list[str]:
    return Path(f"/proc/{pid}/cmdline").read_bytes().decode().rstrip("\0").split("\0")


def _listeners(owners: dict[int, int], native: int) -> None:
    sockets: dict[str, int] = {}
    for pid in set(owners.values()):
        for fd in Path(f"/proc/{pid}/fd").iterdir():
            with contextlib.suppress(FileNotFoundError):
                link = str(fd.readlink())
                if link.startswith("socket:"):
                    sockets[link] = pid
    listening: set[int] = set()
    for family in ("tcp", "tcp6"):
        with Path(f"/proc/net/{family}").open(encoding="ascii") as table:
            next(table)
            for line in table:
                fields = line.split()
                if fields[3] != "0A":
                    continue
                host, raw_port = fields[1].split(":")
                port = int(raw_port, 16)
                pid = sockets.get(f"socket:[{fields[9]}]")
                if port not in owners and (pid is None or pid == native):
                    continue
                require(
                    host == "0100007F" and port not in listening,
                    f"Expected only one IPv4 loopback listener on port {port}",
                )
                require(
                    port in owners and pid == owners[port],
                    f"Unexpected listener PID {pid} on 127.0.0.1:{port}",
                )
                listening.add(port)
    require(listening == owners.keys(), f"Missing loopback listeners: {owners.keys() - listening}")


def _picker(log: str, runtime: Path, pid: int, port: int) -> None:
    command = _argv(pid)
    require(
        command == shlex.split(unique_field(log, "epp_command"))
        and Path(command[0]).name == "llm-d-epp-1.1.0-loopback-trailers"
        and Path(command[0]).samefile(f"/proc/{pid}/exe"),
        "Expected the live loopback build of llm-d EPP 1.1.0",
    )
    expected = {
        f"--config-file={runtime}/epp.yaml",
        f"--grpc-port={port}",
        f"--grpc-health-port={port + 1}",
        f"--metrics-port={port + 2}",
        "--secure-serving=true",
        f"--cert-path={runtime}",
        f"--client-ca-file={runtime}/ca.crt",
        "--drain-timeout=1s",
    }
    flags = {option.partition("=")[0] for option in command[1:]}
    require(
        expected.issubset(command) and len(flags) == len(command) - 1,
        "Unexpected EPP ports, configuration, drain or mTLS settings",
    )


def _gateway(log: str, url: str, command: list[str], dp_size: int) -> dict[str, Any]:
    gateway = int(unique_field(log, "gateway_port"))
    backend = int(unique_field(log, "backend_port"))
    epp = int(unique_field(log, "epp_port"))
    health = int(unique_field(log, "epp_health_port"))
    metrics = int(unique_field(log, "epp_metrics_port"))
    require(
        unique_field(log, "gateway_ready") == "1"
        and url == unique_field(log, "server_ready") == f"http://127.0.0.1:{gateway}",
        f"Native DEP{dp_size} replay requires the ready llm-d gateway URL",
    )
    require(
        0 < gateway < metrics <= MAX_PORT
        and backend == gateway + 1
        and epp == backend + dp_size
        and health == epp + 1
        and metrics == epp + 2
        and command[command.index("--port") + 1] == str(backend),
        f"Inconsistent native DEP{dp_size} gateway, backend or EPP ports",
    )
    runtime = Path(unique_field(log, "gateway_runtime"))
    logs = Path(unique_field(log, "gateway_logs"))
    require(runtime.is_absolute() and (runtime / "admin.sock").is_socket(), "Missing Envoy admin")
    require(logs.is_absolute() and logs.is_dir(), "Missing gateway log directory")
    launcher = int(unique_field(log, "gateway_pid"))
    processes = _processes(log, launcher, dp_size)
    native = processes["native"]["pid"]
    require(
        command[command.index("--plugin-manifest") - 1 :] == _argv(native),
        "Native launch command differs from the live process",
    )
    picker = processes["epp"]["pid"]
    _picker(log, runtime, picker, epp)
    envoy = processes["envoy"]["pid"]
    envoy_command = _argv(envoy)
    require(
        envoy_command == shlex.split(unique_field(log, "envoy_command"))
        and str(runtime / "envoy.yaml") in envoy_command,
        "Envoy launch command differs from the live gateway",
    )
    listeners = {gateway: envoy, epp: picker, health: picker, metrics: picker}
    listeners.update(dict.fromkeys(range(backend, epp), native))
    _listeners(listeners, native)
    return {
        "gateway_pid": launcher,
        "gateway_port": gateway,
        "backend_port": backend,
        "epp_port": epp,
        "health_port": health,
        "metrics_port": metrics,
        "runtime": str(runtime),
        "logs": str(logs),
        "processes": processes,
    }


def _native_launch(log: str, url: str, dp_size: int) -> dict[str, Any]:
    command = shlex.split(unique_field(log, "server"))
    require(
        not any(flag.partition("=")[0] == "--dep-cache-pages" for flag in command),
        "Native AgentX requires automatic cache pages",
    )
    require(command[command.index("--dp") + 1] == str(dp_size), "Unexpected native DP size")
    if dp_size > 1:
        return {"gateway": _gateway(log, url, command, dp_size)}
    port = command[command.index("--port") + 1]
    require(url == f"http://127.0.0.1:{port}", "Replay URL differs from the native launch")
    return {}


def native_memory(
    log: str, url: str, fraction: float, dp_size: int, world_size: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    expected_ranks = range(world_size)
    request(url, "/ready")
    info = json.loads(request(url, "/server_info"))
    require(info["dp_size"] == dp_size, "Native live DP size differs from launch")
    require(
        math.isclose(float(info["gpu_memory_utilization"]), fraction, abs_tol=5e-7),
        "Native effective memory fraction differs from the launch",
    )
    plans = by_expected_ranks(
        (
            (int(rank), {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", plan)})
            for rank, plan in NATIVE_PLAN.findall(log)
        ),
        expected_ranks,
        "Expected one native cache plan per rank",
    )
    pools = info["device_memory_pools"]
    page_bytes = int(info["dep_page_bytes"])
    page_count = int(info["dep_cache_pages_per_rank"])
    require(len(pools) == world_size and page_bytes > 0 and page_count > 0, "Invalid native cache")
    for rank, pool in enumerate(pools):
        plan = plans[rank]
        require(
            plan["requested_pages"] == 0
            and plan["page_capacity"] == page_count
            and plan["page_bytes"] == page_bytes
            and plan["cache_bytes"] == page_count * page_bytes,
            f"Native rank {rank} did not allocate the automatic page plan",
        )
        require(
            0 < plan["cache_bytes"] <= plan["hbm_budget_bytes"] <= pool["capacity_bytes"]
            and plan["hbm_capacity_bytes"] == pool["capacity_bytes"]
            and plan["hbm_budget_bytes"] == pool["budget_bytes"]
            and plan["fixed_bytes"] + plan["cache_bytes"] + plan["workspace_reserve_bytes"]
            <= plan["hbm_budget_bytes"],
            f"Native rank {rank} cache plan disagrees with the live memory budget",
        )
        plan["device"] = pool["device"]
    extra: dict[str, Any] = {
        "lmcache_enabled": bool((info.get("lmcache") or {}).get("enabled", False)),
    }
    if "engram_offload" in info:
        extra["engram_offload"] = info["engram_offload"]
    return [plans[rank] for rank in expected_ranks], extra


def vllm_memory(
    log: str, url: str, fraction: float, dp_size: int, world_size: int
) -> list[dict[str, Any]]:
    expected_ranks = range(world_size)
    command = shlex.split(unique_field(log, "engine"))
    require(url == unique_field(log, "server_ready"), "Replay URL differs from the vLLM server")
    require(
        not any(flag.partition("=")[0] == "--kv-cache-memory-bytes" for flag in command),
        "vLLM AgentX requires automatic cache bytes",
    )
    metrics = request(url, "/metrics")
    configurations = [
        dict(VLLM_CACHE_LABEL.findall(line))
        for line in metrics.splitlines()
        if line.startswith("vllm:cache_config_info{")
    ]
    engine_ranks = range(dp_size)
    settings = by_expected_ranks(
        ((int(config["engine"]), config) for config in configurations),
        engine_ranks,
        f"Expected {dp_size} live vLLM cache configuration(s)",
    )
    plans = by_expected_ranks(
        ((int(rank), (int(count), float(gib))) for rank, count, gib in VLLM_FIT.findall(log)),
        expected_ranks,
        "Expected one measured vLLM memory budget per rank",
    )
    committed = by_expected_ranks(
        ((int(rank), (int(count), float(gib))) for rank, count, gib in VLLM_COMMIT.findall(log)),
        expected_ranks,
        "Expected one committed vLLM cache per rank",
    )
    result = []
    for rank in expected_ranks:
        config = settings[rank if dp_size == world_size else 0]
        require(
            float(config["gpu_memory_utilization"]) == fraction
            and config["kv_cache_memory_bytes"] == "None"
            and config["enable_extensible_kv_cache"] == "True",
            f"vLLM rank {rank} did not select the requested automatic memory policy",
        )
        planned_count, budget_gib = plans[rank]
        count, cache_gib = committed[rank]
        require(
            0 < count == int(config["num_gpu_blocks"]) <= planned_count
            and 0 <= cache_gib <= budget_gib
            and budget_gib > 0,
            f"vLLM rank {rank} cache sizing disagrees with the live committed count",
        )
        result.append(
            {
                "block_count": count,
                "block_tokens": int(config["block_size"]),
                "logical_cache_tokens": int(config["kv_cache_size_tokens"]),
                "physical_cache_gib_reported": cache_gib,
                "hbm_budget_gib_reported": budget_gib,
                "fixed_cache_bytes": None,
            }
        )
    return result


def capture(
    path: Path,
    url: str,
    *,
    requested_topology: str | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
) -> dict[str, Any]:
    source = path.read_bytes()
    log = source.decode(errors="replace")
    topology, dp_size, world_size = resolve_topology(log, requested_topology)
    fraction = float(unique_field(log, "gpu_memory_utilization"))
    require(0 < fraction <= 1, "Expected a memory fraction in (0, 1]")
    require(concurrency > 0, "Expected a positive concurrency")
    require(
        unique_field(log, "kv_cache_memory_policy") == "automatic",
        "Expected an automatic-memory AgentX launch",
    )
    uuids = unique_field(log, "gpu_uuids_in_rank_order").split(",")
    require(
        len(set(uuids)) == world_size == len(uuids),
        f"Expected {world_size} distinct GPU UUIDs",
    )
    native = log.startswith("server=") or "\nserver=" in log
    launch = _native_launch(log, url, dp_size) if native else {}
    models = json.loads(request(url, "/v1/models"))["data"]
    require(
        any(model["id"] == MODEL and model.get("max_model_len") == CONTEXT for model in models),
        "Expected the pinned DeepSeek model and context length",
    )
    extra: dict[str, Any] = {}
    if native:
        ranks, extra = native_memory(log, url, fraction, dp_size, world_size)
    else:
        ranks = vllm_memory(log, url, fraction, dp_size, world_size)
    for rank, values in enumerate(ranks):
        values.update(rank=rank, gpu_uuid=uuids[rank])
    suffix = "auto-092" if fraction == DEFAULT_FRACTION else "custom"
    return {
        "engine": "native" if native else "vllm",
        **launch,
        "topology": topology,
        "dp_size": dp_size,
        "world_size": world_size,
        "concurrency": concurrency,
        "benchmark": f"agentx-{topology}-c{concurrency}-{suffix}",
        "url": url,
        "gpu_memory_utilization": fraction,
        "kv_cache_memory_policy": "automatic",
        **extra,
        "startup_log": str(path.resolve()),
        "startup_log_sha256": hashlib.sha256(source).hexdigest(),
        "startup_log_bytes": len(source),
        "ranks": ranks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture live DeepSeek AgentX cache capacity")
    parser.add_argument("startup_log", type=Path)
    parser.add_argument("url")
    parser.add_argument("--topology", choices=TOPOLOGIES, default=None)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    args = parser.parse_args()
    try:
        receipt = capture(
            args.startup_log,
            args.url,
            requested_topology=args.topology,
            concurrency=args.concurrency,
        )
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        parser.exit(1, f"DeepSeek AgentX memory preflight failed: {error}\n")
    print(json.dumps(receipt, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
