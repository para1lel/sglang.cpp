from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar
from urllib.request import ProxyHandler, build_opener

if TYPE_CHECKING:
    from collections.abc import Iterable

RANKS = range(4)
DEFAULT_FRACTION = 0.92
DEFAULT_CONCURRENCY = 64
TOPOLOGIES = ("tp4", "tep4", "dep4")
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


def resolve_topology(log: str, requested: str | None) -> tuple[str, int]:
    logged_topology = optional_field(log, "topology")
    topology = requested or logged_topology or "dep4"
    require(topology in TOPOLOGIES, f"Unsupported topology {topology}")
    if requested and logged_topology:
        require(requested == logged_topology, "Requested topology differs from launch log")
    expected_dp = 4 if topology == "dep4" else 1
    logged_dp = optional_field(log, "dp_size")
    if logged_dp is not None:
        require(int(logged_dp) == expected_dp, "Launch log dp_size disagrees with topology")
    return topology, expected_dp


def native_memory(log: str, url: str, fraction: float) -> list[dict[str, Any]]:
    command = shlex.split(unique_field(log, "server"))
    port = command[command.index("--port") + 1]
    require(url == f"http://127.0.0.1:{port}", "Replay URL differs from the native launch")
    require(
        not any(flag.partition("=")[0] == "--dep-cache-pages" for flag in command),
        "Native AgentX requires automatic cache pages",
    )
    request(url, "/ready")
    info = json.loads(request(url, "/server_info"))
    require(
        math.isclose(float(info["gpu_memory_utilization"]), fraction, abs_tol=5e-7),
        "Native effective memory fraction differs from the launch",
    )
    plans = by_expected_ranks(
        (
            (int(rank), {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", plan)})
            for rank, plan in NATIVE_PLAN.findall(log)
        ),
        RANKS,
        "Expected one native cache plan per rank",
    )
    pools = info["device_memory_pools"]
    page_bytes = int(info["dep_page_bytes"])
    page_count = int(info["dep_cache_pages_per_rank"])
    require(len(pools) == len(RANKS) and page_bytes > 0 and page_count > 0, "Invalid native cache")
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
    return [plans[rank] for rank in RANKS]


def vllm_memory(log: str, url: str, fraction: float, dp_size: int) -> list[dict[str, Any]]:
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
        RANKS,
        "Expected one measured vLLM memory budget per rank",
    )
    committed = by_expected_ranks(
        ((int(rank), (int(count), float(gib))) for rank, count, gib in VLLM_COMMIT.findall(log)),
        RANKS,
        "Expected one committed vLLM cache per rank",
    )
    result = []
    for rank in RANKS:
        config = settings[rank if dp_size == len(RANKS) else 0]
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
    topology, dp_size = resolve_topology(log, requested_topology)
    fraction = float(unique_field(log, "gpu_memory_utilization"))
    require(0 < fraction <= 1, "Expected a memory fraction in (0, 1]")
    require(concurrency > 0, "Expected a positive concurrency")
    require(
        unique_field(log, "kv_cache_memory_policy") == "automatic",
        "Expected an automatic-memory AgentX launch",
    )
    uuids = unique_field(log, "gpu_uuids_in_rank_order").split(",")
    require(len(set(uuids)) == len(RANKS) == len(uuids), "Expected four distinct GPU UUIDs")
    models = json.loads(request(url, "/v1/models"))["data"]
    require(
        any(model["id"] == MODEL and model.get("max_model_len") == CONTEXT for model in models),
        "Expected the pinned DeepSeek model and context length",
    )
    native = log.startswith("server=") or "\nserver=" in log
    ranks = (
        native_memory(log, url, fraction) if native else vllm_memory(log, url, fraction, dp_size)
    )
    for rank, values in enumerate(ranks):
        values.update(rank=rank, gpu_uuid=uuids[rank])
    suffix = "auto-092" if fraction == DEFAULT_FRACTION else "custom"
    return {
        "engine": "native" if native else "vllm",
        "topology": topology,
        "dp_size": dp_size,
        "concurrency": concurrency,
        "benchmark": f"agentx-{topology}-c{concurrency}-{suffix}",
        "url": url,
        "gpu_memory_utilization": fraction,
        "kv_cache_memory_policy": "automatic",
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
