from __future__ import annotations

import argparse
import json
import math
import re
import signal
import threading
import time
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

METRIC_LINE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+"
    r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|NaN|[+-]?Inf)$"
)
LABEL_PAIR = re.compile(r'(\w+)="([^"\\]*)"')

SUM_METRICS: dict[str, str] = {
    "vllm:prompt_tokens_total": "prompt_tokens_total",
    "vllm:generation_tokens_total": "generation_tokens_total",
    "vllm:prefix_cache_hits_total": "prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total": "prefix_cache_queries_total",
    "vllm:request_prefill_kv_computed_tokens_sum": "prefill_computed_tokens_sum",
    "vllm:num_requests_running": "vllm_running_total",
    "vllm:num_requests_waiting": "vllm_waiting_total",
    "sglang_cpp:dep_matched_rows_total": "dep_matched_rows_total",
    "sglang_cpp:dep_fresh_rows_total": "dep_fresh_rows_total",
    "sglang_cpp:dep_replay_rows_total": "dep_replay_rows_total",
    "sglang_cpp:dep_draft_rows_total": "dep_draft_rows_total",
    "sglang_cpp:dep_accepted_draft_rows_total": "dep_accepted_draft_rows_total",
}

SCALAR_METRICS: dict[str, str] = {
    "sglang_cpp:dep_rank_count": "dep_rank_count",
    "sglang_cpp:dep_page_tokens": "page_tokens",
    "sglang_cpp:dep_page_bytes": "page_bytes",
    "sglang_cpp:dep_page_capacity_per_rank": "page_capacity_per_rank",
    "sglang_cpp:dep_waves_total": "dep_waves_total",
    "sglang_cpp:prefix_gqa_page_capacity": "prefix_gqa_page_capacity",
    "sglang_cpp:prefix_cache_pages": "prefix_cache_pages",
}

RANK_METRICS: dict[str, tuple[str, str]] = {
    "sglang_cpp:dep_active": ("dep_running_by_rank", "dp_rank"),
    "sglang_cpp:dep_waiting": ("dep_waiting_by_rank", "dp_rank"),
    "sglang_cpp:dep_resident_pages": ("resident_pages_by_rank", "dp_rank"),
    "sglang_cpp:dep_pinned_pages": ("pinned_pages_by_rank", "dp_rank"),
    "vllm:kv_cache_usage_perc": ("vllm_kv_usage_by_rank", "engine"),
    "vllm:num_requests_running": ("vllm_running_by_rank", "engine"),
    "vllm:num_requests_waiting": ("vllm_waiting_by_rank", "engine"),
}


def parse_prometheus(text: str) -> dict[str, Any]:
    sums: dict[str, float] = {}
    scalars: dict[str, float] = {}
    ranks: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = METRIC_LINE.match(line.strip())
        if not match:
            continue
        name, label_str, raw_value = match.groups()
        value = float(raw_value)
        if not math.isfinite(value):
            continue
        labels = dict(LABEL_PAIR.findall(label_str)) if label_str else {}
        if name in SUM_METRICS:
            key = SUM_METRICS[name]
            sums[key] = sums.get(key, 0.0) + value
        if name in SCALAR_METRICS:
            scalars[SCALAR_METRICS[name]] = value
        if name in RANK_METRICS:
            bucket, label_key = RANK_METRICS[name]
            rank_id = labels.get(label_key, "0")
            ranks.setdefault(bucket, {})[rank_id] = value
    return assemble_snapshot(sums, scalars, ranks)


def assemble_snapshot(
    sums: dict[str, float],
    scalars: dict[str, float],
    ranks: dict[str, dict[str, float]],
) -> dict[str, Any]:
    snapshot: dict[str, Any] = {**scalars, **sums}
    resident = ranks.get("resident_pages_by_rank")
    page_cap = scalars.get("page_capacity_per_rank", 0.0)
    if resident and page_cap > 0:
        snapshot["resident_pages_by_rank"] = resident
        snapshot["kv_usage_by_rank"] = {k: v / page_cap for k, v in resident.items()}
    elif "vllm_kv_usage_by_rank" in ranks:
        snapshot["kv_usage_by_rank"] = ranks["vllm_kv_usage_by_rank"]
    if "pinned_pages_by_rank" in ranks:
        snapshot["pinned_pages_by_rank"] = ranks["pinned_pages_by_rank"]
    dep_running = ranks.get("dep_running_by_rank")
    dep_waiting = ranks.get("dep_waiting_by_rank")
    if dep_running:
        snapshot["running_by_rank"] = dep_running
        snapshot["running_total"] = sum(dep_running.values())
    elif "vllm_running_by_rank" in ranks:
        snapshot["running_by_rank"] = ranks["vllm_running_by_rank"]
        snapshot["running_total"] = sums.get("vllm_running_total", 0.0)
    if dep_waiting:
        snapshot["waiting_by_rank"] = dep_waiting
        snapshot["waiting_total"] = sum(dep_waiting.values())
    elif "vllm_waiting_by_rank" in ranks:
        snapshot["waiting_by_rank"] = ranks["vllm_waiting_by_rank"]
        snapshot["waiting_total"] = sums.get("vllm_waiting_total", 0.0)
    return snapshot


def scrape_loop(url: str, output: Path, interval: float, timeout: float) -> None:
    stop = threading.Event()

    def handle_signal(_signum: int, _frame: object) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)
    opener = build_opener(ProxyHandler({}))
    target = url.rstrip("/") + "/metrics"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as stream:
        while not stop.is_set():
            started = time.monotonic()
            record: dict[str, Any] = {"ts": time.time(), "mono": started}
            try:
                with opener.open(target, timeout=timeout) as response:
                    payload = response.read().decode("utf-8", errors="replace")
                record["ok"] = True
                record.update(parse_prometheus(payload))
            except (OSError, URLError, ValueError) as error:
                record["ok"] = False
                record["error"] = str(error)
            stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
            stream.flush()
            elapsed = time.monotonic() - started
            stop.wait(max(0.05, interval - elapsed))


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape /metrics periodically into JSONL")
    parser.add_argument("url")
    parser.add_argument("output", type=Path)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args()
    scrape_loop(args.url, args.output, max(0.2, args.interval), max(0.5, args.timeout))


if __name__ == "__main__":
    main()
