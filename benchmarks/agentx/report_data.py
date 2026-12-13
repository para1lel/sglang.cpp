from __future__ import annotations

import bisect
import json
import math
import re
import shlex
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

Row = dict[str, Any]
TOPOLOGY_META: dict[str, tuple[int, int, int]] = {
    "tp2": (2, 1, 1),
    "tep2": (2, 1, 2),
    "tp4": (4, 1, 1),
    "tep4": (4, 1, 4),
    "dep4": (1, 4, 4),
    "dep8": (1, 8, 8),
}
ROLL_WINDOW = 50
MIN_METRICS_SAMPLES = 2
EPOCH_NS_MIN = 1_000_000_000_000_000_000
EX60_SECONDS = 60.0
MIN_SAMPLE_DT = 0.2


@dataclass(frozen=True)
class RunSpec:
    order: int
    run_dir: Path
    label: str | None = None
    topology: str | None = None
    concurrency: int | None = None
    score_path: Path | None = None
    chips: int | None = None
    engine: str = "sglang.cpp"


@dataclass(frozen=True)
class RequestPoint:
    phase: str
    start_ns: int
    end_ns: int
    isl: int
    osl: int
    cached: int
    ttft_ms: float | None
    e2e_ms: float | None
    itl_ms: float | None
    conv_id: str


@dataclass
class ServerSeriesAccum:
    rank_keys: list[str]
    rank_series: dict[str, list[list[float]]]
    chip_avg: list[list[float]] = field(default_factory=list)
    running: list[list[float]] = field(default_factory=list)
    waiting: list[list[float]] = field(default_factory=list)
    total_q: list[list[float]] = field(default_factory=list)
    hit_raw: list[list[float]] = field(default_factory=list)
    in_tps: list[list[float]] = field(default_factory=list)
    dec_tps: list[list[float]] = field(default_factory=list)
    ps_pairs: list[list[float]] = field(default_factory=list)


def parse_run_spec(raw: str, order: int) -> RunSpec:
    parts = shlex.split(raw)
    kv: dict[str, str] = {}
    for token in parts:
        if "=" not in token:
            raise ValueError(f"Expected key=value in --run token: {token!r}")
        key, value = token.split("=", 1)
        kv[key.strip()] = value.strip()
    if "dir" not in kv:
        raise ValueError(f"--run spec must include dir=...: {raw!r}")
    return RunSpec(
        order=order,
        run_dir=Path(kv["dir"]),
        label=kv.get("label"),
        topology=kv.get("topology"),
        concurrency=int(kv["concurrency"]) if "concurrency" in kv else None,
        score_path=Path(kv["score"]) if "score" in kv else None,
        chips=int(kv["chips"]) if "chips" in kv else None,
        engine=kv.get("engine", "sglang.cpp"),
    )


def load_json_optional(path: Path) -> Row | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_bytes())
    return data if isinstance(data, dict) else None


def read_jsonl(path: Path) -> list[Row]:
    if not path.is_file():
        return []
    rows: list[Row] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if stripped:
                item = json.loads(stripped)
                if isinstance(item, dict):
                    rows.append(item)
    return rows


def parse_kv_file(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    result: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line and not line.startswith(" "):
            key, value = line.split("=", 1)
            if re.fullmatch(r"[A-Za-z0-9_]+", key):
                result[key] = value.strip()
    return result


def metric_ms(profile: Row, name: str) -> float | None:
    entry = profile.get("metrics", {}).get(name)
    if not isinstance(entry, dict):
        return None
    val = entry.get("value")
    if not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
        return None
    unit = str(entry.get("unit") or "ms").lower()
    if unit in {"ns", "nanosecond", "nanoseconds"}:
        return float(val) / 1e6
    if unit in {"s", "sec", "second", "seconds"}:
        return float(val) * 1e3
    return float(val)


def metric_int(profile: Row, name: str) -> int | None:
    entry = profile.get("metrics", {}).get(name)
    if not isinstance(entry, dict):
        return None
    val = entry.get("value")
    if isinstance(val, (int, float)) and math.isfinite(val) and val >= 0:
        return round(val)
    return None


def extract_raw_usage(raw: Row) -> tuple[int | None, int | None, int | None]:
    for response in reversed(raw.get("responses") or []):
        data = "\n".join(
            packet["value"]
            for packet in response.get("packets", [])
            if packet.get("name") == "data" and packet.get("value")
        )
        if not data or data == "[DONE]":
            continue
        try:
            frame = json.loads(data)
        except json.JSONDecodeError:
            continue
        usage = frame.get("usage") if isinstance(frame, dict) else None
        if isinstance(usage, dict):
            prompt = usage.get("prompt_tokens")
            comp = usage.get("completion_tokens")
            details = usage.get("prompt_tokens_details")
            cached = details.get("cached_tokens") if isinstance(details, dict) else None
            return (
                int(prompt) if isinstance(prompt, int) and prompt >= 0 else None,
                int(comp) if isinstance(comp, int) and comp >= 0 else None,
                int(cached) if isinstance(cached, int) and cached >= 0 else None,
            )
    return None, None, None


def load_raw_usage_map(run_dir: Path) -> dict[str, tuple[int | None, int | None, int | None]]:
    merged = run_dir / "profile_export_raw.jsonl"
    shards = run_dir / "raw_records"
    paths = [merged] if merged.is_file() else sorted(shards.glob("raw_records_*.jsonl"))
    usage_map: dict[str, tuple[int | None, int | None, int | None]] = {}
    for path in paths:
        for row in read_jsonl(path):
            meta = row.get("metadata") or {}
            req_id = meta.get("x_request_id")
            if isinstance(req_id, str) and req_id:
                usage_map[req_id] = extract_raw_usage(row)
    return usage_map


def load_requests(run_dir: Path) -> dict[str, list[RequestPoint]]:
    usage_map = load_raw_usage_map(run_dir)
    by_phase: dict[str, list[RequestPoint]] = {"profiling": [], "warmup": []}
    for row in read_jsonl(run_dir / "profile_export.jsonl"):
        if row.get("error"):
            continue
        meta = row.get("metadata") or {}
        phase = str(meta.get("benchmark_phase") or "profiling")
        if phase not in by_phase:
            continue
        start_ns = meta.get("request_start_ns")
        end_ns = meta.get("request_end_ns")
        if not isinstance(start_ns, int) or not isinstance(end_ns, int) or end_ns < start_ns:
            continue
        req_id = str(meta.get("x_request_id") or "")
        raw_p, raw_c, raw_cached = usage_map.get(req_id, (None, None, None))
        isl = raw_p if raw_p is not None else (metric_int(row, "input_sequence_length") or 0)
        osl = raw_c if raw_c is not None else (metric_int(row, "output_sequence_length") or 0)
        cached_m = metric_int(row, "usage_cached_tokens")
        cached = min(max(0, raw_cached if raw_cached is not None else (cached_m or 0)), isl)
        ttft_ms = metric_ms(row, "time_to_first_token")
        e2e_ms = metric_ms(row, "request_latency")
        if e2e_ms is None and end_ns > start_ns:
            e2e_ms = (end_ns - start_ns) / 1e6
        itl_ms = metric_ms(row, "inter_token_latency")
        conv_id = str(meta.get("conversation_id") or req_id or len(by_phase[phase]))
        by_phase[phase].append(
            RequestPoint(
                phase, start_ns, end_ns, isl, osl, cached, ttft_ms, e2e_ms, itl_ms, conv_id
            )
        )
    return by_phase


def percentile_sorted(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * pct
    lo = math.floor(idx)
    hi = math.ceil(idx)
    return sorted_vals[lo] + (idx - lo) * (sorted_vals[hi] - sorted_vals[lo])


def downsample_pairs(pairs: list[list[float]], limit: int) -> list[list[float]]:
    n = len(pairs)
    if n <= limit:
        return pairs
    step = (n - 1) / (limit - 1)
    return [pairs[round(i * step)] for i in range(limit)]


def rolling_mean(pairs: list[list[float]], window: int) -> list[list[float]]:
    out: list[list[float]] = []
    acc = 0.0
    for i, (t, val) in enumerate(pairs):
        acc += val
        if i >= window:
            acc -= pairs[i - window][1]
        cnt = min(i + 1, window)
        out.append([round(t, 2), round(acc / cnt, 4)])
    return out


def time_moving_avg(pairs: list[list[float]], window_s: float) -> list[list[float]]:
    out: list[list[float]] = []
    left = 0
    acc = 0.0
    for right, (t, val) in enumerate(pairs):
        acc += val
        while left < right and t - pairs[left][0] > window_s:
            acc -= pairs[left][1]
            left += 1
        out.append([round(t, 2), round(acc / (right - left + 1), 3)])
    return out


def build_log_hist(values: list[int], bins: int = 34) -> Row:
    pos = sorted(float(v) for v in values if v > 0)
    if not pos:
        return {"edges": [], "counts": [], "p50": 0, "p75": 0, "p90": 0, "p95": 0, "mean": 0}
    lo_exp = math.floor(math.log10(max(1.0, pos[0])) * 2) / 2
    hi_exp = math.ceil(math.log10(max(10.0, pos[-1])) * 2) / 2
    if hi_exp <= lo_exp:
        hi_exp = lo_exp + 1.0
    step = (hi_exp - lo_exp) / bins
    edges = [round(lo_exp + i * step, 4) for i in range(bins + 1)]
    counts = [0] * bins
    for val in pos:
        idx = int((math.log10(val) - lo_exp) / step)
        counts[min(max(idx, 0), bins - 1)] += 1
    return {
        "edges": edges,
        "counts": counts,
        "p50": round(percentile_sorted(pos, 0.50), 2),
        "p75": round(percentile_sorted(pos, 0.75), 2),
        "p90": round(percentile_sorted(pos, 0.90), 2),
        "p95": round(percentile_sorted(pos, 0.95), 2),
        "mean": round(sum(pos) / len(pos), 2),
    }


def build_inflight_series(
    reqs: list[RequestPoint], t0_ns: int, duration_s: float, kv_pool_tokens: int | None
) -> tuple[Row, Row, Row, list[list[float]]]:
    grid_n = min(max(int(duration_s / 5), 60), 240)
    step_s = duration_s / max(grid_n - 1, 1)
    intervals = [((r.start_ns - t0_ns) / 1e9, (r.end_ns - t0_ns) / 1e9, r) for r in reqs]
    isl_grid: list[list[float]] = []
    osl_grid: list[list[float]] = []
    dedup_grid: list[list[float]] = []
    active_counts: list[list[float]] = []
    for i in range(grid_n):
        t = i * step_s
        active = [r for s, e, r in intervals if s <= t <= e]
        active_counts.append([round(t, 2), float(len(active))])
        if not active:
            continue
        isl_grid.append([round(t, 2), round(sum(r.isl for r in active) / len(active), 1)])
        osl_grid.append([round(t, 2), round(sum(r.osl for r in active) / len(active), 1)])
        by_conv: dict[str, int] = {}
        for r in active:
            if r.isl > by_conv.get(r.conv_id, 0):
                by_conv[r.conv_id] = r.isl
        dedup_grid.append([round(t, 2), float(sum(by_conv.values()))])
    scatter_isl = downsample_pairs(
        [[round((r.end_ns - t0_ns) / 1e9, 2), float(r.isl)] for r in reqs], 700
    )
    scatter_osl = downsample_pairs(
        [[round((r.end_ns - t0_ns) / 1e9, 2), float(r.osl)] for r in reqs], 700
    )
    cum_dedup: list[list[float]] = []
    acc = 0.0
    for idx, (t, tok) in enumerate(dedup_grid, 1):
        acc += tok
        cum_dedup.append([t, round(acc / idx, 1)])
    return (
        {"scatter": scatter_isl, "ma30": time_moving_avg(isl_grid, 30.0)},
        {"scatter": scatter_osl, "ma30": time_moving_avg(osl_grid, 30.0)},
        {
            "kv_pool_tokens": kv_pool_tokens,
            "scatter": dedup_grid,
            "ma30": time_moving_avg(dedup_grid, 30.0),
            "cum_avg": cum_dedup,
        },
        active_counts,
    )


def build_rolling_and_cum_percentiles(
    pairs: list[tuple[float, float]], *, invert: bool = False
) -> tuple[list[list[float]], list[list[float]], list[list[float]], list[list[float]]]:
    r75: list[list[float]] = []
    r90: list[list[float]] = []
    c75: list[list[float]] = []
    c90: list[list[float]] = []
    window: list[float] = []
    seen: list[float] = []
    for t, val in pairs:
        if val <= 0 or not math.isfinite(val):
            continue
        window.append(val)
        if len(window) > ROLL_WINDOW:
            window.pop(0)
        bisect.insort(seen, val)
        sw = sorted(window)
        w75, w90 = percentile_sorted(sw, 0.75), percentile_sorted(sw, 0.90)
        a75, a90 = percentile_sorted(seen, 0.75), percentile_sorted(seen, 0.90)
        t_r = round(t, 2)
        if invert:
            r75.append([t_r, round(1.0 / w75, 2)])
            r90.append([t_r, round(1.0 / w90, 2)])
            c75.append([t_r, round(1.0 / a75, 2)])
            c90.append([t_r, round(1.0 / a90, 2)])
        else:
            r75.append([t_r, round(w75, 2)])
            r90.append([t_r, round(w90, 2)])
            c75.append([t_r, round(a75, 2)])
            c90.append([t_r, round(a90, 2)])
    return (
        downsample_pairs(r75, 360),
        downsample_pairs(r90, 360),
        downsample_pairs(c75, 360),
        downsample_pairs(c90, 360),
    )


def build_interactivity_and_latency(reqs: list[RequestPoint], t0_ns: int) -> tuple[Row, Row]:
    ordered = sorted(reqs, key=lambda r: r.end_ns)
    tpot_pairs: list[tuple[float, float]] = []
    ttft_pairs: list[tuple[float, float]] = []
    e2e_pairs: list[tuple[float, float]] = []
    for r in ordered:
        t = (r.end_ns - t0_ns) / 1e9
        if r.e2e_ms is not None and r.e2e_ms > 0:
            e2e_pairs.append((t, r.e2e_ms))
            if r.osl > 0:
                tpot_pairs.append((t, (r.e2e_ms / 1000.0) / r.osl))
        if r.ttft_ms is not None and r.ttft_ms > 0:
            ttft_pairs.append((t, r.ttft_ms))
    ir75, ir90, ic75, ic90 = build_rolling_and_cum_percentiles(tpot_pairs, invert=True)
    tr75, tr90, tc75, tc90 = build_rolling_and_cum_percentiles(ttft_pairs, invert=False)
    er75, er90, ec75, ec90 = build_rolling_and_cum_percentiles(e2e_pairs, invert=False)
    inter = {
        "scatter": downsample_pairs([[round(t, 2), round(1.0 / v, 2)] for t, v in tpot_pairs], 800),
        "roll50_p75": ir75,
        "cum_p75": ic75,
        "roll50_p90": ir90,
        "cum_p90": ic90,
    }
    lat = {
        "ttft_scatter": downsample_pairs([[round(t, 2), round(v, 2)] for t, v in ttft_pairs], 800),
        "ttft_roll50_p75": tr75,
        "ttft_cum_p75": tc75,
        "ttft_roll50_p90": tr90,
        "ttft_cum_p90": tc90,
        "e2e_scatter": downsample_pairs([[round(t, 2), round(v, 2)] for t, v in e2e_pairs], 800),
        "e2e_roll50_p75": er75,
        "e2e_cum_p75": ec75,
        "e2e_roll50_p90": er90,
        "e2e_cum_p90": ec90,
    }
    return inter, lat


def align_server_metrics(samples: list[Row], start_ns: int, end_ns: int) -> list[tuple[float, Row]]:
    valid = [s for s in samples if s.get("ok") and isinstance(s.get("ts"), (int, float))]
    if not valid:
        return []
    start_s = start_ns / 1e9
    end_s = end_ns / 1e9
    in_window = [
        (float(s["ts"]) - start_s, s)
        for s in valid
        if start_s - 5.0 <= float(s["ts"]) <= end_s + 5.0
    ]
    if len(in_window) >= MIN_METRICS_SAMPLES:
        return [(max(0.0, t), s) for t, s in in_window]
    if start_ns < EPOCH_NS_MIN:
        t0 = float(valid[0]["ts"])
        dur = max(1.0, (end_ns - start_ns) / 1e9)
        return [(float(s["ts"]) - t0, s) for s in valid if 0.0 <= float(s["ts"]) - t0 <= dur + 5.0]
    return []


def compute_ex60_cum_avg(series: list[list[float]]) -> list[list[float]]:
    out: list[list[float]] = []
    acc = 0.0
    cnt = 0
    for t, val in series:
        if t >= EX60_SECONDS:
            acc += val
            cnt += 1
            out.append([t, round(acc / cnt, 2)])
    if not out and series:
        for i, (t, val) in enumerate(series, 1):
            acc += val
            out.append([t, round(acc / i, 2)])
    return out


def build_server_series(
    aligned: list[tuple[float, Row]],
    reqs: list[RequestPoint],
    t0_ns: int,
    active_counts: list[list[float]],
) -> tuple[Row, Row, Row, Row, Row]:
    ordered = sorted(reqs, key=lambda r: r.end_ns)
    completed = downsample_pairs(
        [[round((r.end_ns - t0_ns) / 1e9, 2), float(i)] for i, r in enumerate(ordered, 1)], 360
    )
    if len(aligned) >= MIN_METRICS_SAMPLES:
        return build_from_metrics_samples(aligned, completed)
    return build_fallback_series(ordered, t0_ns, active_counts, completed)


def record_metrics_delta(
    accum: ServerSeriesAccum, t: float, dt: float, prev_s: Row, cur_s: Row
) -> None:
    if dt <= MIN_SAMPLE_DT:
        return
    dp = max(
        0.0,
        float(cur_s.get("prompt_tokens_total") or 0.0)
        - float(prev_s.get("prompt_tokens_total") or 0.0),
    )
    dh = max(
        0.0,
        float(cur_s.get("prefix_cache_hits_total") or 0.0)
        - float(prev_s.get("prefix_cache_hits_total") or 0.0),
    )
    dg = max(
        0.0,
        float(cur_s.get("generation_tokens_total") or 0.0)
        - float(prev_s.get("generation_tokens_total") or 0.0),
    )
    t_r = round(t, 2)
    accum.in_tps.append([t_r, round(dp / dt, 2)])
    accum.dec_tps.append([t_r, round(dg / dt, 2)])
    if dp > 0:
        accum.hit_raw.append([t_r, round(min(100.0, 100.0 * dh / dp), 2)])


def build_from_metrics_samples(
    aligned: list[tuple[float, Row]], completed: list[list[float]]
) -> tuple[Row, Row, Row, Row, Row]:
    rank_keys = sorted(
        {k for _, s in aligned for k in (s.get("kv_usage_by_rank") or {})},
        key=lambda x: int(x) if x.isdigit() else 0,
    )
    accum = ServerSeriesAccum(rank_keys=rank_keys, rank_series={k: [] for k in rank_keys})
    base = aligned[0][1]
    base_p = float(base.get("prompt_tokens_total") or 0.0)
    base_h = float(base.get("prefix_cache_hits_total") or 0.0)
    prev_t, prev_s = aligned[0]
    for idx, (t, s) in enumerate(aligned):
        t_r = round(t, 2)
        kv_map = s.get("kv_usage_by_rank") or {}
        vals = []
        for rk in rank_keys:
            if rk in kv_map:
                pct = min(max(float(kv_map[rk]) * 100.0, 0.0), 100.0)
                accum.rank_series[rk].append([t_r, round(pct, 2)])
                vals.append(pct)
        if vals:
            accum.chip_avg.append([t_r, round(sum(vals) / len(vals), 2)])
        run_v = float(s.get("running_total") or 0.0)
        wait_v = float(s.get("waiting_total") or 0.0)
        accum.running.append([t_r, round(run_v, 2)])
        accum.waiting.append([t_r, round(wait_v, 2)])
        accum.total_q.append([t_r, round(run_v + wait_v, 2)])
        cum_p = max(0.0, float(s.get("prompt_tokens_total") or 0.0) - base_p)
        cum_h = min(cum_p, max(0.0, float(s.get("prefix_cache_hits_total") or 0.0) - base_h))
        if cum_p > 0:
            accum.ps_pairs.append([t_r, round(100.0 * cum_h / cum_p, 2)])
        if idx > 0:
            record_metrics_delta(accum, t, t - prev_t, prev_s, s)
            prev_t, prev_s = t, s
    return package_server_charts(accum, completed)


def package_server_charts(
    accum: ServerSeriesAccum, completed: list[list[float]]
) -> tuple[Row, Row, Row, Row, Row]:
    chip_vals = sorted(v for _, v in accum.chip_avg)
    kv_util = {
        "source": "server_metrics",
        "ranks": [
            {"name": f"DP {rk}", "pts": downsample_pairs(accum.rank_series[rk], 360)}
            for rk in accum.rank_keys
        ],
        "chip_ma50": downsample_pairs(rolling_mean(accum.chip_avg, ROLL_WINDOW), 360),
        "mean_pct": round(sum(chip_vals) / len(chip_vals), 2) if chip_vals else 0.0,
        "p90_pct": round(percentile_sorted(chip_vals, 0.90), 2) if chip_vals else 0.0,
        "max_pct": round(chip_vals[-1], 2) if chip_vals else 0.0,
    }
    queue = {
        "source": "server_metrics",
        "running": downsample_pairs(accum.running, 360),
        "waiting": downsample_pairs(accum.waiting, 360),
        "total_ma50": downsample_pairs(rolling_mean(accum.total_q, ROLL_WINDOW), 360),
        "completed": completed,
    }
    prefix = {
        "source": "server_metrics",
        "raw": downsample_pairs(accum.hit_raw, 360),
        "ma50": downsample_pairs(rolling_mean(accum.hit_raw, ROLL_WINDOW), 360),
    }
    in_sm = rolling_mean(accum.in_tps, 5)
    dec_sm = rolling_mean(accum.dec_tps, 5)
    tot_sm = [[a[0], round(a[1] + b[1], 2)] for a, b in zip(in_sm, dec_sm, strict=False)]
    tp = {
        "source": "server_metrics",
        "input": downsample_pairs(in_sm, 360),
        "decode": downsample_pairs(dec_sm, 360),
        "total_avg_ex60": downsample_pairs(compute_ex60_cum_avg(tot_sm), 360),
        "input_avg_ex60": downsample_pairs(compute_ex60_cum_avg(in_sm), 360),
        "decode_avg_ex60": downsample_pairs(compute_ex60_cum_avg(dec_sm), 360),
    }
    ps_pairs = downsample_pairs(accum.ps_pairs, 300)
    ps = {
        "source": "server_metrics",
        "t": [p[0] for p in ps_pairs],
        "hit_pct": [p[1] for p in ps_pairs],
        "miss_pct": [round(100.0 - p[1], 2) for p in ps_pairs],
    }
    return kv_util, queue, prefix, tp, ps


def build_fallback_series(
    ordered: list[RequestPoint],
    t0_ns: int,
    active_counts: list[list[float]],
    completed: list[list[float]],
) -> tuple[Row, Row, Row, Row, Row]:
    kv_util = {
        "source": "unavailable",
        "ranks": [],
        "chip_ma50": [],
        "mean_pct": 0.0,
        "p90_pct": 0.0,
        "max_pct": 0.0,
    }
    queue = {
        "source": "client_reconstructed",
        "running": active_counts,
        "waiting": [[t, 0.0] for t, _ in active_counts],
        "total_ma50": rolling_mean(active_counts, 10),
        "completed": completed,
    }
    hit_raw: list[list[float]] = []
    ps_pairs: list[list[float]] = []
    in_pts: list[list[float]] = []
    dec_pts: list[list[float]] = []
    cum_p, cum_h = 0, 0
    bucket_s = 10.0
    b_idx, b_in, b_out, b_hit = 0, 0, 0, 0
    for r in ordered:
        t = (r.end_ns - t0_ns) / 1e9
        cum_p += r.isl
        cum_h += r.cached
        if cum_p > 0:
            ps_pairs.append([round(t, 2), round(100.0 * cum_h / cum_p, 2)])
        cur = int(t // bucket_s)
        if cur > b_idx and (b_in or b_out):
            bt = round((b_idx + 1) * bucket_s, 2)
            in_pts.append([bt, round(b_in / bucket_s, 2)])
            dec_pts.append([bt, round(b_out / bucket_s, 2)])
            if b_in > 0:
                hit_raw.append([bt, round(100.0 * b_hit / b_in, 2)])
            b_in, b_out, b_hit = 0, 0, 0
            b_idx = cur
        b_in += r.isl
        b_out += r.osl
        b_hit += r.cached
    tot_pts = [[a[0], round(a[1] + b[1], 2)] for a, b in zip(in_pts, dec_pts, strict=False)]
    ps_ds = downsample_pairs(ps_pairs, 300)
    return (
        kv_util,
        queue,
        {
            "source": "client_reconstructed",
            "raw": downsample_pairs(hit_raw, 360),
            "ma50": downsample_pairs(rolling_mean(hit_raw, 12), 360),
        },
        {
            "source": "client_reconstructed",
            "input": downsample_pairs(in_pts, 360),
            "decode": downsample_pairs(dec_pts, 360),
            "total_avg_ex60": downsample_pairs(compute_ex60_cum_avg(tot_pts), 360),
            "input_avg_ex60": downsample_pairs(compute_ex60_cum_avg(in_pts), 360),
            "decode_avg_ex60": downsample_pairs(compute_ex60_cum_avg(dec_pts), 360),
        },
        {
            "source": "client_reconstructed",
            "t": [p[0] for p in ps_ds],
            "hit_pct": [p[1] for p in ps_ds],
            "miss_pct": [round(100.0 - p[1], 2) for p in ps_ds],
        },
    )


def build_stage(
    reqs: list[RequestPoint],
    metrics_samples: list[Row],
    kv_pool_tokens: int | None,
) -> Row:
    if not reqs:
        return {"available": False, "duration_s": 0.0, "request_count": 0}
    t0_ns = min(r.start_ns for r in reqs)
    t1_ns = max(r.end_ns for r in reqs)
    duration_s = max(1.0, (t1_ns - t0_ns) / 1e9)
    isl_hist = build_log_hist([r.isl for r in reqs])
    osl_hist = build_log_hist([r.osl for r in reqs])
    inflight_isl, inflight_osl, dedup_inflight, active_counts = build_inflight_series(
        reqs, t0_ns, duration_s, kv_pool_tokens
    )
    interactivity, latency = build_interactivity_and_latency(reqs, t0_ns)
    aligned = align_server_metrics(metrics_samples, t0_ns, t1_ns)
    kv_util, queue, prefix, tp, ps = build_server_series(aligned, reqs, t0_ns, active_counts)
    return {
        "available": True,
        "duration_s": round(duration_s, 2),
        "request_count": len(reqs),
        "isl_hist": isl_hist,
        "osl_hist": osl_hist,
        "inflight_isl": inflight_isl,
        "inflight_osl": inflight_osl,
        "interactivity": interactivity,
        "latency": latency,
        "kv_util": kv_util,
        "queue": queue,
        "prefix_hit_interval": prefix,
        "throughput": tp,
        "prompt_source": ps,
        "dedup_inflight": dedup_inflight,
    }


def resolve_kv_pool_tokens(
    memory_doc: Row | None, metrics_samples: list[Row], dp_size: int
) -> int | None:
    if memory_doc and isinstance(memory_doc.get("ranks"), list) and memory_doc["ranks"]:
        rank0 = memory_doc["ranks"][0]
        if isinstance(rank0, dict):
            if "page_capacity" in rank0:
                return int(rank0["page_capacity"]) * 256 * dp_size
            if "logical_cache_tokens" in rank0:
                return int(rank0["logical_cache_tokens"]) * dp_size
    for sample in metrics_samples:
        cap = sample.get("page_capacity_per_rank")
        ptok = sample.get("page_tokens")
        if (
            isinstance(cap, (int, float))
            and cap > 0
            and isinstance(ptok, (int, float))
            and ptok > 0
        ):
            return round(cap * ptok) * dp_size
    return None


def resolve_kpis(
    topology: str,
    concurrency: int,
    chips: int,
    score_doc: Row | None,
    profiling_reqs: list[RequestPoint],
) -> Row:
    tp, dp, ep = TOPOLOGY_META.get(topology, (1, 4, 4))
    metrics = (score_doc or {}).get("metrics") or {}
    obs = (score_doc or {}).get("observation") or {}
    cov = (score_doc or {}).get("coverage") or {}
    total_in = sum(r.isl for r in profiling_reqs)
    total_out = sum(r.osl for r in profiling_reqs)
    total_cached = sum(r.cached for r in profiling_reqs)
    dur = 0.0
    if profiling_reqs:
        span_ns = max(r.end_ns for r in profiling_reqs) - min(r.start_ns for r in profiling_reqs)
        dur = max(1e-6, span_ns / 1e9)
    out_chip = metrics.get("output_tokens_per_s_per_chip")
    if out_chip is None and dur > 0:
        out_chip = total_out / (dur * chips)
    in_chip = metrics.get("input_tokens_per_s_per_chip")
    if in_chip is None and dur > 0:
        in_chip = total_in / (dur * chips)
    kv_hit = metrics.get("actual_kv_hit_pct")
    if kv_hit is None and total_in > 0:
        kv_hit = 100.0 * total_cached / total_in
    p90_e2e = metrics.get("p90_e2e_normalized_interactivity_output_tokens_per_s_per_user")
    if p90_e2e is None:
        ratios = sorted(
            (r.e2e_ms / 1000.0) / r.osl
            for r in profiling_reqs
            if r.e2e_ms and r.e2e_ms > 0 and r.osl > 0
        )
        p90_e2e = 1.0 / percentile_sorted(ratios, 0.90) if ratios else 0.0
    sub_valid = cov.get("submission_valid")
    run_mode = cov.get("run_mode")
    if sub_valid is True:
        status = "VALID"
    elif run_mode:
        status = str(run_mode).upper()
    else:
        status = "DIAGNOSTIC"
    return {
        "topology_text": f"TP{tp} / DP{dp} / EP{ep}",
        "concurrency": concurrency,
        "kv_hit_pct": round(float(kv_hit or 0.0), 2),
        "theo_kv_hit_pct": (
            round(float(metrics["theoretical_kv_hit_pct"]), 2)
            if metrics.get("theoretical_kv_hit_pct") is not None
            else None
        ),
        "output_tps_per_chip": round(float(out_chip or 0.0), 2),
        "input_tps_per_chip": round(float(in_chip or 0.0), 2),
        "p90_e2e_tok_s_user": round(float(p90_e2e or 0.0), 2),
        "p90_ttft_ms": (
            round(float(metrics["p90_ttft_ms"]), 2)
            if metrics.get("p90_ttft_ms") is not None
            else None
        ),
        "p90_itl_ms": (
            round(float(metrics["p90_itl_ms"]), 2)
            if metrics.get("p90_itl_ms") is not None
            else None
        ),
        "finalized_requests": int(
            (cov.get("finalized") or {}).get("finalized")
            or obs.get("e2e_sample_count")
            or len(profiling_reqs)
        ),
        "status": status,
    }


def load_run_payload(spec: RunSpec) -> tuple[Row, str | None]:
    inv = parse_kv_file(spec.run_dir / "client-invocation.txt")
    status_kv = parse_kv_file(spec.run_dir / "client-status.txt")
    memory_doc = load_json_optional(spec.run_dir / "server-memory.json")
    score_path = spec.score_path
    if score_path is None:
        for cand in (spec.run_dir / "score.json", spec.run_dir.parent / "score.json"):
            if cand.is_file():
                score_path = cand
                break
    score_doc = load_json_optional(score_path) if score_path else None
    topology = (
        spec.topology or (memory_doc or {}).get("topology") or inv.get("topology") or "dep4"
    ).lower()
    tp, dp, ep = TOPOLOGY_META.get(topology, (1, 4, 4))
    chips = spec.chips if spec.chips is not None else (tp * dp)
    concurrency = (
        spec.concurrency
        or int((memory_doc or {}).get("concurrency") or 0)
        or int(inv.get("configured_concurrency") or 0)
        or 64
    )
    label = spec.label or f"{topology.upper()} · c={concurrency}"
    reqs_by_phase = load_requests(spec.run_dir)
    metrics_samples = read_jsonl(spec.run_dir / "server_metrics.jsonl")
    kv_pool_tokens = resolve_kv_pool_tokens(memory_doc, metrics_samples, dp)
    stages = {
        "profiling": build_stage(reqs_by_phase["profiling"], metrics_samples, kv_pool_tokens),
        "warmup": build_stage(reqs_by_phase["warmup"], metrics_samples, kv_pool_tokens),
    }
    kpis = resolve_kpis(topology, concurrency, chips, score_doc, reqs_by_phase["profiling"])
    lmcache_enabled = bool((memory_doc or {}).get("lmcache_enabled", False))
    engram_offload = (memory_doc or {}).get("engram_offload")
    run_date = None
    if "client_start_utc" in status_kv:
        run_date = status_kv["client_start_utc"][:10]
    elif reqs_by_phase["profiling"]:
        first_ns = min(r.start_ns for r in reqs_by_phase["profiling"])
        if first_ns > EPOCH_NS_MIN:
            run_date = datetime.fromtimestamp(first_ns / 1e9, tz=timezone.utc).strftime("%Y-%m-%d")
    payload = {
        "id": f"run-{spec.order}",
        "order": spec.order,
        "label": label,
        "topology": topology,
        "tp": tp,
        "dp": dp,
        "ep": ep,
        "chips": chips,
        "concurrency": concurrency,
        "engine": spec.engine,
        "lmcache_enabled": lmcache_enabled,
        "engram_offload": engram_offload,
        "kv_pool_tokens": kv_pool_tokens,
        "kpis": kpis,
        "stages": stages,
    }
    return payload, run_date
