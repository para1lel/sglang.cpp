"""Verify default TP2 prefix reuse and capacity eviction without LMCache."""

from __future__ import annotations

import argparse
import json
import re
import sys
from http import HTTPStatus
from importlib import import_module
from pathlib import Path
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "api-protocols/tests"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "prefix"))

from live_controls import RUNNING, WAITING, Controls, parse_metrics

http = import_module("media.http_routes")
PREFIX = import_module("serving_cache").PREFIX

PAGE_ROWS = 128
PAGES = 16
SLOTS = 4
SUBJECT_ROWS = 256
OUTPUT_ROWS = 8
UNBACKED_EVICTIONS = "prefix_unbacked_evictions_total"
REMOTE_ZERO = (
    "lmcache_enabled",
    "lmcache_available",
    "lmcache_lookup_misses_total",
    "lmcache_io_errors_total",
    "lmcache_stores_total",
    "lmcache_pending_stores",
    "lmcache_lookup_nanoseconds_total",
    "lmcache_write_nanoseconds_total",
    "lmcache_restore_nanoseconds_total",
    "prefix_backups_started_total",
    "prefix_backups_completed_total",
    "prefix_backups_failed_total",
    "prefix_backed_evictions_total",
    *(
        f"lmcache_{family}_{direction}_bytes_total"
        for family in ("gqa", "gdn", "draft")
        for direction in ("read", "written")
    ),
)
HBM_METRICS = (
    UNBACKED_EVICTIONS,
    "prefix_gqa_page_capacity",
    "prefix_gdn_slot_capacity",
    "prefix_gqa_resident_tokens_total",
    "prefix_gdn_resident_tokens_total",
    "prefix_cache_draft_cached_rows_total",
)
PREFILL_ROWS = re.compile(r"^batch prefill_rows=([\d,]+) ", re.MULTILINE)
VERIFIED_ROWS = re.compile(r"^batch mtp .* verified=(\d+) ", re.MULTILINE)
RANK_REMOTE = re.compile(r"^sglang_cpp:lmcache_rank\d+_\w+\{[^}]*\} (\d+)$", re.MULTILINE)


def settle(args: argparse.Namespace, port: int, label: str) -> dict[str, int]:
    deadline = monotonic() + 10
    names = tuple("sglang_cpp:" + name for name in (*REMOTE_ZERO, *HBM_METRICS))
    while monotonic() < deadline:
        status, _, raw = http.exchange(port, "/metrics")
        assert status == HTTPStatus.OK, (status, raw)
        text = raw.decode()
        values = parse_metrics(text, (*names, RUNNING, WAITING))
        if values[RUNNING] == values[WAITING] == 0:
            break
        sleep(0.02)
    else:
        raise AssertionError(f"Requests did not retire after {label}")
    (args.evidence / f"{label}.prom").write_bytes(raw)
    result = {name.removeprefix("sglang_cpp:"): values[name] for name in names}
    assert not any(result[name] for name in REMOTE_ZERO), (label, result)
    assert all(int(value) == 0 for value in RANK_REMOTE.findall(text)), (label, text)
    return result


def rows(count: int) -> list[int]:
    return (PREFIX * ((count + len(PREFIX) - 1) // len(PREFIX)))[:count]


def generate(
    args: argparse.Namespace,
    port: int,
    label: str,
    body: dict,
    cached: int,
) -> tuple[list[int], str, dict]:
    reply = http.capture(args, label, port, http.GENERATE, body)
    budget = body["sampling_params"]["max_new_tokens"]
    return http.native_result(reply, body["input_ids"], budget, cached)


def trace_rows(log: Path, offset: int) -> tuple[int, int]:
    with log.open("rb") as stream:
        stream.seek(offset)
        trace = stream.read().decode()
    prefill = sum(int(row) for batch in PREFILL_ROWS.findall(trace) for row in batch.split(","))
    return prefill, sum(map(int, VERIFIED_ROWS.findall(trace)))


def subject(args: argparse.Namespace, port: int, log: Path, *, mtp: bool) -> dict[str, object]:
    label = "mtp" if mtp else "target-only"
    body = http.native_text(rows(SUBJECT_ROWS), OUTPUT_ROWS)
    body["cache_salt"] = label
    if not mtp:
        body["sampling_params"]["presence_penalty"] = 0.125

    before = settle(args, port, f"{label}-before")
    begin = log.stat().st_size
    cold = generate(args, port, f"{label}-cold", body, 0)
    after_cold = settle(args, port, f"{label}-cold")
    assert trace_rows(log, begin)[0] == SUBJECT_ROWS, label
    begin = log.stat().st_size
    warm = generate(args, port, f"{label}-warm", body, SUBJECT_ROWS)
    after_warm = settle(args, port, f"{label}-warm")
    assert warm == cold, (label, cold, warm)
    for family in ("gqa", "gdn"):
        name = f"prefix_{family}_resident_tokens_total"
        assert after_warm[name] - after_cold[name] == SUBJECT_ROWS, (label, after_warm)
    draft = "prefix_cache_draft_cached_rows_total"
    assert (after_warm[draft] > after_cold[draft]) == mtp, (label, after_cold, after_warm)
    warm_prefill, verified_rows = trace_rows(log, begin)
    assert warm_prefill == 0, (label, warm_prefill)
    assert (verified_rows > 0) == mtp, (label, verified_rows)

    pressure = http.native_text(rows(PAGES * PAGE_ROWS - 1), 1)
    pressure["cache_salt"] = f"{label}-pressure"
    generate(args, port, f"{label}-pressure", pressure, 0)
    after_pressure = settle(args, port, f"{label}-pressure")
    assert after_pressure[UNBACKED_EVICTIONS] > after_warm[UNBACKED_EVICTIONS], after_pressure
    begin = log.stat().st_size
    recomputed = generate(args, port, f"{label}-recomputed", body, 0)
    after_recompute = settle(args, port, f"{label}-recomputed")
    assert recomputed == cold, (label, cold, recomputed)
    prefill_rows, verified_after_eviction = trace_rows(log, begin)
    assert prefill_rows == SUBJECT_ROWS, (label, prefill_rows)
    assert (verified_after_eviction > 0) == mtp, (label, verified_after_eviction)
    return {
        "verified_rows": verified_rows,
        "cached_tokens": [0, SUBJECT_ROWS, 0],
        "recomputed_prefill_rows": prefill_rows,
        "pressure_evictions": after_pressure[UNBACKED_EVICTIONS] - after_warm[UNBACKED_EVICTIONS],
        "output_ids": cold[0],
        "metrics": [before, after_cold, after_warm, after_pressure, after_recompute],
    }


def replay_boundaries(args: argparse.Namespace, port: int, log: Path) -> list[dict[str, int]]:
    results = []
    for end, checkpoint in ((63, 0), (130, 128)):
        for mode in ("target", "mtp"):
            label = f"{mode}-{end}"
            body = http.native_text(rows(end), 1)
            body["cache_salt"] = label
            if mode == "target":
                body["sampling_params"]["presence_penalty"] = 0.125
            begin = log.stat().st_size
            cold = generate(args, port, f"{label}-cold", body, 0)
            before = settle(args, port, f"{label}-cold")
            assert trace_rows(log, begin)[0] == end, label
            begin = log.stat().st_size
            warm = generate(args, port, f"{label}-warm", body, checkpoint)
            after = settle(args, port, f"{label}-warm")
            assert warm == cold, (label, cold, warm)
            prefill, _ = trace_rows(log, begin)
            assert prefill == end - checkpoint, (label, prefill)
            for family, restored in (("gqa", end), ("gdn", checkpoint)):
                name = f"prefix_{family}_resident_tokens_total"
                assert after[name] - before[name] == restored, (label, name, before, after)
            draft = "prefix_cache_draft_cached_rows_total"
            assert after[draft] - before[draft] == (end - 1 if mode == "mtp" else 0), label
            results.append(
                {"prompt_rows": end, "cached_tokens": checkpoint, "prefill_rows": prefill}
            )
    return results


def media(args: argparse.Namespace, port: int) -> dict[str, object]:
    info = http.cache_info(args, port, "hbm-media", enabled=False)
    assert info["tp_size"] == 1, info
    assert info["enable_multimodal"] is True, info
    assert info["resident_prefix_cache"] is True, info
    fixtures = http.checkpoint_media_fixtures()
    stem = {"type": "text", "text": "Describe the visible content. " * 64}
    commands = {
        label: http.chat([fixtures[label]["messages"][0]["content"][0], stem])
        for label in ("image", "changed-pixels")
    }
    _, _, image = http.feature_requests(args)
    subject = commands["image"]
    cold = image(port, "media-cold", subject, 0)
    prompt_rows = len(cold[1])
    assert prompt_rows >= PAGE_ROWS, cold
    checkpoint = http.gdn_checkpoint_rows(prompt_rows)
    assert image(port, "media-warm", subject, checkpoint) == cold
    _, changed_prompt = image(port, "media-changed-pixels", commands["changed-pixels"], 0)
    assert changed_prompt == cold[1], (changed_prompt, cold[1])
    settle(args, port, "media-before-reset")
    Controls(port, args.evidence).reset("hbm-reset")
    assert image(port, "media-after-reset", subject, 0) == cold
    settle(args, port, "media-after-reset")
    return {"cached_tokens": [0, checkpoint, 0, 0], "output_ids": cold[0]}


def disabled(args: argparse.Namespace) -> None:
    with http.serve(args, "hbm-disabled-tp2", "--tp", "2", "--prefix-cache-entries", "0") as (
        port,
        _,
    ):
        info = http.cache_info(args, port, "hbm-disabled", enabled=False)
        assert info["resident_prefix_cache"] is False, info
        body = http.native_text(rows(SUBJECT_ROWS), OUTPUT_ROWS)
        first = generate(args, port, "disabled-cold", body, 0)
        assert generate(args, port, "disabled-repeat", body, 0) == first
        status, _, _ = http.exchange(port, "/metrics")
        assert status == HTTPStatus.NOT_FOUND, status
        Controls(port, args.evidence).reset("disabled-reset", HTTPStatus.NOT_FOUND)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    args.evidence.mkdir(parents=True)
    with http.serve(
        args,
        "hbm-default-tp2",
        "--tp",
        "2",
        "--max-active",
        "2",
        "--prefix-gqa-pages",
        str(PAGES),
        "--prefix-gdn-slots",
        str(SLOTS),
    ) as (port, log):
        info = http.cache_info(args, port, "hbm-default", enabled=False)
        assert info["resident_prefix_cache"] is True, info
        assert (info["tp_size"], info["mtp_steps"]) == (2, 4), info
        ready = settle(args, port, "ready")
        assert (ready["prefix_gqa_page_capacity"], ready["prefix_gdn_slot_capacity"]) == (
            PAGES,
            SLOTS,
        ), ready
        result = {
            "mtp": subject(args, port, log, mtp=True),
            "target_only": subject(args, port, log, mtp=False),
            "replay_boundaries": replay_boundaries(args, port, log),
        }
    with http.serve(args, "hbm-default-media", "--max-active", "2") as (port, _):
        result["media"] = media(args, port)
    disabled(args)
    (args.evidence / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
