"""Check effective scheduler caps and live admission on a reserved B200."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from http import HTTPStatus
from http.client import HTTPConnection
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, TypedDict
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / ".agents/checks"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "api-protocols/tests"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "sequence-cache/tests/prefix"))
import run_native as native
import test_batch_graph as http
from live_controls import GDN_ENTRIES, Controls
from media import http_routes as media
from tool_process import run_executable, start_executable

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence
    from typing import Unpack

DEFAULT_ACTIVE = 8
MAX_ACTIVE = 32
DEFAULT_TOKENS = 32768
MAX_TOKENS = 32768
SMALL_TOKENS = 64
CACHE_BOUNDARY = 8192
BATCH_TOKENS_FLAG = "--max-num-batched-tokens"
NO_DEVICE = "Query CUDA placement devices: no CUDA-capable device is detected"
BOUNDED_ACTIVE = 4
SINGLE_DRAFT_VERIFICATION_ROWS = 2
MTP_COHORT_SIZE = 2
EAGER_MTP_STEPS = 4
EAGER_COMPLETION_TOKENS = 8
MIN_SMALL_TOKENS = 8
SMALL_TOKEN_CONTROL = 128
HTTP_SERVER_ERROR_LIMIT = 600
LINK_RECEIPT_PREFIX = "sglang-fault-link:"
FAULT_MODEL = "model-qwen-decoder"
FAULT_EXECUTION = "execution-cuda"
FAULT_STATE_LIBRARY = "libsglang-admission-fault-state.so"
ALLOCATION_WRAPS = (
    "_ZN6sglang7decoder11DeviceArena8allocateEm",
    "_ZN6sglang7decoder11DeviceArena7releaseEPv",
    "_ZN6sglang7decoder11Allocations8allocateI13__nv_bfloat16EEPT_m",
)
SYNC_WRAP = "cudaStreamSynchronize"


class BatchLimits(NamedTuple):
    active: int
    tokens: int


class ServerOptions(TypedDict, total=False):
    binary: Path
    environment: dict[str, str]
    lmcache_socket: Path


class LinkRecord(TypedDict):
    record: str
    compiler: str
    flags: list[str]
    objects: list[str]
    files: list[str]


class FaultPlugin(NamedTuple):
    name: str
    original: Path
    wrapped: Path
    link: LinkRecord


@contextmanager
def server(
    args: argparse.Namespace, label: str, flags: Sequence[str], **options: Unpack[ServerOptions]
) -> Generator[tuple[int, Path, Path, native.Json], None, None]:
    output = args.evidence / label
    output.mkdir()
    port = native.choose_port()
    lmcache_socket = options.get("lmcache_socket")
    cache_flags = (
        ["--lmcache-socket", str(lmcache_socket)]
        if lmcache_socket
        else ["--prefix-cache-entries", "0"]
    )
    command = [
        str(options.get("binary") or args.binary),
        "--checkpoint",
        str(args.checkpoint),
        "--port",
        str(port),
        "--trace-batches",
        *cache_flags,
        *flags,
    ]
    log_path = output / "server.log"
    native.write_json(output / "command.json", command)
    with log_path.open("wb") as log:
        process = start_executable(
            command,
            cwd=output,
            stdout=log,
            stderr=log,
            env=options.get("environment"),
            start_new_session=True,
        )
        try:
            health = native.wait_until_ready(process, port, log_path)
            native.write_json(output / "health.json", health)
            yield port, log_path, output, health
        finally:
            native.stop_server(process, None)
    assert process.returncode == 0, log_path


def check_caps(health: native.Json, active: int, tokens: int) -> None:
    for name, expected in (("max_active", active), ("max_num_batched_tokens", tokens)):
        actual = health.get(name)
        details = (f"/health {name}: expected {expected}, got {actual!r}", health)
        assert type(actual) is int, details
        assert actual == expected, details


def scheduler(log: Path, offset: int, width: int) -> list[native.Json]:
    native.await_retirement(log, offset, width)
    steps = http.scheduler(log, offset)
    for step in steps:
        step.setdefault("prefill", [])
        assert 0 <= step["decode"] <= step["width"] <= width, step
        assert not step["width"] or step["prefill"], step
        assert sum(row > 0 for row in step["prefill"]) + step["decode"] <= step["width"], step
    return steps


def check_step_budget(steps: Sequence[native.Json], capacity: int) -> list[int]:
    charges = []
    for step in steps:
        verified = step.get("verification_rows", 0)
        verification_lanes = step.get("verification_lanes", 0)
        assert 0 <= verification_lanes <= step["decode"], step
        assert verified >= verification_lanes, step
        slots = step.get("mtp_slots", {})
        assert all(0 <= slot < len(step["prefill"]) for slot in slots), step
        assert sum(entry["verified"] > 0 for entry in slots.values()) == verification_lanes, step
        assert sum(entry["verified"] for entry in slots.values()) == verified, step
        charged = sum(step["prefill"]) + step["decode"] - verification_lanes + verified
        if step["width"]:
            assert step["step_budget"] == capacity, step
            assert step["target_rows"] == charged, step
        assert charged <= capacity, (capacity, step)
        charges.append(charged)
    return charges


def check_k0_rows(
    steps: Sequence[native.Json], capacity: int, prompt_rows: int, decode_rows: int
) -> int:
    charged = check_step_budget(steps, capacity)
    assert sum(sum(step["prefill"]) for step in steps) == prompt_rows, (prompt_rows, steps)
    assert sum(step["decode"] for step in steps) == decode_rows, (decode_rows, steps)
    return max(charged)


def prompt_case(name: str, length: int, lane: int = 0) -> native.Json:
    tokens = http.FIXTURES["held-out"]["prompt"]
    repetitions = (lane + length + len(tokens) - 1) // len(tokens)
    return {
        "name": name,
        "prompt": (tokens * repetitions)[lane : lane + length],
        "max_tokens": 1,
        "output": [],
    }


def cohort(port: int, cases: Sequence[native.Json]) -> list[native.Json]:
    barrier = threading.Barrier(len(cases))

    def complete(case: native.Json) -> native.Json:
        with native.Stream(port, case, timeout=180) as stream:
            barrier.wait(timeout=15)
            return http.consume(stream, exact=False)

    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        return list(pool.map(complete, cases))


def check_ordinary(
    port: int, log: Path, evidence: Path, limits: BatchLimits, cases: Sequence[native.Json]
) -> int:
    offset = log.stat().st_size
    streams = cohort(port, cases)
    steps = scheduler(log, offset, limits.active)
    native.write_json(evidence, {"streams": streams, "rows": steps})
    return check_k0_rows(
        steps,
        limits.tokens,
        sum(len(case["prompt"]) for case in cases),
        sum(len(stream["tokens"]) - 1 for stream in streams),
    )


def check_bounded(args: argparse.Namespace) -> None:
    cap = args.small_tokens
    limits = BatchLimits(BOUNDED_ACTIVE, cap)
    flags = ["--max-active", str(limits.active), "--mtp-steps", "0", BATCH_TOKENS_FLAG, str(cap)]
    with server(args, "bounded", flags) as (port, log, out, health):
        check_caps(health, *limits)
        for length in (cap - 1, cap, cap + 1):
            case = prompt_case(f"prompt-{length}", length)
            peak = check_ordinary(port, log, out / f"{case['name']}.json", limits, [case])
            assert peak == min(length, cap), (case["name"], peak)
        check_mixed(port, log, out, limits)


def check_mixed(port: int, log: Path, out: Path, limits: BatchLimits) -> None:
    cap = limits.tokens
    short = native.serial_cases(
        port, {"held-out": http.FIXTURES["held-out"]}, out / "mixed-reference.json"
    )["held-out"]
    offset = log.stat().st_size
    prompts = [prompt_case("short-tail", cap - 3), prompt_case("long-tail", cap + 5, 3)]
    with native.Stream(port, short, budget=1024) as decoder:
        decoder.post()
        decoder.open()
        decoder.choice(short["output"][:1], first=True)
        streams = cohort(port, prompts)
        decoder.choice(short["output"][1:2])
        decoder.reset()
        progress = decoder.evidence()
    steps = scheduler(log, offset, limits.active)
    native.write_json(
        out / "mixed.json", {"streams": streams, "cancelled": progress, "rows": steps}
    )
    charged = check_step_budget(steps, cap)
    assert sum(sum(step["prefill"]) for step in steps) == (
        len(short["prompt"]) + sum(len(case["prompt"]) for case in prompts)
    ), steps
    assert any(
        step["decode"] > 0 and sum(step["prefill"]) > 0 and charge == cap
        for step, charge in zip(steps, charged, strict=True)
    ), steps
    assert all(stream["finish"] == "length" for stream in streams), streams
    check_ordinary(port, log, out / "reuse.json", limits, [prompt_case("reuse", cap + 1)])


def check_default(args: argparse.Namespace) -> None:
    with server(args, "default", ["--mtp-steps", "0"]) as (port, log, out, health):
        check_caps(health, DEFAULT_ACTIVE, DEFAULT_TOKENS)
        cases = native.serial_cases(port, http.FIXTURES, out / "serial-reference.json")
        offset = log.stat().st_size
        native.burst(
            port,
            log,
            out / "low-concurrency.json",
            [cases["held-out"], cases["facts"]],
            full_decode=True,
        )
        check_step_budget(scheduler(log, offset, DEFAULT_ACTIVE), DEFAULT_TOKENS)
        check_default_media(port, log, out, cases["held-out"])
        native.check_admission(port, log, out / "queue-and-reuse.json", cases, DEFAULT_ACTIVE)


def check_default_media(port: int, log: Path, out: Path, fixture: native.Json) -> None:
    offset = log.stat().st_size
    with native.Stream(port, fixture, budget=1024, timeout=180) as decoder:
        decoder.post()
        decoder.open()
        decoder.choice(fixture["output"][:1], first=True)
        reply = media.capture(
            argparse.Namespace(evidence=out),
            "default-media",
            port,
            media.CHAT,
            media.chat(media.mixed_content(), 1),
        )
        media.received(reply, 1)
        decoder.choice(fixture["output"][1:2])
        decoder.reset()
    steps = scheduler(log, offset, DEFAULT_ACTIVE)
    native.write_json(out / "mixed-media.json", {"text": decoder.evidence(), "rows": steps})
    check_step_budget(steps, DEFAULT_TOKENS)
    assert any(step["decode"] > 0 and sum(step["prefill"]) > 0 for step in steps), steps


def check_pressure(args: argparse.Namespace) -> None:
    flags = ["--mtp-steps", "0", "--max-active", str(MAX_ACTIVE)]
    with server(args, "pressure", flags) as (port, log, out, health):
        check_caps(health, MAX_ACTIVE, DEFAULT_TOKENS)
        count = DEFAULT_TOKENS // MAX_ACTIVE
        cases = [
            prompt_case(f"lane-{lane}", count + (lane == 0), lane) for lane in range(MAX_ACTIVE)
        ]
        check_ordinary(
            port, log, out / "cohort.json", BatchLimits(MAX_ACTIVE, DEFAULT_TOKENS), cases
        )


def check_explicit(args: argparse.Namespace, width: int) -> None:
    flags = ["--max-active", str(width), "--mtp-steps", "0"]
    with server(args, f"width-{width}", flags) as (port, log, out, health):
        check_caps(health, width, DEFAULT_TOKENS)
        cases = native.serial_cases(port, http.FIXTURES, out / "serial-reference.json")
        if width == 1:
            response = native.request(port, cases["held-out"])
            native.write_json(out / "serial.json", response.evidence())
            reply = media.capture(
                argparse.Namespace(evidence=out),
                "serial-media",
                port,
                media.CHAT,
                media.chat(media.mixed_content(), 1),
            )
            media.received(reply, 1)
        else:
            native.burst(
                port,
                log,
                out / "full-width.json",
                [cases[name] for name in http.DIRECT],
                full_decode=True,
            )
        native.check_admission(port, log, out / "queue-and-reuse.json", cases, width)


def check_mtp(args: argparse.Namespace) -> None:
    cap = 4
    flags = [
        "--max-active",
        str(BOUNDED_ACTIVE),
        "--mtp-steps",
        "1",
        BATCH_TOKENS_FLAG,
        str(cap),
    ]
    with server(args, "mtp", flags) as (port, log, out, health):
        check_caps(health, BOUNDED_ACTIVE, cap)
        fixture = http.FIXTURES["held-out"]
        offset = log.stat().st_size
        streams = http.parallel(port, [fixture, fixture], exact=True)
        steps = scheduler(log, offset, BOUNDED_ACTIVE)
        native.write_json(out / "cohort.json", {"streams": streams, "rows": steps})
        assert max(check_step_budget(steps, cap)) == cap, steps
        verified_slots = {
            slot
            for step in steps
            for slot, entry in step.get("mtp_slots", {}).items()
            if entry["verified"] == SINGLE_DRAFT_VERIFICATION_ROWS
        }
        assert len(verified_slots) == MTP_COHORT_SIZE, steps
        assert any(step["verification_graph_slots"] for step in steps), steps
        for step in steps:
            verified = sum(
                1 << slot for slot, entry in step.get("mtp_slots", {}).items() if entry["verified"]
            )
            assert step["verification_graph_slots"] & ~verified == 0, step
            assert step["graph_slots"] & step["verification_graph_slots"] == 0, step
        assert sum(sum(step["prefill"]) for step in steps) == 2 * len(fixture["prompt"]), steps


def check_wide_mtp(args: argparse.Namespace) -> None:
    flags = ["--mtp-steps", "1"]
    with server(args, "wide-mtp", flags) as (port, log, out, health):
        check_caps(health, DEFAULT_ACTIVE, DEFAULT_TOKENS)
        cases = native.serial_cases(port, http.FIXTURES, out / "serial-reference.json")
        offset = log.stat().st_size
        native.check_admission(port, log, out / "queue-and-reuse.json", cases, DEFAULT_ACTIVE)
        steps = scheduler(log, offset, DEFAULT_ACTIVE)
        native.write_json(out / "steps.json", steps)
        check_step_budget(steps, DEFAULT_TOKENS)
        assert max(step.get("verification_lanes", 0) for step in steps) > BOUNDED_ACTIVE, (
            "No scheduler iteration verified more than one group of lanes"
        )
        for step in steps:
            boundaries = sum(entry["boundary"] for entry in step.get("mtp_slots", {}).values())
            assert step.get("verification_lanes", 0) + boundaries == step["decode"], step
        slots = {
            slot
            for step in steps
            for slot, entry in step.get("mtp_slots", {}).items()
            if entry["drafted"] == 1 and entry["verified"] == SINGLE_DRAFT_VERIFICATION_ROWS
        }
        assert slots == set(range(DEFAULT_ACTIVE)), slots


def check_eager_cache(args: argparse.Namespace) -> None:
    flags = ["--eager", "--max-active", str(BOUNDED_ACTIVE)]
    case = prompt_case("eager-cache", CACHE_BOUNDARY + 1)
    body = {
        "model": media.MODEL,
        "prompt": case["prompt"],
        "max_tokens": EAGER_COMPLETION_TOKENS,
        "return_token_ids": True,
        "temperature": 0,
        "ignore_eos": True,
        "cache_salt": uuid4().hex,
    }
    prime = body | {"prompt": case["prompt"][:-1], "max_tokens": 1}
    with server(args, "eager-cache", flags, lmcache_socket=args.lmcache_socket) as (
        port,
        log,
        out,
        health,
    ):
        check_caps(health, BOUNDED_ACTIVE, DEFAULT_TOKENS)
        evidence = argparse.Namespace(evidence=out)
        info_status, _, raw = media.exchange(port, "/server_info")
        info = json.loads(raw)
        native.write_json(out / "server-info.json", info)
        assert info_status == HTTPStatus.OK, info
        assert info["lmcache_enabled"], info
        assert info["lmcache_available"], info
        assert info["prefix_cache_entries"] == 0, info
        assert info["eager"], info
        assert not info["batch_cuda_graphs"], info
        assert info["mtp_steps"] == EAGER_MTP_STEPS, info
        controls = Controls(port, out)
        before = controls.idle("before-cold")[GDN_ENTRIES]
        cold = media.capture(evidence, "cold", port, media.TEXT, body | {"cache_salt": uuid4().hex})
        after_cold = controls.idle("cold-resident")[GDN_ENTRIES]
        assert after_cold > before, (before, after_cold)
        media.capture(evidence, "prime", port, media.TEXT, prime)
        after_prime = controls.idle("prime-resident")[GDN_ENTRIES]
        assert after_prime > after_cold, (after_cold, after_prime)
        controls.control(
            "profile-start",
            "/start_profile",
            json.dumps(
                {
                    "profile_prefix": "forced-eager",
                    "max_iterations": 16,
                    "profiler_kwargs": {"with_stack": False},
                }
            ).encode(),
        )
        warm = media.capture(evidence, "warm", port, media.TEXT, body)
        profile = json.loads(controls.control("profile-stop", "/stop_profile", b""))
        assert any(step["decode_lanes"] for step in profile["steps"]), profile
        assert all(
            step["graph_slots"] == step["verification_graph_slots"] == 0
            for step in profile["steps"]
        ), profile
        assert cold["usage"]["prompt_tokens_details"]["cached_tokens"] == 0, cold
        assert warm["usage"]["prompt_tokens_details"]["cached_tokens"] == CACHE_BOUNDARY, warm
        for reply in (cold, warm):
            (choice,) = reply["choices"]
            assert choice["finish_reason"] == "length", choice
            assert len(choice["token_ids"]) == EAGER_COMPLETION_TOKENS, choice
        assert cold["choices"] == warm["choices"], (cold, warm)
        native.await_retirement(log, 0, BOUNDED_ACTIVE)
        trace = log.read_bytes()
        assert b"batch graph_slots=" not in trace, log
        assert b"batch verification_graph_slots=" not in trace, log
        assert re.search(rb"batch mtp .* drafted=[1-9]\d* accepted=", trace), log


def check_cli(args: argparse.Namespace) -> None:
    valid = [
        [],
        ["--max-active", "1"],
        ["--max-active", "4"],
        ["--max-active", str(DEFAULT_ACTIVE), BATCH_TOKENS_FLAG, str(DEFAULT_TOKENS)],
        ["--max-active", str(MAX_ACTIVE)],
        [BATCH_TOKENS_FLAG, str(MAX_TOKENS)],
        [BATCH_TOKENS_FLAG, "8192"],
        [BATCH_TOKENS_FLAG, str(args.small_tokens)],
        ["--max-active", "1", "--eager"],
        ["--max-active", "4", "--mtp-steps", "1"],
        ["--max-active", "4", "--mtp-steps", "1", "--eager"],
        ["--mtp-steps", "1"],
        ["--max-active", str(DEFAULT_ACTIVE), "--mtp-steps", "1"],
        ["--mtp-steps", "1", "--prefix-cache-entries", "0"],
        ["--max-active", str(DEFAULT_ACTIVE), "--mtp-k", "4"],
    ]
    invalid = [
        ([BATCH_TOKENS_FLAG, value], BATCH_TOKENS_FLAG)
        for value in ("0", "-1", "wide", str(MAX_TOKENS + 1), "2147483648")
    ]
    invalid.extend(
        [
            (["--max-active", "33"], "--max-active"),
            (["--mtp-steps", "5"], "--mtp-steps"),
            (["--mtp-k", "5"], "--mtp-steps"),
        ]
    )
    invalid.append((["--prefix-cache-entries", "2"], "Only --prefix-cache-entries 0 is supported"))
    command = [
        str(args.binary),
        "--checkpoint",
        str(args.evidence / "no-checkpoint"),
        "--port",
        str(native.choose_port()),
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    records = []
    for flags, expected in [*((flags, NO_DEVICE) for flags in valid), *invalid]:
        result = run_executable(
            [*command, *flags],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        passed = result.returncode == 1 and expected in result.stderr
        if expected != NO_DEVICE:
            passed = (
                passed
                and NO_DEVICE not in result.stderr
                and "Invalid argument " not in result.stderr
            )
        records.append(
            {
                "argv": [*command, *flags],
                "expected": expected,
                "exit": result.returncode,
                "stderr": result.stderr,
                "passed": passed,
            }
        )
    native.write_json(args.evidence / "cli.json", records)
    assert all(record["passed"] for record in records), [
        record for record in records if not record["passed"]
    ]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_link_record(source: Path, target: str) -> LinkRecord:
    script = f"""
        import("core.project.config")
        import("core.project.project")
        import("core.base.json")
        config.load()
        local target = assert(project.target("{target}"))
        local dependency = target:dependfile()
        local record = assert(io.load(dependency))
        print("{LINK_RECEIPT_PREFIX}" .. json.encode({{
            record = dependency,
            objects = target:objectfiles(),
            files = record.files,
            compiler = record.values[1],
            flags = record.values[2]
        }}))
    """
    result = run_executable(
        ["xmake", "lua", "-c", script], cwd=source, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, (target, result.stdout, result.stderr)
    (receipt,) = [
        line.removeprefix(LINK_RECEIPT_PREFIX)
        for line in result.stdout.splitlines()
        if line.startswith(LINK_RECEIPT_PREFIX)
    ]
    return json.loads(receipt)


def fault_manifest(binary: Path, out: Path) -> dict[str, Path]:
    manifest = binary.with_name(f"{binary.name}.runtime.json")
    if not manifest.exists():
        manifest = binary.with_name("runtime.json")
    runtime = json.loads(manifest.read_text(encoding="utf-8"))
    originals = {}
    for plugin in runtime["plugins"]:
        original = (manifest.parent / plugin["path"]).resolve()
        name = plugin["name"]
        if name in {FAULT_MODEL, FAULT_EXECUTION}:
            originals[name] = original
            plugin["path"] = str(out / original.name)
        else:
            plugin["path"] = str(original)
    native.write_json(out / "fault-runtime.json", runtime)
    return originals


def compile_fault_object(
    compiler: str, source: Path, output: Path, includes: Sequence[Path]
) -> list[str]:
    toolkit = Path(os.environ["CONDA_PREFIX"]) / "targets/x86_64-linux"
    return [
        compiler,
        "-std=c++23",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fPIC",
        *(f"-I{directory}" for directory in includes),
        "-isystem",
        str(toolkit / "include"),
        "-c",
        str(source),
        "-o",
        str(output),
    ]


def relink_plugin(
    plugin: FaultPlugin, wrappers: Sequence[Path], symbols: Sequence[str], state: Path
) -> tuple[Path, list[list[str]]]:
    link = plugin.link
    files = link["files"]
    configured = link["objects"]
    recorded = [name for name in files if name.endswith(".o")]
    assert configured, link["record"]
    assert set(configured).issubset(recorded), link["record"]
    objects = [*configured, *(name for name in recorded if name not in configured)]
    if plugin.name == FAULT_MODEL:
        assert any(Path(name).name == "libsglang_decoder.a" for name in files), link["record"]
    baseline = plugin.wrapped.with_name(f"baseline-{plugin.original.name}")
    command = [link["compiler"], "-o"]
    clean = [*command, str(baseline), *objects, *link["flags"]]
    fault = [
        *command,
        str(plugin.wrapped),
        *objects,
        *(str(wrapper) for wrapper in wrappers),
        *(f"-Wl,--wrap={symbol}" for symbol in symbols),
        *link["flags"],
        str(state),
        "-Wl,-rpath,$ORIGIN",
    ]
    return baseline, [clean, fault]


def build_fault_probe(args: argparse.Namespace) -> tuple[Path, list[str]]:
    out, source = args.evidence, args.source
    originals = fault_manifest(args.binary, out)
    model, execution = (
        FaultPlugin(
            name,
            originals[name],
            out / originals[name].name,
            load_link_record(source, f"sglang-{name}"),
        )
        for name in (FAULT_MODEL, FAULT_EXECUTION)
    )
    decoder = source / "packages/model-qwen-decoder"
    wrapper_dir = decoder / "tests/faults"
    decoder_include = decoder / "include"
    state_header = (
        decoder_include / "sglang/model_qwen_decoder/testing/faults/kv_admission_fault_state.h"
    )
    allocations, sync, state = (
        wrapper_dir / f"kv_admission_{suffix}.cpp"
        for suffix in ("fault", "sync_fault", "fault_state")
    )
    allocation_obj, sync_obj, state_obj = (
        out / f"{path.stem}.o" for path in (allocations, sync, state)
    )
    model_includes = [
        source / "packages/model-qwen/include",
        decoder_include,
        source / "packages/execution-cuda/include",
        source / "packages/sequence-cache/include",
        source / "packages/ops-sm100/include",
        source / "packages/parallel-runtime/include",
        source / "packages/generation-scheduler/include",
        source / "core/include",
    ]
    compiler = model.link["compiler"]
    helper = out / FAULT_STATE_LIBRARY
    steps = [
        compile_fault_object(compiler, allocations, allocation_obj, model_includes),
        compile_fault_object(compiler, sync, sync_obj, (decoder_include,)),
        compile_fault_object(compiler, state, state_obj, (decoder_include,)),
        [compiler, "-shared", f"-Wl,-soname,{helper.name}", str(state_obj), "-o", str(helper)],
    ]
    model_base, model_steps = relink_plugin(
        model, (allocation_obj, sync_obj), (*ALLOCATION_WRAPS, SYNC_WRAP), helper
    )
    execution_base, execution_steps = relink_plugin(execution, (sync_obj,), (SYNC_WRAP,), helper)
    steps.extend([*model_steps, *execution_steps])
    native.write_json(out / "link.json", steps)
    for step in steps:
        run_executable(step, cwd=source, check=True)
    inputs = [allocations, sync, state, state_header, helper]
    for plugin, baseline in ((model, model_base), (execution, execution_base)):
        inputs.extend([plugin.original, baseline, plugin.wrapped, source / plugin.link["record"]])
        inputs.extend(source / name for name in plugin.link["files"])
    hashes = {str(path): digest(path) for path in inputs}
    native.write_json(out / "link-sha256.json", hashes)
    for plugin, baseline in ((model, model_base), (execution, execution_base)):
        assert hashes[str(plugin.original)] == hashes[str(baseline)], (
            f"Unmodified {plugin.original.name} link differs"
        )
    return args.binary, ["--plugin-manifest", str(out / "fault-runtime.json")]


def exchange(
    port: int, evidence: Path, name: str, request: native.Json | None = None
) -> tuple[int, bytes]:
    raw = None if request is None else json.dumps(request).encode()
    if raw is not None:
        (evidence / f"{name}.request").write_bytes(raw)
    with closing(HTTPConnection(native.LOOPBACK, port, timeout=45)) as connection:
        if request is None:
            connection.request("GET", "/health")
        else:
            connection.request(
                "POST",
                "/v1/completions",
                raw,
                {
                    "Accept": "text/event-stream",
                    "Content-Type": "application/json",
                    "Connection": "close",
                },
            )
        with connection.getresponse() as response:
            status, body = response.status, response.read()
    (evidence / f"{name}.response").write_bytes(body)
    return status, body


def check_fault(port: int, evidence: Path, marker: Path, log: Path, case: str) -> None:
    terminal = case != "kv-capacity"
    fixtures = http.FIXTURES
    short = native.request_body(fixtures["facts"], budget=1)
    fault = native.request_body({"prompt": [13, 198, 279, 826], "max_tokens": 1149})
    before = exchange(port, evidence, "before", short)
    assert before[0] == HTTPStatus.OK, before
    assert b"data: [DONE]" in before[1], before
    fixture = fixtures["held-out"]
    offset = log.stat().st_size
    with native.Stream(port, fixture, budget=512, timeout=45) as peer:
        peer.post()
        peer.open()
        peer.choice(fixture["output"][:1], first=True)
        marker.touch()
        try:
            status, body = exchange(port, evidence, "fault", fault)
        finally:
            marker.unlink()
        after = exchange(port, evidence, "new-request", short)
        health, caps = exchange(port, evidence, "post-fault-health")
        assert health == HTTPStatus.OK, health
        check_caps(json.loads(caps), DEFAULT_ACTIVE, DEFAULT_TOKENS)
        fault_line = check_fault_trace(log, case)
        assert HTTPStatus.INTERNAL_SERVER_ERROR <= status < HTTP_SERVER_ERROR_LIMIT, (status, body)
        assert b"[DONE]" not in body, (status, body)
        statuses = {"before": before[0], "fault": status, "fresh": after[0], "health": health}
        native.write_json(evidence / "statuses.json", statuses)
        if terminal:
            peer_tail = peer.response.read()
            (evidence / "peer-tail.sse").write_bytes(peer_tail)
            assert b"Native decoder failed" in peer_tail, peer_tail
            assert b"[DONE]" not in peer_tail, peer_tail
            assert "test: terminal context fault persisted at synchronization\n" in log.read_text(
                encoding="utf-8"
            )
            assert (status, after[0]) == (HTTPStatus.INTERNAL_SERVER_ERROR,) * 2, (
                "Terminal fault must fail the trigger and fresh request",
                statuses,
                body,
                after[1],
            )
            assert b"[DONE]" not in after[1], after
        else:
            assert after == before, ("Fresh request must survive capacity failure", after)
            assert status == HTTPStatus.SERVICE_UNAVAILABLE, (status, body)
            peer.choice(fixture["output"][1:2])
            after_fault = log.read_bytes().split(fault_line, maxsplit=1)[1]
            assert any(int(decode) > 0 for _, decode, _ in native.TRACE.findall(after_fault)), (
                "No peer decode after the allocation fault"
            )
            peer.reset()
        native.write_json(evidence / "peer.json", peer.evidence())
    if not terminal:
        native.await_retirement(log, offset, DEFAULT_ACTIVE)
        reuse = exchange(port, evidence, "after-cancel", short)
        assert reuse == before, ("Cancelled slot must allow reuse", reuse)
        native.await_retirement(log, offset, DEFAULT_ACTIVE)
        await_partial_release(log)


def await_partial_release(log: Path) -> None:
    freed = "test: partial KV page table returned to arena\n"
    deadline = time.monotonic() + 15
    while freed not in log.read_text(encoding="utf-8") and time.monotonic() < deadline:
        time.sleep(0.02)
    assert log.read_text(encoding="utf-8").count(freed) == 1, log


def check_fault_trace(log: Path, case: str) -> bytes:
    assert log.read_text(encoding="utf-8").count("test: KV page table leased bytes=36\n") == 1
    code = 700 if case == "kv-context" else 2
    fault_line = f"test: GDN history lease fault bytes=2949120 status={code}\n".encode()
    assert log.read_bytes().count(fault_line) == 1
    return fault_line


def check_kv_fault(args: argparse.Namespace, case: str) -> None:
    marker = args.evidence / case / "armed"
    environment = {**os.environ, "BATCH_KV_FAULT_MARKER": str(marker), "BATCH_KV_FAULT_MODE": case}
    binary, manifest_flags = args.fault_launch
    flags = ["--mtp-steps", "0", *manifest_flags]
    with server(args, case, flags, binary=binary, environment=environment) as (
        port,
        log,
        evidence,
        health,
    ):
        check_caps(health, DEFAULT_ACTIVE, DEFAULT_TOKENS)
        check_fault(port, evidence, marker, log, case)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("/data0/shared/Qwen3.8-27B-FP8"))
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="Matching XMake project for the KV fault cases")
    parser.add_argument("--small-tokens", type=int, default=SMALL_TOKENS)
    parser.add_argument("--lmcache-socket", type=Path)
    checks = {
        "cli": check_cli,
        "default": check_default,
        "pressure": check_pressure,
        "width-1": lambda args: check_explicit(args, 1),
        "width-4": lambda args: check_explicit(args, 4),
        "bounded": check_bounded,
        "mtp": check_mtp,
        "wide-mtp": check_wide_mtp,
        "eager-cache": check_eager_cache,
    }
    faults = ("kv-capacity", "kv-context", "kv-drain")
    parser.add_argument("--case", choices=[*checks, *faults], action="append")
    args = parser.parse_args()
    if not MIN_SMALL_TOKENS <= args.small_tokens < SMALL_TOKEN_CONTROL:
        parser.error("--small-tokens must fit the mixed prompt and bind below the 128-row control")
    args.binary = args.binary.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.evidence = args.evidence.resolve()
    if args.lmcache_socket:
        args.lmcache_socket = args.lmcache_socket.resolve()
    selected = args.case or [
        name
        for name in checks
        if name != "pressure" and (name != "eager-cache" or args.lmcache_socket)
    ]
    if "eager-cache" in selected and not args.lmcache_socket:
        parser.error("--lmcache-socket is required for the eager-cache case")
    has_fault = any(name in faults for name in selected)
    if has_fault and not args.source:
        parser.error("--source is required for the KV fault cases")
    args.evidence.mkdir()
    native.write_json(
        args.evidence / "identity.json",
        {
            "binary_sha256": digest(args.binary),
            "fixture_sha256": native.FIXTURE_DIGESTS,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cases": selected,
        },
    )
    if has_fault:
        args.source = args.source.resolve()
        args.fault_launch = build_fault_probe(args)
    for name in selected:
        if name in faults:
            check_kv_fault(args, name)
        else:
            checks[name](args)
        print(f"Scheduler admission {name} passed", flush=True)


if __name__ == "__main__":
    main()
