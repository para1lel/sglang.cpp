"""Exercise a live Blackwell operator replacement through the installed composition."""

import argparse
import hashlib
import importlib
import json
import signal
import socket
import sys
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager
from http import HTTPStatus
from http.client import HTTPConnection, HTTPResponse
from pathlib import Path
from subprocess import STDOUT, Popen, TimeoutExpired
from time import monotonic, sleep
from typing import Any, TypeVar

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".agents" / "checks"))
start_executable = importlib.import_module("tool_process").start_executable

OPERATOR = "ops-sm100"
MODEL = "model-qwen"
OLD = "1.0.0"
NEW = "1.0.1"
PINNED = ROOT / "packages" / "api-protocols" / "tests" / "fixtures" / "short_fp8.json"
COMPLETIONS = "/v1/completions"
WARM_SECONDS = 4
HELD_TOKENS = 192
CHECK_TOKENS = 8
CACHE_TOKENS = 1024
PRE_UPDATE_REQUESTS = 4
PREFILL_TOKENS = "vllm:request_prefill_kv_computed_tokens_sum"
Json = dict[str, Any]
Value = TypeVar("Value")


def write_json(path: Path, content: object) -> None:
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def publish(path: Path, manifest: Json) -> None:
    candidate = path.with_suffix(".next")
    write_json(candidate, manifest)
    candidate.replace(path)


def digest(path: Path) -> str:
    with path.open("rb") as source:
        result = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
        return result.hexdigest()


def manifests(path: Path, replacement: Path) -> tuple[Json, Json]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for plugin in manifest["plugins"]:
        plugin["path"] = str((path.parent / plugin["path"]).resolve(strict=True))
    versions = package_versions(manifest)
    assert versions[OPERATOR] == OLD, versions
    assert MODEL in versions, versions
    assert manifest["coordinator"] == "service-control", manifest
    patched = [
        {**plugin, "version": NEW, "path": str(replacement)}
        if plugin["name"] == OPERATOR
        else plugin
        for plugin in manifest["plugins"]
    ]
    return manifest, {**manifest, "plugins": patched}


def package_versions(payload: Json) -> dict[str, str]:
    return {plugin["name"]: plugin["version"] for plugin in payload["plugins"]}


def free_port() -> int:
    with socket.socket() as local:
        local.bind(("127.0.0.1", 0))
        return local.getsockname()[1]


@contextmanager
def request(port: int, path: str, body: Json | None = None) -> Generator[HTTPResponse, None, None]:
    with closing(HTTPConnection("127.0.0.1", port, timeout=15)) as conn:
        headers = {"Connection": "close"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        conn.request(
            "GET" if body is None else "POST",
            path,
            json.dumps(body) if body is not None else None,
            headers,
        )
        with conn.getresponse() as response:
            yield response


def get_json(port: int, path: str, status: HTTPStatus = HTTPStatus.OK) -> Json:
    with request(port, path) as response:
        assert response.status == status, (path, response.status, response.read())
        return json.load(response)


def wait_for(read: Callable[[], Value | None], label: str, timeout: float) -> Value:
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        try:
            result = read()
            if result is not None:
                return result
        except (ConnectionError, TimeoutError):
            pass
        sleep(0.02)
    raise AssertionError(f"Timed out waiting for {label}")


def wait_active(process: Popen[bytes], port: int, versions: dict[str, str]) -> Json:
    def ready() -> Json | None:
        assert process.poll() is None, process.returncode
        snapshot = get_json(port, "/_runtime")
        if snapshot["state"] == "active" and package_versions(snapshot) == versions:
            with request(port, "/ready") as response:
                if response.status == HTTPStatus.OK and json.load(response)["ready"]:
                    return snapshot
        return None

    return wait_for(ready, f"ready composition containing {OPERATOR} {versions[OPERATOR]}", 75)


def completion(prompt: list[int], budget: int) -> Json:
    return {
        "model": "benchmark",
        "prompt": prompt,
        "max_tokens": budget,
        "temperature": 0.0,
        "seed": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
        "stream_interval": 1,
        "add_special_tokens": False,
    }


def event(response: HTTPResponse) -> Json | str:
    line = response.readline()
    assert line.startswith(b"data: "), line
    assert response.readline() == b"\n"
    body = line[6:].strip()
    return "[DONE]" if body == b"[DONE]" else json.loads(body)


def finish(response: HTTPResponse, budget: int, first: Json | None = None) -> Json:
    events = [] if first is None else [first]
    while (item := event(response)) != "[DONE]":
        assert isinstance(item, dict), item
        assert "error" not in item, item
        events.append(item)
    assert response.read() == b""
    choices = [choice for item in events for choice in item["choices"]]
    tokens = [token for choice in choices for token in choice["token_ids"]]
    assert len(tokens) == budget, events
    assert choices[-1]["finish_reason"] == "length", events
    assert events[-1]["usage"]["completion_tokens"] == budget, events[-1]
    return {"tokens": tokens, "usage": events[-1]["usage"], "events": events}


def complete(port: int, prompt: list[int], evidence: Path, budget: int = CHECK_TOKENS) -> Json:
    with request(port, COMPLETIONS, completion(prompt, budget)) as response:
        assert response.status == HTTPStatus.OK, (response.status, response.read())
        result = finish(response, budget)
    write_json(evidence, result)
    return result


def live_update(
    process: Popen[bytes], port: int, patch: Json, fixture: Json, evidence: Path
) -> tuple[Json, Json]:
    prompt = fixture["prompt_token_ids"]
    with request(port, COMPLETIONS, completion(prompt, HELD_TOKENS)) as response:
        assert response.status == HTTPStatus.OK, (response.status, response.read())
        first = event(response)
        assert isinstance(first, dict), first
        assert first["choices"][0]["token_ids"] == fixture["expected_output_ids"][:1], first
        publish(evidence / "runtime.json", patch)
        process.send_signal(signal.SIGHUP)
        draining = observe_drain(port)
        write_json(evidence / "runtime.update.json", draining)
        result = finish(response, HELD_TOKENS, first)
    assert result["tokens"][:CHECK_TOKENS] == fixture["expected_output_ids"], result
    write_json(evidence / "completion.admitted-before-update.json", result)
    return draining, result


def observe_drain(port: int) -> Json:
    def read() -> Json | None:
        snapshot = get_json(port, "/_runtime")
        return snapshot if snapshot["state"] == "draining" else None

    draining = wait_for(read, "draining with an admitted stream", 5)
    assert draining["active_requests"] == 1, draining
    assert package_versions(draining)[OPERATOR] == OLD, draining
    assert get_json(port, "/ready", HTTPStatus.SERVICE_UNAVAILABLE)["ready"] is False
    with request(port, COMPLETIONS, completion([760], 1)) as rejected:
        assert rejected.status == HTTPStatus.SERVICE_UNAVAILABLE, rejected.read()
    return draining


def mapped_image(pid: int, path: Path) -> list[str]:
    with Path(f"/proc/{pid}/maps").open(encoding="utf-8") as mappings:
        return [line.rstrip() for line in mappings if line.rstrip().endswith(str(path))]


def identity(process: Popen[bytes], binary: Path, manifest: Json) -> Json:
    paths = {plugin["name"]: Path(plugin["path"]) for plugin in manifest["plugins"]}
    paths["core"] = binary
    result = {}
    for name, path in paths.items():
        mappings = mapped_image(process.pid, path)
        assert mappings, (name, path, process.pid)
        result[name] = {"path": str(path), "sha256": digest(path), "mappings": mappings}
    return result


def cache_counters(port: int) -> dict[str, int]:
    names = {f"sglang_cpp:prefix_{family}_resident_tokens_total" for family in ("gqa", "gdn")}
    names.add(PREFILL_TOKENS)
    with request(port, "/metrics") as response:
        assert response.status == HTTPStatus.OK, response.status
        lines = response.read().decode().splitlines()
    result = {}
    for line in lines:
        if line.partition(" ")[0].partition("{")[0] in names:
            metric, _, value = line.partition(" ")
            result[metric.partition("{")[0]] = int(value)
    assert result.keys() == names, result
    return result


def cached_tokens(reply: Json) -> int:
    return reply["usage"]["prompt_tokens_details"]["cached_tokens"]


def verify_reuse(
    port: int, prompt: list[int], before: dict[str, int], held: Json, evidence: Path
) -> Json:
    retained = cache_counters(port)
    held_cached = cached_tokens(held)
    assert held_cached == 0, held
    for name, count in before.items():
        if name != PREFILL_TOKENS:
            expected = held["usage"]["prompt_tokens"] if "gqa" in name else held_cached
            assert retained[name] == count + expected, (name, before, expected, retained)

    reused = complete(port, prompt, evidence / "completion.cache-after.json")
    new_cached = cached_tokens(reused)
    assert new_cached == reused["usage"]["prompt_tokens"] == len(prompt), reused
    after = cache_counters(port)
    expected = {
        name: count + (0 if name == PREFILL_TOKENS else new_cached)
        for name, count in retained.items()
    }
    assert after == expected, (expected, after)
    write_json(
        evidence / "resident-cache.json",
        {
            "before": before,
            "held_cached": held_cached,
            "retained": retained,
            "new_cached": new_cached,
            "after": after,
        },
    )
    return reused


def verify_windows(port: int, before: int, after: int, evidence: Path) -> None:
    def settled() -> Json | None:
        snapshot = get_json(port, "/_runtime")
        return snapshot if snapshot["active_requests"] == 0 else None

    snapshot = wait_for(settled, "receipts completed in new composition", 5)
    epochs = {epoch["epoch"]: epoch for epoch in snapshot["epochs"]}
    old, new = epochs[before], epochs[after]
    assert package_versions(old)[OPERATOR] == OLD, old
    assert package_versions(new)[OPERATOR] == NEW, new
    assert old["steady"]["requests"] >= PRE_UPDATE_REQUESTS, old
    assert old["update"]["rejected_requests"] >= 1, old
    assert new["warm"]["requests"] >= 1, new
    for window in (old["steady"], new["warm"]):
        assert window["errors"] == 0, window
        assert window["active_requests"] == 0, window
        assert all(
            window[key] > 0
            for key in ("duration_seconds", "requests_per_second", "mean_latency_ms")
        ), window
    write_json(evidence / "runtime.after-traffic.json", snapshot)


def exercise(
    args: argparse.Namespace, process: Popen[bytes], port: int, initial: Json, patch: Json
) -> None:
    fixture = json.loads(PINNED.read_text(encoding="utf-8"))
    evidence = args.evidence
    before = wait_active(process, port, package_versions(initial))
    prior = identity(process, args.server, initial)
    write_json(evidence / "images.before.json", prior)
    write_json(evidence / "runtime.initial.json", before)
    sleep(WARM_SECONDS)
    cold = complete(port, fixture["prompt_token_ids"], evidence / "completion.before.json")
    assert cold["tokens"] == fixture["expected_output_ids"], cold
    cache_prompt = (fixture["prompt_token_ids"] * CACHE_TOKENS)[:CACHE_TOKENS]
    complete(port, cache_prompt, evidence / "completion.cache-prime.json")
    cached = complete(port, cache_prompt, evidence / "completion.cache-before.json")
    assert cached_tokens(cached) == len(cache_prompt), cached
    counters_before = cache_counters(port)
    draining, held = live_update(process, port, patch, fixture, evidence)
    assert draining["epoch"] == before["epoch"], draining
    after = wait_active(process, port, package_versions(patch))
    assert after["epoch"] > before["epoch"], after
    write_json(evidence / "runtime.replaced.json", after)
    reused = verify_reuse(port, cache_prompt, counters_before, held, evidence)
    assert reused["tokens"] == cached["tokens"], (cached, reused)
    fresh = complete(
        port, fixture["prompt_token_ids"], evidence / "completion.after.json", HELD_TOKENS
    )
    assert fresh["tokens"] == held["tokens"], (held, fresh)
    cold_paired = complete(port, [13, 198, 279, 826], evidence / "completion.cold-paired.json")
    assert cached_tokens(cold_paired) == 0, cold_paired
    current = identity(process, args.server, patch)
    assert all(
        prior[name]["sha256"] == item["sha256"]
        for name, item in current.items()
        if name != OPERATOR
    ), (prior, current)
    for owner in ("core", "execution-cuda", "sequence-cache"):
        assert prior[owner]["mappings"] == current[owner]["mappings"], owner
    assert current[OPERATOR]["sha256"] != prior[OPERATOR]["sha256"]
    assert not mapped_image(process.pid, Path(prior[OPERATOR]["path"]))
    write_json(evidence / "images.after.json", current)
    verify_windows(port, before["epoch"], after["epoch"], evidence)


def stop(process: Popen[bytes]) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(15)
        except TimeoutExpired:
            process.kill()
            process.wait(5)


def run(args: argparse.Namespace) -> None:
    manifest = args.evidence / "runtime.json"
    initial, patch = manifests(args.manifest, args.replacement)
    publish(manifest, initial)
    port = free_port()
    command = [
        str(args.server),
        "--plugin-manifest",
        str(manifest),
        "--port",
        str(port),
        "--checkpoint",
        str(args.checkpoint),
        "--tp",
        "1",
        "--max-active",
        "1",
        "--mtp-steps",
        "0",
        f"--service-warm-seconds={WARM_SECONDS}",
    ]
    write_json(args.evidence / "command.json", command)
    with (args.evidence / "server.log").open("wb") as log:
        process = start_executable(command, stdout=log, stderr=STDOUT)
        try:
            write_json(args.evidence / "pid.json", process.pid)
            exercise(args, process, port, initial, patch)
        finally:
            stop(process)
    assert process.returncode == 0, process.returncode
    print("PASS Blackwell operator replacement, stream parity, resident prefix and traffic windows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("server", "manifest", "replacement", "checkpoint", "evidence"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    args = parser.parse_args()
    for argument in ("server", "manifest", "replacement", "checkpoint"):
        setattr(args, argument, getattr(args, argument).resolve(strict=True))
    args.evidence = args.evidence.resolve()
    args.evidence.mkdir()
    run(args)


if __name__ == "__main__":
    main()
