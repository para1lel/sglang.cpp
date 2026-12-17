"""Capture and verify Q2 raw vLLM observations on the original token-ID corpus."""

from __future__ import annotations

import gzip
import json
import struct
import sys
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))

from accuracy_metrics import validate_step
from accuracy_suite import StepDist
from live_http import ApiClient

if TYPE_CHECKING:
    from argparse import Namespace

Json: TypeAlias = dict[str, Any]
FIXTURE_SHA256 = "f6d357309a9971670f26cf1036200dbf57fb5f3273514a76a00759d0c31bdda0"
R1_SHA256 = "2021ae4103be56f06161956e5fb7f369554b61ba436b0b57e8e45d28d8ac59b2"
R1_SOURCE_SHA256 = "d022b48380fe7d1151e9195a12e5d75d97c6f7c9846739cd923d625539d31504"
MIN_LOGPROB = -9999.0
SCORE_EPSILON = 1e-5
WORLD = 4


def require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _unique(items: list[tuple[str, Any]]) -> Json:
    result = dict(items)
    require(len(result) == len(items), "Duplicate JSON key")
    return result


def load(path: Path, expected: str | None = None) -> Json:
    raw = path.read_bytes()
    if expected is not None:
        require(sha256(raw).hexdigest() == expected, f"{path}: SHA-256 mismatch")
    return json.loads(raw, object_pairs_hook=_unique)


def save(path: Path, data: Json) -> str:
    raw = (json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n").encode()
    with path.open("xb") as output:
        output.write(raw)
    return sha256(raw).hexdigest()


DATA = load(Path(__file__).with_name("production_fixtures.json"), FIXTURE_SHA256)
MODEL = DATA["official_model"].split("/")[-1]
WIDTH = DATA["top_logprobs"]
CRITERIA = DATA["tolerances"]["reference"]
REVISION = DATA["reference_revision"]


def check_checkpoint() -> None:
    root = Path(DATA["checkpoint"])
    for name, expected in DATA["official_sha256"].items():
        require(sha256((root / name).read_bytes()).hexdigest() == expected, f"Changed {name}")


def digest(ids: list[int]) -> str:
    return sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


@dataclass(frozen=True)
class Case:
    name: str
    ids: list[int]
    count: int
    rank: int

    @property
    def identity(self) -> Json:
        return {"input_sha256_le_u32": digest(self.ids), "rank": self.rank}


def fixtures() -> dict[str, Case]:
    cases = {
        key: Case(key, ids, DATA["short_output_tokens"], rank)
        for rank, (key, ids) in enumerate(DATA["short"].items())
    }
    prefix = DATA["prefix"]
    marker, background, suffix = prefix["marker"], prefix["background"], prefix["recall_suffix"]
    for key in ("replay", "replay_256"):
        spec = prefix[key]
        n, rest = divmod(spec["prompt_tokens"] - len(marker) - len(suffix), len(background))
        ids = marker + background * n + background[:rest] + suffix
        require(digest(ids) == spec["sha256_le_u32"], f"{key}: prompt digest mismatch")
        cases[key] = Case(key, ids, spec["output_tokens"], 0)
    return cases


def fields(actual: Json, expected: Json, name: str) -> None:
    for key, value in expected.items():
        require(
            type(actual[key]) is type(value) and actual[key] == value,
            f"{name}: inconsistent {key}",
        )


def _valid_id(token: int) -> bool:
    return type(token) is int and 0 <= token < DATA["vocabulary"]


def _valid_score(value: float) -> bool:
    return type(value) in {int, float} and MIN_LOGPROB < value <= 0


def _step(row: Json, position: int, *, cold: bool) -> StepDist:
    key = "id" if cold else "token_id"
    require(set(row) == {key, "logprob", "top"}, f"Row {position}: unexpected score schema")
    step = StepDist(row[key], row["logprob"], tuple((k, lp) for k, lp in row["top"]))
    require(len(step.top) == WIDTH, f"Row {position}: expected top-{WIDTH}")
    validate_step(step, DATA["vocabulary"], greedy=False)
    require(
        step.logprob > MIN_LOGPROB and step.top[-1][1] > MIN_LOGPROB,
        f"Row {position}: clipped score",
    )
    if cold:
        require(
            step.top[0][1] - step.logprob <= SCORE_EPSILON
            and any(token == step.token_id for token, _ in step.top),
            f"Row {position}: non-greedy selection",
        )
    return step


def steps(case: Case, ids: list[int], rows: list[Json], *, cold: bool) -> tuple[StepDist, ...]:
    require(len(ids) == len(rows) == case.count, f"{case.name}: incomplete sequence")
    result = tuple(_step(r, j, cold=cold) for j, r in enumerate(rows, len(case.ids)))
    require(
        all(_valid_id(i) and i == s.token_id for i, s in zip(ids, result, strict=True)),
        f"{case.name}: selected token IDs differ",
    )
    return result


def check_cold(case: Case, raw: Json) -> tuple[StepDist, ...]:
    fields(raw, {**case.identity, "prompt_tokens": len(case.ids), "cached": 0}, case.name)
    return steps(case, raw["output_ids"], raw["rows"], cold=True)


def _launch(launch: Json, url: str) -> None:
    require(launch["identity"]["vllm_revision"] == REVISION, "Unpinned vLLM revision")
    uuids = launch["rank_uuids"]
    require(len(uuids) == len(set(uuids)) == WORLD, "Expected four distinct vLLM ranks")
    command = launch["command"]
    start = command.index("serve")
    require(command[start + 1] == DATA["checkpoint"], "Wrong vLLM checkpoint")
    require(f"CUDA_VISIBLE_DEVICES={','.join(uuids)}" in command[:start], "vLLM device order")
    args = command[start + 2 :]
    options = {
        "--served-model-name": MODEL,
        "--data-parallel-size": str(WORLD),
        "--tensor-parallel-size": "1",
        "--max-model-len": str(DATA["context"]),
        "--logprobs-mode": "raw_logprobs",
        "--max-logprobs": str(WIDTH),
        "--generation-config": "vllm",
    }
    for flag, value in options.items():
        require(args.count(flag) == 1 and args[args.index(flag) + 1] == value, f"Expected {flag}")
    for flag in (
        "--enable-expert-parallel",
        "--enable-prompt-tokens-details",
        "--enable-prefix-caching",
        "--enforce-eager",
    ):
        require(flag in args, f"Missing {flag}")
    require(
        "VLLM_USE_RUST_FRONTEND=0" in command[:start]
        and not any(s.startswith(("--speculative", "--no-", "--config")) for s in args)
        and not any(s.startswith("--") and ("=" in s or "_" in s) for s in args),
        "Expected explicit Python target-only vLLM command without flag overrides",
    )
    host, port = (args[args.index(flag) + 1] for flag in ("--host", "--port"))
    require(url == f"http://{host}:{port}", "Launch endpoint mismatch")


def _models(body: Json) -> None:
    (model,) = body["data"]
    fields(
        model, {"id": MODEL, "root": DATA["checkpoint"], "max_model_len": DATA["context"]}, MODEL
    )


def _request(case: Case, suffix: list[int], salt: str) -> Json:
    require(isinstance(salt, str) and salt, f"{case.name}: empty cache salt")
    payload = {
        "model": MODEL,
        "prompt": case.ids + suffix,
        "temperature": 0.0,
        "max_tokens": 1 if suffix else case.count,
        "ignore_eos": True,
        "logprobs": WIDTH,
        "return_token_ids": True,
        "return_tokens_as_token_ids": True,
        "cache_salt": salt,
    }
    if suffix:
        payload["echo"] = True
    return {
        "method": "POST",
        "path": "/v1/completions",
        "headers": {"X-data-parallel-rank": str(case.rank)},
        "payload": payload,
    }


def _wire_top(top: Json, token: int, *, forced: bool) -> list[list[int | float]]:
    require(WIDTH <= len(top) <= WIDTH + 1, "Unexpected number of wire alternatives")
    pairs = []
    for label, value in top.items():
        key = int(label.removeprefix("token_id:"))
        require(label == f"token_id:{key}" and _valid_id(key), "Invalid wire token label")
        require(_valid_score(value), "Invalid wire score")
        pairs.append([key, value])
    if forced:
        pairs.sort(key=lambda pair: (-pair[1], pair[0]))
    else:
        pairs.sort(key=lambda pair: -pair[1])
    if len(pairs) > WIDTH:
        require(
            pairs[-1][0] == token or pairs[-1][1] == pairs[-2][1],
            "Unexpected extra non-selected wire alternative",
        )
    return pairs[:WIDTH]


def _wire_rows(case: Case, suffix: list[int], call: Json) -> tuple[list[int], list[Json]]:
    req, body = call["request"], call["response"]
    payload = req["payload"]
    require(req == _request(case, suffix, payload["cache_salt"]), f"{case.name}: wire request")
    prompt, count = payload["prompt"], payload["max_tokens"]
    fields(body["usage"], {"prompt_tokens": len(prompt), "completion_tokens": count}, case.name)
    fields(body["usage"]["prompt_tokens_details"], {"cached_tokens": 0}, case.name)
    (choice,) = body["choices"]
    fields(choice, {"finish_reason": "length", "prompt_token_ids": prompt}, case.name)
    ids, lp = choice["token_ids"], choice["logprobs"]
    require(len(ids) == count and all(map(_valid_id, ids)), f"{case.name}: generated IDs")
    full = prompt + ids if suffix else ids
    require(lp["tokens"] == [f"token_id:{i}" for i in full], f"{case.name}: wire token history")
    for key in ("token_logprobs", "top_logprobs"):
        require(len(lp[key]) == len(full), f"{case.name}: incomplete wire {key}")
    if suffix:
        raw = choice["prompt_logprobs"]
        require(len(raw) == len(prompt) and raw[0] is None, f"{case.name}: prompt scores")
    rows = []
    selected = suffix or ids
    for pos, token in enumerate(selected, len(case.ids) if suffix else 0):
        score, top = lp["token_logprobs"][pos], lp["top_logprobs"][pos]
        if suffix:
            direct = {f"token_id:{k}": v["logprob"] for k, v in raw[pos].items()}
            require(top == direct, f"{case.name}: prompt score map at {pos}")
        require(top[f"token_id:{token}"] == score, f"{case.name}: selected score at {pos}")
        pairs = _wire_top(top, token, forced=bool(suffix))
        rows.append({"token_id" if suffix else "id": token, "logprob": score, "top": pairs})
    steps(case, selected, rows, cold=not suffix)
    return selected, rows


def _reference(source_sha: str, cases: Json) -> Json:
    return {
        "model": MODEL,
        "fixture_sha256": FIXTURE_SHA256,
        "reference_revision": REVISION,
        "top_k": WIDTH,
        "criteria": CRITERIA,
        "source_sha256": source_sha,
        "cases": cases,
    }


def _from_wire(source: Json) -> Json:
    fields(source, {"schema": 2, "mode": "reference"}, MODEL)
    _models(source["models"])
    cases = fixtures()
    require(source["calls"].keys() == cases.keys(), "Incomplete reference calls")
    result = {}
    salts = set()
    for name, case in cases.items():
        calls = source["calls"][name]
        require(calls.keys() == {"cold", "forced"}, f"{name}: expected cold and forced calls")
        for call in calls.values():
            salt = call["request"]["payload"]["cache_salt"]
            require(salt not in salts, f"{name}: reused cache salt")
            salts.add(salt)
        ids, cold = _wire_rows(case, [], calls["cold"])
        _, forced = _wire_rows(case, ids, calls["forced"])
        result[name] = {
            **case.identity,
            "prompt_ids": case.ids,
            "output_ids": ids,
            "decode_rows": cold,
            "prefill_steps": forced,
        }
    return result


def capture(url: str, launch_path: Path, source_path: Path, out: Path) -> None:
    launch = load(launch_path)
    _launch(launch, url)
    check_checkpoint()
    client = ApiClient(url, 1200)
    models = client.ok_json("GET", "/v1/models")
    _models(models)
    calls: Json = {}
    source = {
        "schema": 2,
        "mode": "reference",
        "launch": launch,
        "url": url,
        "models": models,
        "calls": calls,
    }
    for name, case in fixtures().items():
        calls[name] = {}
        suffix: list[int] = []
        for key in ("cold", "forced"):
            req = _request(case, suffix, uuid4().hex)
            body = client.ok_json(**req)
            calls[name][key] = {"request": req, "response": body}
            if key == "cold":
                suffix, _ = _wire_rows(case, [], calls[name][key])
    source_sha = save(source_path, source)
    ref_sha = save(out, _reference(source_sha, _from_wire(source)))
    print(f"{source_sha}  {source_path}\n{ref_sha}  {out}")


def _archive(directory: Path, index: int) -> Json:
    def read(part: str) -> Json:
        with gzip.open(directory / f"{index:02d}.{part}.json.gz", "rb") as stream:
            return json.load(stream, object_pairs_hook=_unique)

    return {"request": read("request"), "response": read("response")}


def _verify_r1(source: Json, cases: Json, wire: Path | None) -> None:
    fields(
        source,
        {
            "fixtures_sha256": FIXTURE_SHA256,
            "mode": "reference",
            "reference_revision": REVISION,
            "reference_cold_complete": True,
        },
        MODEL,
    )
    if wire:
        _models(_archive(wire, 1)["response"])
    require(source["reference_cold"].keys() == cases.keys(), "Missing reference observations")
    for index, (name, case) in enumerate(fixtures().items(), 2):
        cold = source["reference_cold"][name]
        check_cold(case, cold)
        ref = cases[name]
        fields(ref, {"decode_rows": cold["rows"], "output_ids": cold["output_ids"]}, name)
        if wire:
            _, rows = _wire_rows(case, ref["output_ids"], _archive(wire, index))
            require(rows == ref["prefill_steps"], f"{name}: wire score mismatch")


def reference(args: Namespace) -> tuple[Json, Json]:
    pin = args.reference_sha256
    ref = load(args.reference, pin)
    cases = ref["cases"]
    fields(ref, _reference(ref["source_sha256"], cases), MODEL)
    require(cases.keys() == fixtures().keys(), "Expected all six reference cases")
    require(isinstance(ref["source_sha256"], str), "Expected raw reference digest")
    source = load(args.source, ref["source_sha256"])
    _launch(source["launch"], source["url"])
    if pin == R1_SHA256:
        require(ref["source_sha256"] == R1_SOURCE_SHA256, "Unexpected R1 source")
        _verify_r1(source, cases, args.wire)
    else:
        require(not args.wire, "Regenerated reference includes its wire evidence in --source")
        require(_from_wire(source) == cases, "Reference disagrees with raw scores")
    provenance = {
        "reference_sha256": pin,
        "reference_revision": REVISION,
        "fixture_sha256": FIXTURE_SHA256,
        "source_sha256": ref["source_sha256"],
        "source_status": source.get("status"),
        "source_scope": "cold and teacher-forced only",
        "wire_verified": bool(args.wire) or pin != R1_SHA256,
        "model": MODEL,
    }
    return cases, provenance
