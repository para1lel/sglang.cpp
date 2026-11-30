"""Check constrained routing alongside positive MTP depth or tensor prefix reuse."""

from __future__ import annotations

import json
import re
import sys
from argparse import Namespace
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from threading import Barrier
from uuid import uuid4

from http_contract import (
    SAMPLED,
    JsonObject,
    arguments,
    assert_piece_text,
    body,
    media_guard,
    serve,
    trace_slice,
    verify_verifier,
)
from token_oracle import checkpoint_bytes

sys.path.insert(
    0, str(Path(__file__).resolve().parents[4] / "packages/sequence-cache/tests/prefix")
)
from typing import TYPE_CHECKING

from live_controls import GDN_ENTRIES, Controls

if TYPE_CHECKING:
    from http_contract import (
        HTTP,
        RequestCase,
        ResultCheck,
        Transcript,
    )
    from token_oracle import TokenPieces

PREFIX_TOKENS = 128
Constraint = str | JsonObject
Constraints = dict[str, tuple[Constraint, Constraint, str]]
SchemaValidator = Callable[[JsonObject, str], object]


def grammars() -> Constraints:
    sentence = "The café serves tea and many kinds of coffee"
    ebnf = f'root ::= "{sentence}." | "{sentence}!"'
    return {
        "ebnf": (ebnf, 'root ::= "other"', "other"),
        "regex": (r"^[A-Fa-f ,.!]{23,36}$", "^other$", "other"),
    }


def field_pattern(field: str) -> str:
    return "JSON Schema" if field == "response_format" else field


def normalize_cache(row: Transcript, cached: int) -> JsonObject:
    usage = row["usage"].copy()
    assert usage.pop("prompt_tokens_details")["cached_tokens"] == cached, row
    return row | {"usage": usage}


def reject_overrides(http: HTTP, log: Path, fields: Constraints) -> None:
    offset = log.stat().st_size
    field, (spec, _, _) = next(iter(fields.items()))
    for route, depth in (("text", 0), ("chat", 1)):
        request = body(route, 8, **{field: spec})
        http.reject(
            f"{route}-override",
            route,
            request | {"mtp_steps": depth},
            stream=bool(depth),
            error="Unsupported .* option: mtp_steps",
        )
    for field, (spec, _, _) in fields.items():
        for route, option in (("text", {"ignore_eos": True}), ("chat", {"stop_token_ids": []})):
            (name,) = option
            request = body(route, 8, **{field: spec}, **option)
            http.reject(
                f"{field}-{route}-{name}",
                route,
                request,
                stream=True,
                error="EOS",
            )
    assert not trace_slice(log, offset)


def check_mtp(http: HTTP, args: Namespace, fields: Constraints, validate: ResultCheck) -> None:
    log = args.output / "server.log"
    reject_overrides(http, log, fields)
    cases = []
    for field, (spec, _, _) in fields.items():
        for route in ("text", "chat"):
            pair = [
                (f"{field}-{route}-{mode}", route, body(route, 32, **{field: spec}, **options))
                for mode, options in (("greedy", {}), ("sampled", SAMPLED))
            ]
            offset = log.stat().st_size
            http.pairs(pair, args.width, validate)
            verify_verifier(log, offset, expect_work=bool(args.mtp))
            cases.extend(pair)
    ordinary = body("text", 24, ignore_eos=True, **SAMPLED)
    offset = log.stat().st_size
    control = http.call("ordinary-sampled-alone", "text", ordinary)
    http.summary["ordinary-sampled-alone"] = control
    verify_verifier(log, offset, expect_work=bool(args.mtp))
    if args.width > 1:
        mixed(http, log, [*cases[::4], ("mixed-ordinary", "text", ordinary)], control, args.mtp)
    elif args.mtp:
        for field, (spec, _, _) in fields.items():
            media_guard(http, args, {field: spec}, field_pattern(field), label=field)


def validate_constraint(
    pieces: TokenPieces,
    schema_validator: SchemaValidator | None,
    label: str,
    request: JsonObject,
    row: Transcript,
) -> None:
    assert row["reason"] == "stop"
    assert 0 < len(row["tokens"]) <= request["max_tokens"]
    assert_piece_text(pieces, row)
    if "ebnf" in request:
        choices = request["ebnf"].removeprefix("root ::= ").split(" | ")
        assert row["text"] in tuple(map(json.loads, choices)), (label, row)
    if "regex" in request:
        assert re.fullmatch(request["regex"], row["text"]), (label, row)
    if "response_format" in request:
        schema = request["response_format"]["json_schema"]["schema"]
        schema_validator(schema, row["text"])


def mixed(http: HTTP, log: Path, jobs: list[RequestCase], control: Transcript, depth: int) -> None:
    barrier = Barrier(len(jobs))
    offset = log.stat().st_size
    with ThreadPoolExecutor(len(jobs)) as pool:
        pending = [
            pool.submit(
                http.call,
                f"mixed-{label}",
                route,
                request,
                stream=True,
                barrier=barrier,
            )
            for label, route, request in jobs
        ]
        rows = [job.result() for job in pending]
    assert rows[-1] == control
    for (label, _, _), row in zip(jobs[:-1], rows[:-1], strict=True):
        assert row == http.summary[label], (label, row)
    verify_verifier(log, offset, expect_work=bool(depth))
    trace = trace_slice(log, offset)
    steps = re.split(r"(?=^batch width=)", trace, flags=re.MULTILINE)
    assert any(
        re.search(r"^batch width=[2-4] decode=[2-4] ", step, re.MULTILINE)
        and (
            not depth or re.search(r"^batch verify lanes=[2-4] rows=[1-9]\d* ", step, re.MULTILINE)
        )
        for step in steps
    ), (log, trace)
    allocations = re.findall(
        r"^batch width=\d+ decode=\d+ request_bytes=(\d+)$", trace, re.MULTILINE
    )
    assert allocations, (log, allocations)
    assert allocations[-1] == "0", (log, allocations)


def check_prefix(http: HTTP, fields: Constraints, validate: ResultCheck) -> None:
    prompt = "Hello" + " hello" * 127
    controls = Controls(http.port, http.output)

    def request(field: str, pattern: Constraint, salt: str) -> JsonObject:
        return body("text", 32, prompt=prompt, cache_salt=salt, **{field: pattern}, **SAMPLED)

    for field, (spec, other, expected) in fields.items():
        salt = uuid4().hex
        cold = request(field, spec, salt)
        before = controls.idle(f"{field}-before-cold")[GDN_ENTRIES]
        initial = http.call(f"{field}-cold", "text", cold)
        assert initial["usage"]["prompt_tokens"] == PREFIX_TOKENS
        resident = controls.idle(f"{field}-cold-resident")[GDN_ENTRIES]
        assert resident > before, (before, resident)
        warm = http.call(f"{field}-warm", "text", cold, stream=True)
        assert normalize_cache(initial, 0) == normalize_cache(warm, PREFIX_TOKENS)
        validate(field, cold, warm)
        changed = request(field, other, salt)
        fresh = request(field, other, uuid4().hex)
        result = http.call(f"{field}-changed-warm", "text", changed, stream=True)
        reference = http.call(f"{field}-changed-cold", "text", fresh)
        assert normalize_cache(result, PREFIX_TOKENS) == normalize_cache(reference, 0)
        assert result["text"] == expected
        assert result["reason"] == "stop"
        validate(field, changed, result)
        http.summary[field] = {"cold": initial, "warm": warm, "changed": result}


def run(
    args: Namespace, fields: Constraints, schema_validator: SchemaValidator | None = None
) -> None:
    pieces, _ = checkpoint_bytes(args.checkpoint / "tokenizer.json")
    validate = partial(validate_constraint, pieces, schema_validator)
    with serve(args, pieces) as http:
        if args.resident_cache:
            assert args.width > 1
            assert args.graph
            check_prefix(http, fields, validate)
        else:
            check_mtp(http, args, fields, validate)
        (args.output / "summary.json").write_text(json.dumps(http.summary, ensure_ascii=True))
        candidate = http.summary
    if not args.resident_cache and args.mtp:
        control = Namespace(**(vars(args) | {"mtp": 0, "output": args.output / "k0"}))
        run(control, fields, schema_validator)
        expected = json.loads((control.output / "summary.json").read_text())
        assert candidate.keys() == expected.keys()
        for label, row in candidate.items():
            assert row == expected[label], (label, row, expected[label])


def main() -> None:
    run(arguments(allow_resident_cache=True), grammars())


if __name__ == "__main__":
    main()
