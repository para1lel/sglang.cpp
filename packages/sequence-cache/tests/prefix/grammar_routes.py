"""Compare seeded EBNF output on fresh exact-prefill and cache-enabled batch servers."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import TYPE_CHECKING, NamedTuple, TypedDict, cast
from uuid import uuid4

from live_controls import GDN_ENTRIES, Controls
from routes import MODEL, Routes

if TYPE_CHECKING:
    from routes import TokenUsage

TEXT = "/v1/completions"
CHAT = "/v1/chat/completions"
MAX_TOKENS = 32
EXACT_PROMPT_TOKENS = 128
OPTIONS = {
    "model": MODEL,
    "max_tokens": MAX_TOKENS,
    "return_token_ids": True,
    "ignore_eos": False,
}
SAMPLE = {"temperature": 8.5, "top_k": 19, "top_p": 0.89, "seed": -(2**63)}


class GrammarResult(TypedDict):
    ids: list[int]
    text: str
    prompt: int


class RequestOptions(NamedTuple):
    hit: int
    salt: str | None = None
    stream: bool = False


GrammarCase = tuple[str, dict[str, object], tuple[str, ...]]
Lane = tuple[str, str, int, str]


def grammar(choices: tuple[str, ...]) -> str:
    return "root ::= " + " | ".join(json.dumps(choice) for choice in choices)


def fixtures() -> dict[str, GrammarCase]:
    exact = "Hello" + " hello" * (EXACT_PROMPT_TOKENS - 1)
    choices = (
        "Alpha raven",
        "Beta heron",
        "Gamma wren",
        "Delta lark",
        "Felix owl",
        "Omega swift",
        "Zeta tern",
        "Kappa jay",
    )
    isolated = ("ZX: 765432109876543210",)
    chat = ("Caf\u00e9 \U0010fffd", "Caf\u00e9 \U0010fffd!")
    options = OPTIONS | SAMPLE
    body = options | {"prompt": exact, "ebnf": grammar(choices)}
    return {
        "exact": (TEXT, body, choices),
        "exact-other-seed": (TEXT, body | {"seed": 2**63 - 1}, choices),
        "partial": (TEXT, body | {"prompt": exact + " world"}, choices),
        "new-grammar": (TEXT, body | {"ebnf": grammar(isolated)}, isolated),
        "chat": (
            CHAT,
            options
            | {
                "messages": [{"role": "user", "content": exact}],
                "enable_thinking": False,
                "ebnf": grammar(chat),
            },
            chat,
        ),
    }


def stream_result(raw: bytes, route: str, name: str) -> tuple[str, list[int], TokenUsage]:
    frames = raw.rstrip(b"\n").split(b"\n\n")
    assert frames.pop() == b"data: [DONE]", name
    data = [json.loads(frame.removeprefix(b"data: ")) for frame in frames]
    usage = data.pop()["usage"]
    choices = [choice for frame in data for choice in frame["choices"]]
    assert [row["finish_reason"] for row in choices if row.get("finish_reason")] == ["stop"]
    pieces = [
        (row.get("text") if route == TEXT else row["delta"].get("content")) or "" for row in choices
    ]
    tokens = [token for row in choices for token in row.get("token_ids", ())]
    return "".join(pieces), tokens, usage


def check(routes: Routes, name: str, case: GrammarCase, options: RequestOptions) -> GrammarResult:
    route, body, choices = case
    if options.salt is not None:
        body = body | {"cache_salt": options.salt}
    if options.stream:
        body = body | {"stream": True, "stream_options": {"include_usage": True}}
    raw, media_type = routes.raw(name, body, route=route)
    if options.stream:
        assert media_type == "text/event-stream", name
        text, tokens, usage = stream_result(raw, route, name)
    else:
        assert media_type == "application/json", name
        data = json.loads(raw)
        usage = data["usage"]
        (choice,) = data["choices"]
        assert choice["finish_reason"] == "stop", (name, choice)
        assert len(choice["prompt_token_ids"]) == usage["prompt_tokens"], name
        text = choice["text"] if route == TEXT else choice["message"]["content"]
        tokens = choice["token_ids"]
    assert text in choices, (name, text, tokens)
    assert 0 < len(tokens) <= cast("int", body["max_tokens"]), (name, text, tokens)
    Routes.usage(name, usage, usage["prompt_tokens"], len(tokens), options.hit)
    return {"ids": tokens, "text": text, "prompt": usage["prompt_tokens"]}


def warm(
    routes: Routes, cases: dict[str, GrammarCase], reference: dict[str, GrammarResult]
) -> None:
    controls = Controls(routes.port, routes.directory)
    salts = {name: uuid4().hex for name in ("text", "chat", "unseen")}

    def verify(name: str, case: str, hit: int, salt: str, *, stream: bool = False) -> None:
        actual = check(routes, name, cases[case], RequestOptions(hit, salts[salt], stream))
        assert actual == reference[case], (name, actual, reference[case])

    text_hit = reference["exact"]["prompt"]
    chat_hit = reference["chat"]["prompt"]
    for case, domain, hit in (("exact", "text", text_hit), ("chat", "chat", chat_hit)):
        before = controls.idle(f"before-{domain}")[GDN_ENTRIES]
        verify(f"cold-{case}", case, 0, domain)
        resident = controls.idle(f"resident-{domain}")[GDN_ENTRIES]
        assert resident > before, (before, resident)
        verify(f"warm-{case}", case, hit, domain, stream=True)
    route, body, _ = cases["exact"]
    invalid = body | {"cache_salt": salts["text"], "ebnf": "root ::= [a-z]"}
    routes.raw("invalid-grammar", invalid, code=400, route=route)
    verify("after-invalid", "exact", text_hit, "text")

    barrier = Barrier(4, timeout=10)
    lanes = (
        ("warm-new-grammar", "new-grammar", text_hit, "text"),
        ("warm-suffix", "partial", text_hit, "text"),
        ("warm-other-seed", "exact-other-seed", text_hit, "text"),
        ("cold-mixed", "exact", 0, "unseen"),
    )

    def concurrent(lane: Lane) -> None:
        barrier.wait()
        verify(*lane, stream=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(concurrent, lanes))
    verify("after-mixed", "exact", text_hit, "text")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reference", "warm"))
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    args.evidence.mkdir()
    cases = fixtures()
    routes = Routes(args.port, args.evidence)
    if args.mode == "reference":
        results = {
            name: check(routes, name, case, RequestOptions(0)) for name, case in cases.items()
        }
        assert results["exact"]["prompt"] == EXACT_PROMPT_TOKENS
        assert results["partial"]["prompt"] == EXACT_PROMPT_TOKENS + 1
        assert results["exact"]["ids"][0] != results["exact-other-seed"]["ids"][0]
        args.reference.write_text(json.dumps(results, indent=2) + "\n")
    else:
        warm(routes, cases, json.loads(args.reference.read_text()))


if __name__ == "__main__":
    main()
