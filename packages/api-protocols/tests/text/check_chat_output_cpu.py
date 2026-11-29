"""Exercise HTTP chat parsing with scripted checkpoint token IDs and real transport."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import struct
import time
from contextlib import closing
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, cast

from run_chat_layer1 import LaunchOptions, save, server
from test_chat_output import (
    BOTH,
    COMMON,
    REASONING,
    TOOLS,
    chat_packet,
    expect,
    fold_json,
    fold_sse,
    native_body,
    pair,
)
from test_native_chat import (
    CHAT,
    CHECKPOINT,
    HEADERS,
    MODEL,
    RAW,
    event,
    json_response,
    one_choice,
    tokenizer_pieces,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from test_chat_output import ExpectedCall, FoldedChat, StreamChoice

IM_END = 248046
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "day": {"type": "integer"},
                "amount": {"type": "number"},
                "data": {"type": "object"},
            },
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}
PING = {
    "type": "function",
    "function": {
        "name": "ping",
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
}
RAW_CALL = (
    "<tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>"
)
PING_CALL = "<tool_call><function=ping></function></tool_call>"
REPLAY_REASONING = "checking 雪\n"
REPLAY_CONTENT = "\n\nCafé 🙂"
REPLAY_TEXT = REPLAY_REASONING + "</think>" + REPLAY_CONTENT
DEFAULT_SYSTEM = (
    "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through "
    "the task, validate key assumptions, consider plausible alternatives, and prioritize "
    "correctness, consistency, and clarity in the final answer.<|im_end|>\n"
)
REASONING_OFF = ("--reasoning-parser", "none")
HALF_CALL = "<tool_call><function=ping>"
TRUNCATED = "<tool_call><function=get_weather><parameter=city>unfinished"


def request_body(**options: object) -> dict[str, object]:
    return native_body(
        {
            "messages": [{"role": "user", "content": "Say hello."}],
            "enable_thinking": False,
            **options,
        }
    )


def encode_inputs(
    args: argparse.Namespace, inputs: Mapping[str, tuple[str, bool]]
) -> dict[str, tuple[int, list[int]]]:
    pieces = tokenizer_pieces(args.checkpoint)
    singles = {piece[0]: token for token, piece in pieces.items() if len(piece) == 1}
    sequences = {}
    for name, source in inputs.items():
        text, terminal = source
        ids = [singles[byte] for byte in text.encode("utf-8")]
        if terminal:
            ids.append(IM_END)
        sequences[name] = (1001 + len(sequences), ids)
    scripts = args.evidence / "token-ids.txt"
    scripts.write_text(
        "".join(f"{seed} {' '.join(map(str, ids))}\n" for seed, ids in sequences.values()),
        encoding="utf-8",
    )
    os.environ["SGLANG_TEST_CHAT_OUTPUT_IDS"] = str(scripts.resolve())
    return sequences


def check_cancel(port: int, out: Path, body: dict[str, object], name: str, held_text: str) -> None:
    body = body | {"stream": True, "stream_options": {"include_usage": True}}
    log = out / "server.log"
    cancels = log.read_text(encoding="utf-8").count("cpu cancel slot=")
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=10)) as connection:
        connection.request("POST", CHAT, json.dumps(body), HEADERS)
        assert connection.sock is not None
        with connection.sock.dup() as control, connection.getresponse() as response:
            assert response.status == HTTPStatus.OK
            frames = [event(response)]
            for _ in range(len(held_text.encode("utf-8"))):
                packet = chat_packet(response)
                frames.append(packet)
                choice = cast("StreamChoice", one_choice(packet))
                assert len(choice["token_ids"]) == 1, choice
                delta = choice["delta"]
                output = (
                    delta.get("tool_calls")
                    or delta.get("reasoning_content")
                    or delta.get("content")
                )
                assert not output, packet
                assert choice["finish_reason"] is None
            control.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    deadline = time.monotonic() + 6
    while log.read_text(encoding="utf-8").count("cpu cancel slot=") == cancels:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    save(out / f"{name}.json", frames)


def check_validation(port: int, out: Path, body: dict[str, object]) -> None:
    ref = {"type": "function", "function": {"name": "ping", "parameters": {"$ref": "#"}}}
    invalid = {
        "ref": body | {"tools": [ref]},
        "duplicate-tool": body | {"tools": [PING, PING]},
        "named-missing": body
        | {"tool_choice": {"type": "function", "function": {"name": "absent"}}},
        "choice-bad": body | {"tool_choice": "any"},
        "parallel-type": body | {"parallel_tool_calls": "false"},
        "logprobs": body | {"logprobs": True},
        "top-logprobs": body | {"top_logprobs": 21},
        "stream-reasoning": body | {"stream_reasoning": "true"},
        "separate-reasoning": body | {"separate_reasoning": None},
    }
    errors = {}
    for name, request in invalid.items():
        for stream in (False, True):
            returned = json_response(
                port, CHAT, request | {"stream": stream}, status=HTTPStatus.BAD_REQUEST
            )
            error = cast("dict[str, str]", returned["error"])
            message = error["message"]
            assert message, returned
            if name == "top-logprobs":
                assert message == "Expected integer top_logprobs in [0, 20]", returned
            errors[f"{name}-{stream}"] = returned
    save(out / "validation.json", errors)

    request = body | {"top_logprobs": 1}
    response = json_response(port, CHAT, request)
    frames, folded = fold_sse(port, request, include_usage=True)
    diagnostics = cast("bool", request.get("return_token_ids", False))
    assert fold_json(response, diagnostics=diagnostics) == folded
    assert "logprobs" not in one_choice(response), response
    for frame in frames[:-1]:
        packet = cast("dict[str, object]", frame)
        choices = cast("list[dict[str, object]]", packet["choices"])
        assert all("logprobs" not in choice for choice in choices), frame
    save(
        out / "top-logprobs-unscored.json",
        {"request": request, "response": response, "sse": frames},
    )


def recoveries() -> dict[str, tuple[str, str, list[ExpectedCall]]]:
    literal = f"before {PING_CALL} after"
    malformed = (
        HALF_CALL
        + '</function><function=ping><parameter=key>{"value":"</tool_call>'
        + PING_CALL
        + '"}</parameter></function></tool_call>'
    )
    double_sign = RAW_CALL.replace("</function>", "<parameter=amount>+-1</parameter></function>")
    nulls = RAW_CALL.replace(">Paris<", ">nUlL<").replace(
        "</function>",
        "<parameter=day>NULL</parameter><parameter=amount>NuLL</parameter></function>",
    )
    quoted_object = {"nested": ['雪\\"</parameter></tool_call>' + PING_CALL]}
    data = json.dumps(quoted_object, ensure_ascii=False)
    object_wrapper = RAW_CALL.replace(
        "</function>",
        f"<parameter=data>{data}</parameter></function>",
    )
    ping: list[ExpectedCall] = [("ping", {})]
    cases: dict[str, tuple[str, str, list[ExpectedCall]]] = {
        "unclosed-wrapper": (HALF_CALL + PING_CALL, HALF_CALL, ping),
        "truncated-parameter": (TRUNCATED + PING_CALL, TRUNCATED, ping),
        "malformed-quoted-marker": (malformed + PING_CALL, malformed, ping),
        "double-sign-number": (double_sign + PING_CALL, double_sign, ping),
        "plain-marker": (
            RAW_CALL.replace("Paris", literal),
            "",
            [
                ("get_weather", {"city": literal}),
            ],
        ),
        "json-marker": (
            object_wrapper,
            "",
            [
                ("get_weather", {"city": "Paris", "data": quoted_object}),
            ],
        ),
        "typed-nulls": (nulls, "", [("get_weather", {"city": None, "day": None, "amount": None})]),
    }
    for prior in ("1", "invalid"):
        opened = (
            f"<tool_call><function=get_weather><parameter=day>{prior}</parameter>"
            "<parameter=city>before"
        )
        for label, fence in (("eof", ""), ("function", "</function>"), ("tool", "</tool_call>")):
            prefix = f"parameter-boundary-{prior}-{label}"
            cases[f"{prefix}-open"] = (
                opened + PING_CALL + "after" + fence,
                opened + "after" + fence,
                ping,
            )
            closed = opened + PING_CALL + "after</parameter>" + fence
            cases[f"{prefix}-closed"] = (closed, closed, [])
        closed = opened + PING_CALL + "after</parameter></function></tool_call>"
        weather: ExpectedCall = ("get_weather", {"day": 1, "city": f"before{PING_CALL}after"})
        expected = [weather, *ping] if prior == "1" else ping
        cases[f"complete-parameter-{prior}"] = (
            closed + PING_CALL,
            "" if prior == "1" else closed,
            expected,
        )
    open_quote = '<tool_call><function=get_weather><parameter=data>{"note":"' + PING_CALL
    cases["open-json-quote-at-eof"] = (open_quote, open_quote, [])
    bad_name = "<tool_call><function=></function><parameter=city>unfinished"
    cases["invalid-name-then-call"] = (bad_name + PING_CALL, bad_name, ping)
    return cases


def check_both(port: int, out: Path, sequences: Mapping[str, tuple[int, list[int]]]) -> None:
    tools = [WEATHER, PING]

    def run(name: str, expected_tokens: int | None = None, **options: object) -> FoldedChat:
        seed, ids = sequences[name]
        body = request_body(seed=seed, max_tokens=len(ids), tools=tools) | options
        result = pair(port, out, name, body)
        limit = cast("int", body["max_tokens"]) if expected_tokens is None else expected_tokens
        assert result["ids"] == ids[:limit], result
        return result

    prefix = "before café 😊"
    suffix = " between 雪 and after"
    expected: list[ExpectedCall] = [("get_weather", {"city": "Paris"}), ("ping", {})]
    expect(run("parallel"), prefix + suffix, calls=expected, finish="tool_calls")
    expect(run("initial-thinking", enable_thinking=True), "visible", reasoning="hidden 雪")
    expect(
        run("empty-generation-suffix", enable_thinking=True, add_generation_prompt=False), "visible"
    )
    expect(run("self-open"), "visible", reasoning="hidden 雪")
    expect(run("late-open"), "prefix<think>hidden</think>visible")
    parsed = run("implicit-tool", enable_thinking=True)
    expect(parsed, "", reasoning="checking", calls=[("ping", {})], finish="tool_calls")
    seed, ids = sequences["implicit-tool"]
    body = request_body(seed=seed, max_tokens=len(ids), tools=tools, enable_thinking=True)
    for label, choice in (("auto", "auto"), ("null", None)):
        assert pair(port, out, f"implicit-{label}", body | {"tool_choice": choice}) == parsed
    disabled = pair(port, out, "implicit-none", body | {"tool_choice": "none"})
    no_tools = pair(port, out, "implicit-no-tools", body | {"tools": []})
    assert disabled == no_tools, disabled
    assert no_tools["prompt"] != parsed["prompt"], disabled
    expect(disabled, "", reasoning="checking" + PING_CALL)
    expect(run("trailing-held"), "plain <tool_ca", finish="length")
    expect(run("tool-length"), "", calls=[("ping", {})], finish="length")
    expect(run("complete-then-cut"), HALF_CALL, calls=[("ping", {})], finish="length")
    expect(run("raw-stop", len(HALF_CALL + "MATCH"), stop=["MATCH"]), HALF_CALL)
    recovery: list[ExpectedCall] = [("ping", {})]
    expect(
        run("recovery-stop", len(TRUNCATED + PING_CALL + "MATCH"), stop=["MATCH"]),
        TRUNCATED,
        calls=recovery,
        finish="tool_calls",
    )
    expect(run("recovery-length"), TRUNCATED, calls=recovery, finish="length")
    expect(run("unknown"), PING_CALL.replace("ping", "ghost"))
    multi = HALF_CALL + "</function><function=ping></function></tool_call>"
    expect(run("multiple-functions"), multi, calls=[("ping", {})], finish="tool_calls")
    unknown_param = RAW_CALL.replace("=city", "=country")
    expect(run("unknown-param"), unknown_param)
    invalid_value = RAW_CALL.replace("</function>", "<parameter=day>NaN</parameter></function>")
    expect(run("invalid-value"), invalid_value)
    for name, (_, visible, calls) in recoveries().items():
        expect(run(name), visible, calls=calls, finish="tool_calls" if calls else "stop")
    expect(run("no-tools", tools=[]), RAW_CALL)
    expect(run("zero", max_tokens=0), "", finish="length")
    check_validation(port, out, request_body(tools=tools, max_tokens=32))
    for name, prefix in (("cancel", HALF_CALL), ("cancel-ambiguous", TRUNCATED + PING_CALL)):
        cancel_seed, _ = sequences[name]
        body = request_body(seed=cancel_seed, tools=tools, max_tokens=512)
        check_cancel(port, out, body, name, prefix)
        expect(run("tool-length"), "", calls=[("ping", {})], finish="length")
    raw_seed, raw_ids = sequences["no-tools"]
    response = json_response(
        port,
        RAW,
        {"model": MODEL, "prompt": "Say hello.", "seed": raw_seed, "max_tokens": len(raw_ids)},
    )
    assert one_choice(response)["text"] == RAW_CALL, response


def reasoning_deltas(frames: list[dict[str, object] | str]) -> list[str]:
    return [
        fragment
        for frame in frames
        if isinstance(frame, dict) and frame["choices"]
        if (fragment := one_choice(frame)["delta"].get("reasoning_content")) is not None
    ]


def prompt_ids(port: int, text: str) -> list[int]:
    request = native_body({"prompt": text, "max_tokens": 0})
    return one_choice(json_response(port, RAW, request))["prompt_token_ids"]


def check_default_replay(
    port: int, out: Path, name: str, body: dict[str, object], reasoning: str
) -> list[int]:
    expected = pair(port, out, name, body)
    expect(expected, REPLAY_CONTENT, reasoning=reasoning)
    receipt = json.loads((out / f"{name}.json").read_text(encoding="utf-8"))
    message = one_choice(receipt["response"])["message"]
    stream_message = {
        "role": "assistant",
        "content": expected["content"],
        "reasoning_content": expected["reasoning"],
    }
    assert message == stream_message, message
    deltas = reasoning_deltas(receipt["sse"])
    if reasoning:
        assert len(deltas) > 1, deltas
    else:
        assert deltas == [""], deltas
    next_user = {"role": "user", "content": "Say it again."}
    first_turn = (
        DEFAULT_SYSTEM + "<|im_start|>user\nSay hello.<|im_end|>\n<|im_start|>assistant\n<think>\n"
    )
    next_turn = "<|im_start|>user\nSay it again.<|im_end|>\n<|im_start|>assistant\n<think>\n"
    suffix = reasoning + "</think>" + REPLAY_CONTENT + "<|im_end|>\n" + next_turn
    first_ids = prompt_ids(port, first_turn)
    reference = first_ids + prompt_ids(port, suffix)
    assert expected["prompt"] == first_ids, expected
    if reasoning.startswith("\n"):
        assert prompt_ids(port, first_turn + suffix) != reference, reference
    for origin, assistant in (("json", message), ("sse", stream_message)):
        messages = [*cast("list[dict[str, object]]", body["messages"]), assistant, next_user]
        follow_up = body | {"messages": messages, "max_tokens": 0}
        replayed = pair(port, out, f"{name}-replay-{origin}", follow_up)
        expect(replayed, "", finish="length")
        assert replayed["prompt"] == reference, (origin, replayed, reference)
        tokenize = {"messages": messages}
        for route in ("/tokenize", "/v1/tokenize"):
            encoded = json_response(port, route, tokenize)
            assert encoded["tokens"] == reference, (origin, route, encoded, reference)
            assert encoded["count"] == len(reference), encoded
    return expected["ids"]


def check_reasoning_controls(port: int, out: Path, body: dict[str, object]) -> None:
    expected = pair(port, out, "reasoning-control", body)
    expect(expected, REPLAY_CONTENT, reasoning=REPLAY_REASONING)

    raw_reply = pair(port, out, "raw-reasoning", body | {"separate_reasoning": False})
    expect(raw_reply, REPLAY_TEXT)
    assert raw_reply["ids"] == expected["ids"], raw_reply
    assert raw_reply["prompt"] == expected["prompt"], raw_reply
    buffered = pair(port, out, "buffered-reasoning", body | {"stream_reasoning": False})
    assert buffered == expected, buffered
    receipt = json.loads((out / "buffered-reasoning.json").read_text(encoding="utf-8"))
    assert reasoning_deltas(receipt["sse"]) == [REPLAY_REASONING], receipt["sse"]


def check_default(port: int, out: Path, sequences: Mapping[str, tuple[int, list[int]]]) -> None:
    def body(name: str, **options: object) -> dict[str, object]:
        seed, ids = sequences[name]
        return native_body(
            {
                "messages": [{"role": "user", "content": "Say hello."}],
                "seed": seed,
                "max_tokens": len(ids),
                **options,
            }
        )

    replays = (
        ("structured", REPLAY_REASONING),
        ("leading-newline", "\n" + REPLAY_REASONING),
        ("empty-reasoning", ""),
    )
    for name, reasoning in replays:
        ids = check_default_replay(port, out, name, body(name), reasoning)
        assert ids == sequences[name][1], ids
    check_reasoning_controls(port, out, body("structured"))
    for name, text, options, finish, reasoning in (
        ("empty-generation-suffix", "visible", {"enable_thinking": False}, "stop", False),
        ("self-open", "<think>hidden 雪</think>visible", {"enable_thinking": False}, "stop", False),
        ("no-output", "", {}, "stop", True),
        ("zero", "", {"max_tokens": 0}, "length", True),
    ):
        expect(pair(port, out, name, body(name, **options)), text, finish=finish)
        receipt = json.loads((out / f"{name}.json").read_text(encoding="utf-8"))
        message = {"role": "assistant", "content": text}
        if reasoning:
            message["reasoning_content"] = ""
        assert one_choice(receipt["response"])["message"] == message
        assert reasoning_deltas(receipt["sse"]) == ([""] if reasoning else []), receipt["sse"]
    explicit = pair(
        port,
        out,
        "self-open-explicit",
        body("self-open", enable_thinking=False, separate_reasoning=True),
    )
    expect(explicit, "<think>hidden 雪</think>visible")
    receipt = json.loads((out / "self-open-explicit.json").read_text(encoding="utf-8"))
    assert one_choice(receipt["response"])["message"] == {
        "role": "assistant",
        "content": "<think>hidden 雪</think>visible",
    }
    assert reasoning_deltas(receipt["sse"]) == [], receipt["sse"]
    partial = pair(port, out, "reasoning-only", body("structured", max_tokens=5))
    expect(partial, "", reasoning="check", finish="length")
    stopped = pair(port, out, "stop-before-answer", body("structured", stop=["</think>"]))
    expect(stopped, "", reasoning=REPLAY_REASONING)
    stopped = pair(port, out, "reasoning-stop", body("reasoning-stop", stop=["END"]))
    expect(stopped, REPLAY_CONTENT, reasoning=REPLAY_REASONING)
    _, ids = sequences["reasoning-stop"]
    stopped_tokens = len((REPLAY_TEXT + "END").encode("utf-8"))
    assert stopped["ids"] == ids[:stopped_tokens], stopped


def check_independent(
    port: int, out: Path, flags: tuple[str, ...], sequences: Mapping[str, tuple[int, list[int]]]
) -> None:
    seed, ids = sequences["implicit-tool"]
    body = request_body(seed=seed, max_tokens=len(ids), tools=[PING], enable_thinking=True)
    actual = pair(port, out, "independent", body)
    if flags == REASONING:
        expect(actual, "", reasoning="checking" + PING_CALL)
    elif flags == TOOLS:
        expect(actual, "checking", calls=[("ping", {})], finish="tool_calls")
    else:
        expect(actual, "checking" + PING_CALL)

    if flags == REASONING_OFF:
        seed, ids = sequences["structured"]
        body = request_body(seed=seed, max_tokens=len(ids), enable_thinking=True)
        expect(pair(port, out, "reasoning-off", body), REPLAY_TEXT)


def tool_policy_cases() -> dict[str, tuple[str, dict[str, object], str | None, list[ExpectedCall]]]:
    prose = "No tool needed."
    ping = "<tool_call>\n<function=ping>\n\n</function>\n</tool_call>"
    one_call: list[ExpectedCall] = [("ping", {})]
    loose_ping = PING | {"function": PING["function"] | {"strict": False}}
    parallel: dict[str, object] = {
        "tools": [loose_ping],
        "tool_choice": "auto",
        "parallel_tool_calls": True,
    }
    serial = parallel | {"parallel_tool_calls": False}
    cases: dict[str, tuple[str, dict[str, object], str | None, list[ExpectedCall]]] = {
        "loose-auto-serial-prose": (prose, serial, prose, []),
        "loose-auto-serial-one": (ping, serial, "", one_call),
        "loose-auto-parallel-two": (ping + ping, parallel, "", one_call * 2),
        "loose-auto-serial-two": (ping + ping, serial, None, one_call),
    }
    for label, schema, value in (
        ("strict-string-null-literal", {"type": "string", "enum": ["null"]}, "null"),
        ("strict-json-null", {"type": "null"}, None),
        ("strict-mixed-enum-string", {"enum": ["null", 7]}, "null"),
        ("strict-mixed-enum-integer", {"enum": ["null", 7]}, 7),
    ):
        tool = {
            "type": "function",
            "function": {
                "name": "record",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {"value": schema},
                    "required": ["value"],
                    "additionalProperties": False,
                },
            },
        }
        raw = "null" if value is None else str(value)
        output = (
            f"<tool_call>\n<function=record>\n<parameter=value>\n{raw}\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        cases[label] = (
            output,
            {"tools": [tool], "tool_choice": "required"},
            "",
            [("record", {"value": value})],
        )
    return cases


def check_tool_policy(
    port: int,
    out: Path,
    sequences: Mapping[str, tuple[int, list[int]]],
    cases: Mapping[str, tuple[str, dict[str, object], str | None, list[ExpectedCall]]],
) -> None:
    failures = []
    for name, (_, options, content, calls) in cases.items():
        seed, ids = sequences[name]
        request = request_body(seed=seed, max_tokens=len(ids), **options)
        try:
            result = pair(port, out, name, request)
            actual = [(tool, json.loads(args)) for tool, args in result["calls"]]
            assert actual == calls, (calls, actual)
            assert content is None or result["content"] == content, result
            assert result["reasoning"] == "", result
            assert result["ids"] == ids, result
            assert result["finish"] == ("tool_calls" if calls else "stop"), result
        except AssertionError as error:
            failures.append(name)
            print(f"{name}: FAIL {error}")
        else:
            print(f"{name}: PASS")
    assert not failures, failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    args.evidence.mkdir()
    cases = {
        "parallel": ("before café 😊" + RAW_CALL + " between 雪" + PING_CALL + " and after", True),
        "structured": (REPLAY_TEXT, True),
        "leading-newline": ("\n" + REPLAY_TEXT, True),
        "empty-reasoning": ("</think>" + REPLAY_CONTENT, True),
        "no-output": ("", True),
        "reasoning-stop": (REPLAY_TEXT + "END discarded", True),
        "initial-thinking": ("hidden 雪</think>visible", True),
        "empty-generation-suffix": ("visible", True),
        "self-open": ("<think>hidden 雪</think>visible", True),
        "late-open": ("prefix<think>hidden</think>visible", True),
        "implicit-tool": ("checking" + PING_CALL, True),
        "trailing-held": ("plain <tool_ca", False),
        "tool-length": (PING_CALL, False),
        "complete-then-cut": (PING_CALL + HALF_CALL, False),
        "raw-stop": (HALF_CALL + "MATCH" + PING_CALL, True),
        "recovery-stop": (TRUNCATED + PING_CALL + "MATCH" + RAW_CALL, True),
        "recovery-length": (TRUNCATED + PING_CALL, False),
        "unknown": (PING_CALL.replace("ping", "ghost"), True),
        "multiple-functions": (
            HALF_CALL + "</function><function=ping></function></tool_call>" + PING_CALL,
            True,
        ),
        "unknown-param": (RAW_CALL.replace("=city", "=country"), True),
        "invalid-value": (
            RAW_CALL.replace("</function>", "<parameter=day>NaN</parameter></function>"),
            True,
        ),
        "no-tools": (RAW_CALL, True),
        "zero": ("unused", True),
        "cancel": (HALF_CALL + "x" * 512, False),
        "cancel-ambiguous": (TRUNCATED + PING_CALL + "x" * 512, False),
    }
    cases.update({name: (text, True) for name, (text, _, _) in recoveries().items()})
    policy = tool_policy_cases()
    cases.update({name: (text, True) for name, (text, _, _, _) in policy.items()})
    sequences = encode_inputs(args, cases)
    launch = LaunchOptions(flags=COMMON + BOTH)
    with server(args.server, args.checkpoint, args.evidence / "both", 1, launch=launch) as port:
        check_both(port, args.evidence / "both", sequences)
    flags_by_name = (
        ("default", ()),
        ("explicit-reasoning", REASONING),
        ("tools", TOOLS),
        ("off", REASONING_OFF),
    )
    for name, flags in flags_by_name:
        out = args.evidence / name
        with server(
            args.server, args.checkpoint, out, 1, launch=LaunchOptions(flags=COMMON + flags)
        ) as port:
            check_independent(port, out, flags, sequences)
            if not flags:
                check_default(port, out, sequences)
    with server(
        args.server, args.checkpoint, args.evidence / "tool-policy", 1, launch=launch
    ) as port:
        check_tool_policy(port, args.evidence / "tool-policy", sequences, policy)
    print("Scripted chat HTTP output cases passed")


if __name__ == "__main__":
    main()
