"""Check opted-in chat output on the native HTTP endpoint."""

from __future__ import annotations

import argparse
import http.client
import json
import re
import socket
import struct
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http import HTTPStatus
from pathlib import Path
from threading import Barrier
from typing import TYPE_CHECKING, Literal, TypedDict, cast

from run_chat_layer1 import LaunchOptions, save, server
from test_native_chat import (
    CHAT,
    CHECKPOINT,
    GREEDY,
    HEADERS,
    MODEL,
    event,
    json_response,
    metadata,
    one_choice,
    request,
    usage,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from http.client import HTTPResponse

REASONING = ("--reasoning-parser", "qwen3")
TOOLS = ("--tool-call-parser", "qwen3_coder")
BOTH = REASONING + TOOLS
COMMON = ("--mtp-steps", "0", "--prefix-cache-entries", "0")

ExpectedCall = tuple[str, dict[str, object]]
ChatFrame = dict[str, object] | Literal["[DONE]"]


class ToolFunction(TypedDict):
    name: str
    arguments: str


class FoldedCall(ToolFunction):
    id: str


class ToolCall(TypedDict):
    id: str
    type: str
    function: ToolFunction


class ToolDeltaFunction(TypedDict, total=False):
    name: str | None
    arguments: str


class ToolDeltaFields(TypedDict, total=False):
    id: str | None
    type: str | None


class ToolDelta(ToolDeltaFields):
    index: int
    function: ToolDeltaFunction


class MessageContent(TypedDict, total=False):
    content: str | None
    reasoning_content: str | None


class ChatMessageFields(MessageContent, total=False):
    tool_calls: list[ToolCall] | None


class ChatMessage(ChatMessageFields):
    role: str


class StreamDelta(MessageContent, total=False):
    tool_calls: list[ToolDelta] | None


class TokenDiagnostics(TypedDict, total=False):
    token_ids: list[int]
    prompt_token_ids: list[int]


class ChatChoice(TokenDiagnostics):
    message: ChatMessage
    finish_reason: str


class StreamChoice(TokenDiagnostics):
    delta: StreamDelta
    finish_reason: str | None


class FoldedChat(TypedDict):
    content: str
    reasoning: str
    calls: list[tuple[str, str]]
    finish: str
    ids: list[int]
    prompt: list[int] | None


def fold_calls(calls: list[FoldedCall], deltas: Sequence[ToolDelta]) -> None:
    for delta in deltas:
        index = delta["index"]
        function = delta["function"]
        fragment = function.get("arguments", "")
        assert type(index) is int, delta
        assert type(fragment) is str, delta
        if index == len(calls):
            assert delta["type"] == "function", delta
            name = function["name"]
            assert name, delta
            assert function["arguments"] == "", delta
            identifier = delta["id"]
            assert type(identifier) is str, delta
            assert identifier, delta
            assert all(call["id"] != identifier for call in calls), delta
            calls.append({"id": identifier, "name": name, "arguments": fragment})
        else:
            assert index == len(calls) - 1, delta
            assert calls, delta
            assert delta.get("id") is None, delta
            assert delta.get("type") is None, delta
            assert function.get("name") is None, delta
            assert fragment, delta
            calls[index]["arguments"] += fragment


def normalize_calls(calls: Sequence[ToolFunction]) -> list[tuple[str, str]]:
    return [(call["name"], call["arguments"]) for call in calls]


def fold_json(packet: dict[str, object], *, diagnostics: bool) -> FoldedChat:
    metadata(packet, "chat.completion")
    choice = cast("ChatChoice", one_choice(packet))
    message = choice["message"]
    assert message["role"] == "assistant", message
    assert set(message) <= {"role", "content", "reasoning_content", "tool_calls"}, message
    calls = message.get("tool_calls") or []
    assert all(call["type"] == "function" and call["id"] for call in calls), calls
    assert len({call["id"] for call in calls}) == len(calls), calls
    if calls and not message["content"]:
        assert message["content"] is None, message
    if diagnostics:
        usage(packet, len(choice["prompt_token_ids"]), len(choice["token_ids"]))
    else:
        assert "prompt_token_ids" not in choice, choice
        assert "token_ids" not in choice, choice
    return {
        "content": message.get("content") or "",
        "reasoning": message.get("reasoning_content") or "",
        "calls": normalize_calls([call["function"] for call in calls]),
        "finish": choice["finish_reason"],
        "ids": choice.get("token_ids", []),
        "prompt": choice.get("prompt_token_ids"),
    }


def chat_packet(response: HTTPResponse) -> dict[str, object]:
    packet = event(response)
    assert isinstance(packet, dict), packet
    return packet


def stream_data(
    response: HTTPResponse, identity: tuple[str, int], *, diagnostics: bool
) -> tuple[list[dict[str, object]], FoldedChat]:
    texts: defaultdict[str, list[str]] = defaultdict(list)
    calls: list[FoldedCall] = []
    frames: list[dict[str, object]] = []
    ids: list[int] = []
    prompts: list[list[int]] = []
    while True:
        packet = chat_packet(response)
        frames.append(packet)
        assert metadata(packet, "chat.completion.chunk") == identity
        assert "usage" not in packet
        choice = cast("StreamChoice", one_choice(packet))
        delta = choice["delta"]
        if "prompt_token_ids" in choice:
            prompts.append(choice["prompt_token_ids"])
        if diagnostics:
            ids.extend(choice.get("token_ids", []))
        else:
            assert "prompt_token_ids" not in choice, choice
            assert "token_ids" not in choice, choice
        reason = choice["finish_reason"]
        if reason is not None:
            assert delta == {}, choice
            assert not choice.get("token_ids"), choice
            break
        assert set(delta) <= {"content", "reasoning_content", "tool_calls"}, delta
        for channel, fragment in (
            ("content", delta.get("content")),
            ("reasoning_content", delta.get("reasoning_content")),
        ):
            if fragment is not None:
                assert type(fragment) is str, delta
                texts[channel].append(fragment)
        fold_calls(calls, delta.get("tool_calls") or [])
    assert len(prompts) == int(diagnostics), (prompts, diagnostics)
    return frames, {
        "content": "".join(texts["content"]),
        "reasoning": "".join(texts["reasoning_content"]),
        "calls": normalize_calls(calls),
        "finish": reason,
        "ids": ids,
        "prompt": prompts[0] if prompts else None,
    }


def fold_sse(
    port: int, body: dict[str, object], *, include_usage: bool
) -> tuple[list[ChatFrame], FoldedChat]:
    diagnostics = cast("bool", body.get("return_token_ids", False))
    stream = body | {"stream": True}
    if include_usage:
        stream["stream_options"] = {"include_usage": True}
    connection, response = request(port, CHAT, stream)
    with closing(connection), response:
        assert response.status == HTTPStatus.OK, (response.status, response.read())
        assert response.headers.get_content_type() == "text/event-stream"
        role = chat_packet(response)
        identity = metadata(role, "chat.completion.chunk")
        assert one_choice(role) == {
            "index": 0,
            "delta": {"role": "assistant"},
            "finish_reason": None,
        }, role
        data_frames, folded = stream_data(response, identity, diagnostics=diagnostics)
        frames: list[ChatFrame] = [role, *data_frames]
        if include_usage:
            packet = chat_packet(response)
            frames.append(packet)
            assert metadata(packet, "chat.completion.chunk") == identity
            assert packet["choices"] == []
            if diagnostics:
                prompt = folded["prompt"]
                assert prompt is not None, folded
                usage(packet, len(prompt), len(folded["ids"]))
        assert event(response) == "[DONE]"
        assert response.read(1) == b""
        frames.append("[DONE]")
    return frames, folded


def pair(
    port: int, out: Path, name: str, body: dict[str, object], *, include_usage: bool = True
) -> FoldedChat:
    response = json_response(port, CHAT, body)
    frames, folded = fold_sse(port, body, include_usage=include_usage)
    save(out / f"{name}.json", {"request": body, "response": response, "sse": frames})
    diagnostics = cast("bool", body.get("return_token_ids", False))
    assert fold_json(response, diagnostics=diagnostics) == folded, (name, folded)
    role = cast("dict[str, object]", frames[0])
    assert response["id"] != role["id"], name
    return folded


def expect(
    folded: FoldedChat,
    content: str,
    *,
    reasoning: str = "",
    calls: Sequence[ExpectedCall] = (),
    finish: str = "stop",
) -> None:
    assert folded["content"] == content, folded
    assert folded["reasoning"] == reasoning, folded
    actual = [(name, json.loads(arguments)) for name, arguments in folded["calls"]]
    assert actual == list(calls), folded
    assert folded["finish"] == finish, folded


def native_cases() -> dict[str, dict[str, object]]:
    reasoning: dict[str, object] = {
        "messages": [{"role": "user", "content": "Compute 17 × 23. Give just the final number."}],
        "max_tokens": 128,
    }
    plain: dict[str, object] = {
        "messages": [
            {
                "role": "user",
                "content": "Give the word café and a smiling emoji, with no explanation.",
            }
        ],
        "enable_thinking": False,
        "max_tokens": 24,
    }
    tool: dict[str, object] = {
        "messages": [
            {
                "role": "user",
                "content": "Use the get_weather tool to look up the weather in Paris. "
                "Call the tool now.",
            }
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "enable_thinking": False,
        "max_tokens": 64,
    }
    literal = "<think>café</think><tool_call>literal"
    constraint: dict[str, object] = {
        "messages": [{"role": "user", "content": "Emit the allowed literal."}],
        "max_tokens": 40,
        "ebnf": "root ::= " + json.dumps(literal, ensure_ascii=False),
    }
    return {"reasoning": reasoning, "plain": plain, "tool": tool, "raw_constraint": constraint}


def check_tool_choice(
    port: int, out: Path, cases: dict[str, dict[str, object]], isolated: dict[str, FoldedChat]
) -> None:
    tool = native_body(cases["tool"])
    omitted = {key: value for key, value in tool.items() if key != "tool_choice"}
    for label, body in (("omitted", omitted), ("null", tool | {"tool_choice": None})):
        assert pair(port, out, f"tools-{label}", body) == isolated["tool"], label

    plain = native_body(cases["plain"])
    for label, value in (("auto", "auto"), ("null", None), ("none", "none")):
        body = plain | {"tool_choice": value}
        assert pair(port, out, f"no-tools-{label}", body) == isolated["plain"], label

    messages = [
        *cast("list[dict[str, object]]", cases["tool"]["messages"]),
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "prior_call",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city":"Paris"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "prior_call", "content": "Paris is sunny."},
        {"role": "user", "content": "Use the weather result to answer in one short sentence."},
    ]
    history = native_body({"messages": messages, "max_tokens": 128})
    expected = pair(port, out, "history-no-tools", history)
    disabled = history | {"tools": tool["tools"], "tool_choice": "none"}
    actual = pair(port, out, "history-tools-none", disabled)
    assert actual == expected, actual
    assert actual["reasoning"], actual
    assert not actual["calls"], actual
    compare = pair(port, out, "history-tools-auto", history | {"tools": tool["tools"]})
    assert compare["prompt"] != actual["prompt"], compare
    plain_history = history | {"messages": [messages[0], messages[-1]]}
    without_history = pair(port, out, "history-removed", plain_history)
    assert without_history["prompt"] != actual["prompt"], without_history


def native_body(body: dict[str, object]) -> dict[str, object]:
    return GREEDY | body | {"model": MODEL, "return_token_ids": True}


def keep_ids(actual: FoldedChat, default: FoldedChat) -> None:
    assert actual["ids"] == default["ids"], (actual, default)
    assert actual["prompt"] == default["prompt"], (actual, default)


def check_default(
    port: int, out: Path, cases: dict[str, dict[str, object]]
) -> dict[str, FoldedChat]:
    outputs = {name: pair(port, out, name, native_body(body)) for name, body in cases.items()}
    for name, folded in outputs.items():
        assert len(folded["ids"]) > 1, (name, folded)
        receipt = json.loads((out / f"{name}.json").read_text(encoding="utf-8"))
        message = one_choice(receipt["response"])["message"]
        expected = {"role": "assistant", "content": folded["content"]}
        if name == "reasoning":
            assert folded["reasoning"], folded
            assert folded["content"], folded
            expected["reasoning_content"] = folded["reasoning"]
            for field in ("content", "reasoning_content"):
                assert "<think>" not in message[field], message
                assert "</think>" not in message[field], message
        expect(folded, folded["content"], reasoning=expected.get("reasoning_content", ""))
        assert message == expected, message
    assert "<tool_call>" in outputs["tool"]["content"]
    assert outputs["plain"]["content"] == "café 😊", outputs
    assert outputs["raw_constraint"]["content"] == "<think>café</think><tool_call>literal", outputs
    return outputs


def check_native(
    port: int, out: Path, cases: dict[str, dict[str, object]], default: dict[str, FoldedChat]
) -> dict[str, FoldedChat]:
    outputs = {name: pair(port, out, name, native_body(body)) for name, body in cases.items()}
    for name, result in outputs.items():
        keep_ids(result, default[name])
    assert outputs["reasoning"] == default["reasoning"], outputs["reasoning"]
    assert outputs["plain"] == default["plain"], outputs["plain"]
    expect(outputs["tool"], "", calls=[("get_weather", {"city": "Paris"})], finish="tool_calls")
    expect(outputs["raw_constraint"], default["raw_constraint"]["content"])
    body = native_body(cases["reasoning"])
    disabled = pair(port, out, "reasoning-raw", body | {"separate_reasoning": False})
    internal, answer = disabled["content"].split("</think>", 1)
    assert internal == default["reasoning"]["reasoning"], disabled
    assert answer == default["reasoning"]["content"], disabled
    expect(disabled, disabled["content"])
    keep_ids(disabled, default["reasoning"])
    buffered = pair(port, out, "reasoning-buffered", body | {"stream_reasoning": False})
    assert buffered == outputs["reasoning"], buffered
    for name in ("reasoning", "tool"):
        body = cases[name] | {"model": MODEL, **GREEDY}
        public = pair(port, out, name + "-public", body, include_usage=False)
        assert public == outputs[name] | {"prompt": None, "ids": []}, public
    return outputs


def check_native_reset(port: int, out: Path, body: dict[str, object], expected: FoldedChat) -> None:
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=30)) as connection:
        connection.request("POST", CHAT, json.dumps(body | {"stream": True}), HEADERS)
        assert connection.sock is not None
        with connection.sock.dup() as control, connection.getresponse() as response:
            assert response.status == HTTPStatus.OK
            role, first = chat_packet(response), chat_packet(response)
            assert metadata(role, "chat.completion.chunk") == (
                metadata(first, "chat.completion.chunk")
            )
            choice = cast("StreamChoice", one_choice(first))
            assert choice["finish_reason"] is None, first
            assert len(choice["token_ids"]) == 1, first
            assert choice["prompt_token_ids"] == expected["prompt"], first
            control.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    save(out / "cancel.json", [role, first])
    assert pair(port, out, "after-cancel", body) == expected


def run_overlap(
    port: int, out: Path, cases: dict[str, dict[str, object]], isolated: dict[str, FoldedChat]
) -> None:
    names = ("reasoning", "tool", "plain", "raw_constraint")
    barrier = Barrier(len(names), timeout=15)

    def lane(name: str) -> FoldedChat:
        barrier.wait()
        actual = pair(port, out, "overlap-" + name, native_body(cases[name]))
        assert actual == isolated[name], (name, actual, isolated[name])
        return actual

    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        results = list(pool.map(lane, names))
    assert len(results) == len(names)
    trace = (out / "server.log").read_text(encoding="utf-8")
    assert re.search(r"batch width=[2-4] decode=[2-4] request_bytes=", trace), trace[-2000:]


def verify_native(args: argparse.Namespace) -> None:
    cases = native_cases()
    settings = (args.server, args.checkpoint)
    with server(
        *settings, args.evidence / "native-default", 1, launch=LaunchOptions(flags=COMMON)
    ) as port:
        default = check_default(port, args.evidence / "native-default", cases)
    parsers = LaunchOptions(flags=COMMON + BOTH)
    with server(*settings, args.evidence / "native-width-1", 1, launch=parsers) as port:
        width_one = args.evidence / "native-width-1"
        isolated = check_native(port, width_one, cases, default)
        check_tool_choice(port, width_one, cases, isolated)
        check_native_reset(port, width_one, native_body(cases["reasoning"]), isolated["reasoning"])
    with server(*settings, args.evidence / "native-width-4", 4, launch=parsers) as port:
        run_overlap(port, args.evidence / "native-width-4", cases, isolated)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    args.evidence.mkdir()
    verify_native(args)
    print("Native chat output width 1 and concurrent width 4 passed")


if __name__ == "__main__":
    main()
